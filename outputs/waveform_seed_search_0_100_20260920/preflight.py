"""Numerical parity, RNG isolation, and throughput checks before seed search."""
from copy import deepcopy
from pathlib import Path
import gc
import json
import sys
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset
from batched_core import ENGINE, BatchedFusion, fresh_model, key, shuffle_epoch, masks_for_epoch
from src.checkpoint import read_checkpoint
from src.cross_event import write_json

OUT = ENGINE / "results/waveform_seed_search_0_100_20260920"
PAIRED = ENGINE / "results/target_local_ln_20260920/runs/noto"


class FixedMask(nn.Module):
    def __init__(self, mask):
        super().__init__()
        self.mask = mask

    def forward(self, x):
        return x*self.mask/.8


def original_static_forward(model, raw, physical, waveform):
    static = torch.cat((raw, (physical-model.geotechnical_mean)/model.geotechnical_scale), dim=1)
    static = F.relu(model.const_output(model.const_tower(static)))
    return model.classifier(model.mlp(torch.cat((waveform, static), dim=1)))


def main():
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    params = read_checkpoint(PAIRED / "assisted/best.pt")["modelparam"]
    proof = {}
    for seed in (0, 7, 100):
        g1, g2 = torch.Generator().manual_seed(seed), torch.Generator().manual_seed(seed)
        loader = DataLoader(TensorDataset(torch.arange(77)), batch_size=16, shuffle=True, generator=g1)
        for epoch in range(3):
            actual = torch.cat([batch[0] for batch in loader])
            torch.testing.assert_close(actual, shuffle_epoch(g2, 77), atol=0, rtol=0)
    proof["source_shuffle_order_and_generator_advancement_exact"] = True
    batch = 16
    with np.load(PAIRED / "selected_rows.npz") as a:
        rows, labels = a["row_indices"][:batch], a["labels"][:batch]
    covars = np.load(ENGINE.parents[1] / "Dataset/noto/covars_extended.npy", mmap_mode="r")[rows].copy()
    with np.load(PAIRED / "physical_parameters.npz") as a:
        physical = a["parameters"][:batch].copy()
    raw, physical, target = [torch.from_numpy(a).cuda() for a in (covars, physical, labels[:, None])]
    seeds = [0, 7, 100]
    stacked = BatchedFusion(params, seeds)
    reference = [fresh_model(params, s).cuda() for s in seeds]
    # Arbitrary finite cached wave features, shared by the exact same computation.
    waveform = torch.randn((batch, 6513), generator=torch.Generator().manual_seed(30)).cuda()*.03
    with torch.no_grad():
        static = reference[0].const_tower.input_scaler(torch.cat((raw, (physical-reference[0].geotechnical_mean)/reference[0].geotechnical_scale), dim=1))
    masks = masks_for_epoch(seeds, 5, batch, 128, .2, 1)
    for i, seed in enumerate(seeds):
        one = masks_for_epoch([seed], 5, batch, 128, .2, 1)
        torch.testing.assert_close(masks[:, :, i], one[:, :, 0], atol=0, rtol=0)
    proof["dropout_masks_independent_of_group_membership"] = True
    optim = torch.optim.Adam(stacked.parameters(), lr=1e-4, eps=1e-7, fused=True)
    individual = [torch.optim.Adam([p for n,p in m.named_parameters() if not n.startswith("encoders.")], lr=1e-4, eps=1e-7)
                  for m in reference]
    max_logit, max_gradient, max_weight = 0., 0., 0.
    for step in range(5):
        optim.zero_grad(set_to_none=True)
        outputs = stacked(static[None].expand(3,-1,-1), waveform[None].expand(3,-1,-1), masks[step])
        # Sum per-model mean loss: no scaling by the number of models.
        loss = F.binary_cross_entropy_with_logits(outputs, target[None].expand_as(outputs), reduction="none").mean((1,2)).sum()
        loss.backward()
        for i, model in enumerate(reference):
            individual[i].zero_grad(set_to_none=True)
            model.mlp[2], model.mlp[5] = FixedMask(masks[step,0,i]), FixedMask(masks[step,1,i])
            logits = original_static_forward(model, raw, physical, waveform)
            F.binary_cross_entropy_with_logits(logits, target).backward()
            torch.testing.assert_close(outputs[i], logits, atol=2e-5, rtol=2e-4)
            max_logit = max(max_logit, float((outputs[i]-logits).detach().abs().max()))
            for n,p in model.named_parameters():
                if not n.startswith("encoders."):
                    grad = stacked.weights[key(n)].grad[i]
                    torch.testing.assert_close(grad, p.grad, atol=2e-5, rtol=3e-3)
                    max_gradient = max(max_gradient, float((grad-p.grad).abs().max()))
            individual[i].step()
        optim.step()
        for i, model in enumerate(reference):
            for n,p in model.named_parameters():
                if not n.startswith("encoders."):
                    difference = float((stacked.weights[key(n)][i]-p).detach().abs().max())
                    max_weight = max(max_weight, difference)
                    torch.testing.assert_close(stacked.weights[key(n)][i], p, atol=2e-5, rtol=3e-3)
    proof.update(max_logit_error=max_logit, max_gradient_error=max_gradient, max_weight_error_after_five_steps=max_weight,
                 per_seed_loss_scaling_verified=True, original_layer_structure_preserved=True)
    del stacked, reference, optim, individual, outputs, loss, logits, model, p, grad
    gc.collect()
    torch.cuda.empty_cache()
    timings = []
    for count in (16, 51, 101):
        torch.cuda.reset_peak_memory_stats()
        m = BatchedFusion(params, list(range(count)))
        o = torch.optim.Adam(m.parameters(), lr=1e-4, eps=1e-7, fused=True)
        x = static[None].expand(count,-1,-1).contiguous()
        w = waveform[None].expand(count,-1,-1).contiguous()
        y = target[None].expand(count,-1,-1)
        masks = masks_for_epoch(list(range(count)), 1, batch, 128, .2, 0)[0]
        for _ in range(5):
            o.zero_grad(set_to_none=True)
            F.binary_cross_entropy_with_logits(m(x,w,masks),y,reduction="none").mean((1,2)).sum().backward()
            o.step()
        torch.cuda.synchronize()
        start = time.monotonic()
        for _ in range(30):
            o.zero_grad(set_to_none=True)
            F.binary_cross_entropy_with_logits(m(x,w,masks),y,reduction="none").mean((1,2)).sum().backward()
            o.step()
        torch.cuda.synchronize()
        result = {"seeds": count, "seconds_per_step": (time.monotonic()-start)/30,
                  "peak_allocated_gib": torch.cuda.max_memory_allocated()/1024**3}
        timings.append(result)
        print("BENCHMARK",result,flush=True)
        del m,o,x,w,y,masks
        gc.collect()
        torch.cuda.empty_cache()
    proof["throughput"] = timings
    write_json(OUT / "preflight.json", proof)
    print("PREFLIGHT_PASS",json.dumps(proof),flush=True)


if __name__ == "__main__":
    main()

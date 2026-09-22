"""Independent, stacked LN fusion models with explicit per-seed dropout masks."""
from copy import deepcopy
import sys
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F

WORK = Path(__file__).resolve().parents[2]
ENGINE = WORK / "TransformerLandslide-main/TransformerLandslide-main"
sys.path.insert(0, str(ENGINE))
from src.common import seed_everything
from src.parameter_features import ParameterAugmentedTransformer


def fresh_model(params, seed):
    seed_everything(seed)
    return ParameterAugmentedTransformer(deepcopy(params))


def key(name):
    return name.replace(".", "__")


class BatchedFusion(nn.Module):
    """The original static/fusion path; no cross-seed operations or statistics."""
    def __init__(self, params, seeds, device="cuda"):
        super().__init__()
        self.modelparam = deepcopy(params)
        self.seeds = list(seeds)
        rows = []
        for seed in seeds:
            model = fresh_model(params, seed)
            rows.append({n: p.detach().clone() for n, p in model.named_parameters()
                         if not n.startswith("encoders.")})
        self.names = list(rows[0])
        self.weights = nn.ParameterDict({key(n): nn.Parameter(torch.stack([r[n] for r in rows]).to(device))
                                         for n in self.names})
        self.drop_probability = float(params["mlpdroupoutratio"])
        self.eps = float(params["static_normalization_eps"])

    def linear(self, inputs, name):
        return torch.bmm(inputs, self.weights[key(name+".weight")].transpose(1, 2)) + self.weights[key(name+".bias")][:, None]

    def forward(self, normalized_static, waveform_features, dropout_masks=None):
        x = F.selu(self.linear(normalized_static, "const_tower.input_layer"))
        for i in range(int(self.modelparam["constdepth"])):
            x = self.linear(x, f"const_tower.blocks.{i}.0")
            x = F.layer_norm(x, (int(self.modelparam["constwidth"]),), eps=self.eps)
            x = x*self.weights[key(f"const_tower.blocks.{i}.1.weight")][:, None] + self.weights[key(f"const_tower.blocks.{i}.1.bias")][:, None]
            x = F.leaky_relu(x, .02)
        x = F.relu(self.linear(x, "const_output"))
        x = torch.cat((waveform_features, x), dim=2)
        for layer, first in enumerate((0, 3)):
            x = F.relu(self.linear(x, f"mlp.{first}"))
            if dropout_masks is not None:
                x = x * dropout_masks[layer].to(x.dtype) / (1-self.drop_probability)
        return self.linear(x, "classifier")

    def seed_state(self, index):
        return {n: self.weights[key(n)][index].detach().cpu().clone() for n in self.names}


def shuffle_epoch(generator, n):
    """Exact index order and generator advancement of source DataLoader/RandomSampler."""
    torch.empty((), dtype=torch.int64).random_(generator=generator)  # DataLoader base seed
    result = torch.randperm(n, generator=generator)
    torch.randperm(n, generator=generator)  # RandomSampler's empty residual slice
    return result


def masks_for_epoch(seeds, steps, batch_size, hidden, probability, epoch, device="cuda"):
    """Stateless epoch seeding makes every seed independent of group membership."""
    masks = torch.empty((steps, 2, len(seeds), batch_size, hidden), dtype=torch.bool, device=device)
    for i, seed in enumerate(seeds):
        # Separate epoch streams, with no label-dependent seed decisions.
        generator = torch.Generator(device=device).manual_seed(int(seed) + 1000003*int(epoch))
        masks[:, :, i].copy_(torch.rand((steps, 2, batch_size, hidden), generator=generator, device=device) >= probability)
    return masks

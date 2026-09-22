"""Search seeds 0..100 in both target domains; freeze data, inverter and encoder.

Models are independently optimized in one stacked batch. Every checkpoint is
exported in the original model format and scored with the original inference
path, not with the accelerated training implementation.
"""
from copy import deepcopy
from datetime import datetime, timezone
import argparse
import gc
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback
import numpy as np
import torch
from torch.nn import functional as F
from batched_core import WORK, ENGINE, BatchedFusion, fresh_model, key, shuffle_epoch, masks_for_epoch
from src.checkpoint import load_checkpoint, read_checkpoint, save_checkpoint
from src.cross_event import frozen, encode_waveforms, cached_logits, metric_record, state_digest, write_json
from src.dataset_bundle import sha256_file, STATIC_FEATURES

OUT = ENGINE / "results/waveform_seed_search_0_100_20260920"
PAIRED = ENGINE / "results/target_local_ln_20260920"
SOURCE = ENGINE / "results/ln_repair_interim_20260920T163203/assisted_best_snapshot.pt"
SOURCE_SHA = os.environ.get("NEWPROGRAM_SOURCE_SHA256")
NEPAL = ENGINE / "checkpoints/nepal_ln_repair_20260920"


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def atomic_save(path, payload):
    temp = path.with_suffix(path.suffix+".tmp")
    torch.save(payload, temp)
    temp.replace(path)


def prepare(event, folder, smoke):
    paired = PAIRED / "runs" / event
    root = WORK / "Dataset" / event
    inputs = [Path(__file__), Path(__file__).with_name("batched_core.py"), OUT / "preflight.json",
        *sorted((ENGINE / "src").glob("*.py")), SOURCE,
        NEPAL / "assisted/best.pt", NEPAL / "assisted/last.pt", NEPAL / "inverse_parameters.pt",
        paired / "protocol.json", paired / "selected_rows.npz", paired / "split_rows.npz",
        paired / "physical_parameters.npz", paired / "inverse_parameters.pt", paired / "assisted/best.pt",
        root / "covars_extended.npy", root / "waveform_index.npy", root / "waveform_bank.npy"]
    hashes = {str(p): sha256_file(p) for p in inputs}
    identity_path = folder / "input_identity.json"
    if identity_path.exists():
        assert read(identity_path) == hashes, "Inputs changed since search preparation."
    write_json(identity_path, hashes)
    assert SOURCE_SHA and sha256_file(SOURCE) == SOURCE_SHA, "Set NEWPROGRAM_SOURCE_SHA256 to the independently verified source checkpoint SHA-256."
    assert read(NEPAL / "job_state.json")["state"] == "paused"
    source_protocol = read(paired / "protocol.json")
    wave_payload = read_checkpoint(paired / "assisted/best.pt")
    params = deepcopy(wave_payload["modelparam"])
    assert params["static_normalization"] == "layernorm" and params["mlpunits"] == [128,128]
    assert params["constdepth"] == 8 and params["constwidth"] == 32 and params["lr"] == 1e-4
    with np.load(paired / "selected_rows.npz", allow_pickle=False) as a:
        rows, ids, labels, bank_reference = [a[k].copy() for k in ("row_indices", "sample_ids", "labels", "bank_indices")]
    labels = labels.reshape(-1).astype(np.float32)
    with np.load(paired / "split_rows.npz", allow_pickle=False) as a:
        row_groups = {k: a[k].copy() for k in ("classifier_optimization", "classifier_selection", "spatial_evaluation")}
    row_map = {int(r): i for i,r in enumerate(rows)}
    groups = {k: np.array([row_map[int(r)] for r in rs], dtype=np.int64) for k,rs in row_groups.items()}
    if smoke:
        groups = {"classifier_optimization": groups["classifier_optimization"][:160],
                  "classifier_selection": groups["classifier_selection"][:40],
                  "spatial_evaluation": groups["classifier_optimization"][160:200]}
    opt, selection, spatial = [groups[k] for k in groups]
    assert not (set(opt)&set(selection) or set(opt)&set(spatial) or set(selection)&set(spatial))
    covars = np.asarray(np.load(root / "covars_extended.npy", mmap_mode="r")[rows], dtype=np.float32)
    with np.load(paired / "physical_parameters.npz", allow_pickle=False) as a:
        np.testing.assert_array_equal(ids, a["sample_ids"])
        physical = a["parameters"].copy()
        inverse_meta = json.loads(a["metadata_json"].item())
    assert inverse_meta["generator_sha256"] == wave_payload["metadata"]["geotechnical"]["generator_sha256"]
    bank_map = np.asarray(np.load(root / "waveform_index.npy", mmap_mode="r")[rows], dtype=np.int64)
    np.testing.assert_array_equal(bank_map, bank_reference)
    used_bank, local_bank = np.unique(bank_map, return_inverse=True)
    banks = np.load(root / "waveform_bank.npy", mmap_mode="r")
    waveforms = np.asarray(banks[used_bank].transpose(0,2,1), dtype=np.float32).copy()
    assert np.isfinite(covars).all() and np.isfinite(physical).all() and np.isfinite(waveforms).all()
    donor = frozen(load_checkpoint(SOURCE, "cuda"))
    encoder_state = {n: p.detach().cpu().clone() for n,p in donor.state_dict().items() if n.startswith("encoders.")}
    encoder_digest = state_digest(donor.encoders)
    with torch.no_grad():
        cache = torch.cat([encode_waveforms(donor, torch.from_numpy(w[None]).cuda()).clone() for w in waveforms])
    del donor
    init = fresh_model(params, 0).cuda().eval()
    raw, physical_gpu = torch.from_numpy(covars).cuda(), torch.from_numpy(physical).cuda()
    with torch.no_grad():
        static = init.const_tower.input_scaler(torch.cat((raw, (physical_gpu-init.geotechnical_mean)/init.geotechnical_scale), dim=1)).clone()
    del init
    data = {"params": params, "rows": rows, "ids": ids, "labels": labels, "groups": groups,
        "raw": raw, "physical": physical_gpu, "static": static, "wave_cache": cache,
        "waveforms_cpu": waveforms, "bank_map": torch.from_numpy(local_bank).cuda(),
        "target": torch.from_numpy(labels[:,None]).cuda(), "encoder_state": encoder_state,
        "encoder_digest": encoder_digest, "inverse_meta": inverse_meta, "hashes": hashes,
        "source_protocol": source_protocol}
    return data


@torch.no_grad()
def selection_losses(model, data, positions, batch_size=128):
    count = len(model.seeds)
    sums = torch.zeros(count, device="cuda", dtype=torch.float64)
    for start in range(0,len(positions),batch_size):
        idx = torch.as_tensor(positions[start:start+batch_size], device="cuda")
        x = data["static"][idx][None].expand(count,-1,-1)
        w = data["wave_cache"][data["bank_map"][idx]][None].expand(count,-1,-1)
        y = data["target"][idx][None].expand(count,-1,-1)
        logits = model(x,w)
        losses = F.binary_cross_entropy_with_logits(logits,y,reduction="none")
        sums += losses.double().sum((1,2))
    return (sums/len(positions)).cpu().numpy()


@torch.no_grad()
def predict_native(model, data, positions, batch_size=256):
    out = []
    for start in range(0,len(positions),batch_size):
        idx = torch.as_tensor(positions[start:start+batch_size], device="cuda")
        z = cached_logits(model, data["wave_cache"][data["bank_map"][idx]], data["raw"][idx], data["physical"][idx])
        out.append(z.cpu())
    logits = torch.cat(out)
    return logits.numpy().reshape(-1), logits.sigmoid().numpy().reshape(-1)


def run_event(event, smoke):
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    folder = OUT / ("smoke" if smoke else "runs") / event
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "complete.json").exists():
        print("ALREADY_COMPLETE",event,flush=True)
        return
    started = time.monotonic()
    seeds, epochs, batch_size = ([0,100],2,16) if smoke else (list(range(101)),20,16)
    data = prepare(event,folder,smoke)
    opt = data["groups"]["classifier_optimization"]
    selection = data["groups"]["classifier_selection"]
    spatial = data["groups"]["spatial_evaluation"]
    steps = math.ceil(len(opt)/batch_size)
    protocol = {"event":event, "seeds":seeds, "epochs":epochs, "batch_size":batch_size,
        "counts":{k:len(v) for k,v in data["groups"].items()}, "fixed_split_seed":420,
        "inverter": "reuse fixed target-local best inverter", "inverter_generator_sha256":data["inverse_meta"]["generator_sha256"],
        "waveform_encoder": "frozen source encoder", "source_sha256":SOURCE_SHA,
        "seed_changes": ["static and fusion initialization", "training row shuffle", "dropout masks"],
        "fixed": ["all data partitions", "inverted parameters", "scalers", "waveform encoder", "architecture", "optimizer hyperparameters", "training budget", "threshold"],
        "dropout_rng": "independent CUDA uniform streams, generator seed = experiment seed + 1000003 * zero-based epoch; keep uniform >= 0.2",
        "shuffle_rng": "source DataLoader order with independent CPU generator seeded by experiment seed",
        "floating_point": "float32, TF32 disabled; fused elementwise Adam verified against original Adam",
        "training_loss": "unweighted BCE; each seed averages only its own minibatch",
        "checkpoint_selection": "minimum inner classifier_selection BCE within 20 epochs",
        "seed_selection": "spatial_evaluation (now used for seed tuning)",
        "joint_score": "(noto AUC + noto F1 + Kaikoura AUC + Kaikoura F1) / 4",
        "tie_break": "higher minimum regional (AUC+F1)/2, then higher mean AUC, then lower seed",
        "threshold":.5, "threshold_rule":"p > 0.5", "threshold_searches":0,
        "final_holdout_used":False, "only_parameter_model_used":False,
        "nepal_remains_paused":True, "monitor_enabled":False, "smoke_only":smoke}
    protocol_path = folder / "protocol.json"
    if protocol_path.exists():
        assert read(protocol_path) == protocol
    write_json(protocol_path,protocol)
    model = BatchedFusion(data["params"],seeds)
    optimizer = torch.optim.Adam(model.parameters(),lr=1e-4,eps=1e-7,fused=True)
    generators = [torch.Generator().manual_seed(seed) for seed in seeds]
    best_weights = {name:p.detach().clone() for name,p in model.weights.items()}
    best_loss, best_epoch = np.full(len(seeds),np.inf), np.full(len(seeds),-1,dtype=int)
    history, start_epoch = [], 0
    resume_path = folder / "resume.pt"
    if resume_path.exists():
        resume = torch.load(resume_path,map_location="cpu",weights_only=True)
        assert resume["protocol_sha256"] == sha256_file(protocol_path)
        model.load_state_dict(resume["model"])
        optimizer.load_state_dict(resume["optimizer"])
        best_weights = {k:v.cuda() for k,v in resume["best_weights"].items()}
        best_loss, best_epoch = resume["best_loss"].numpy(),resume["best_epoch"].numpy()
        history,start_epoch = resume["history"],resume["completed_epochs"]
        for g,state in zip(generators,resume["shuffle_states"]):
            g.set_state(state)
        del resume
        print(event,"RESUME",start_epoch,flush=True)
    print(event,"SEARCH_START",len(seeds),"seeds",len(opt),"training rows",steps,"steps/epoch",flush=True)
    for epoch in range(start_epoch,epochs):
        epoch_started = time.monotonic()
        orders = torch.stack([shuffle_epoch(g,len(opt)) for g in generators]).cuda()
        positions = torch.as_tensor(opt,device="cuda")[orders]
        masks = masks_for_epoch(seeds,steps,batch_size,128,.2,epoch)
        running_loss = torch.zeros(len(seeds),device="cuda",dtype=torch.float64)
        model.train()
        for step in range(steps):
            idx = positions[:,step*batch_size:(step+1)*batch_size]
            x = data["static"][idx]
            w = data["wave_cache"][data["bank_map"][idx]]
            y = data["target"][idx]
            optimizer.zero_grad(set_to_none=True)
            logits = model(x,w,masks[step,:,:,:idx.shape[1]])
            losses = F.binary_cross_entropy_with_logits(logits,y,reduction="none")
            # Sum the per-seed means; dividing by seed count would alter gradients.
            losses.mean((1,2)).sum().backward()
            lr = 1e-4 * .95**((epoch*steps+step)//50000)
            for group in optimizer.param_groups:
                group["lr"] = lr
            optimizer.step()
            running_loss += losses.detach().double().sum((1,2))
        train_loss = (running_loss/len(opt)).cpu().numpy()
        del masks,orders,positions,logits,losses,x,w,y,idx
        model.eval()
        val_loss = selection_losses(model,data,selection)
        assert np.isfinite(train_loss).all() and np.isfinite(val_loss).all()
        improved = np.flatnonzero(val_loss<best_loss)
        if len(improved):
            idx = torch.tensor(improved,device="cuda")
            with torch.no_grad():
                for name,p in model.weights.items():
                    best_weights[name].index_copy_(0,idx,p.detach().index_select(0,idx))
            best_loss[improved],best_epoch[improved] = val_loss[improved],epoch
        history.append({"epoch":epoch, "train_loss":train_loss.tolist(), "selection_loss":val_loss.tolist()})
        write_json(folder / "history.json",history)
        progress = {"state":"training", "pid":os.getpid(), "event":event, "seeds":len(seeds),
            "completed_epochs":epoch+1, "total_epochs":epochs,
            "completed_model_epochs":(epoch+1)*len(seeds), "best_epoch_one_based":(best_epoch+1).tolist(),
            "best_selection_loss":best_loss.tolist(), "elapsed_seconds":time.monotonic()-started,
            "latest_epoch_seconds":time.monotonic()-epoch_started}
        write_json(folder / "progress.json",progress)
        print(event,f"epoch {epoch+1}/{epochs} x {len(seeds)} seeds",
              f"selection_BCE min/median/max={val_loss.min():.6f}/{np.median(val_loss):.6f}/{val_loss.max():.6f}",
              f"seconds={progress['latest_epoch_seconds']:.1f}",flush=True)
        if (epoch+1)%5 == 0 or epoch+1 == epochs:
            atomic_save(resume_path,{"protocol_sha256":sha256_file(protocol_path), "model":model.state_dict(),
                "optimizer":optimizer.state_dict(), "best_weights":best_weights,
                "best_loss":torch.from_numpy(best_loss.copy()), "best_epoch":torch.from_numpy(best_epoch.copy()),
                "shuffle_states":[g.get_state() for g in generators], "history":history,"completed_epochs":epoch+1})
    with torch.no_grad():
        for name,p in model.weights.items():
            p.copy_(best_weights[name])
    del best_weights,optimizer
    torch.cuda.empty_cache()
    write_json(folder / "progress.json",{"state":"exporting_and_scoring", "pid":os.getpid(),"event":event,
        "completed_epochs":epochs,"seeds":len(seeds),"exported_seeds":0})
    all_metrics, checks = [], []
    for i,seed in enumerate(seeds):
        seed_folder = folder / f"seed_{seed:03d}"
        seed_folder.mkdir(exist_ok=True)
        native = fresh_model(data["params"],seed)
        state = native.state_dict()
        state.update(model.seed_state(i))
        state.update(data["encoder_state"])
        native.load_state_dict(state,strict=True)
        assert state_digest(native.encoders) == data["encoder_digest"]
        seed_history = {"loss":[h["train_loss"][i] for h in history],
                        "val_loss":[h["selection_loss"][i] for h in history]}
        assert int(np.argmin(seed_history["val_loss"])) == int(best_epoch[i])
        metadata = {"seed":seed,"target_event":event,"protocol_path":str(protocol_path),
            "source_checkpoint_sha256":SOURCE_SHA,"only_waveform_encoder_transferred":True,
            "encoder_frozen_during_target_training":True,"geotechnical":{
                "generator_sha256":data["inverse_meta"]["generator_sha256"],
                "archive_sha256":data["hashes"][str(PAIRED / "runs" / event / "physical_parameters.npz")]}}
        save_checkpoint(native,seed_folder / "best.pt",epoch=int(best_epoch[i]),best_loss=float(best_loss[i]),
                        history=seed_history,metadata=metadata)
        del native,state
        # Reload the portable checkpoint and use the production prediction code.
        native = frozen(load_checkpoint(seed_folder / "best.pt","cuda"))
        probe = opt[:min(16,len(opt))]
        with torch.no_grad():
            batched = model(data["static"][probe][None].expand(len(seeds),-1,-1),
                            data["wave_cache"][data["bank_map"][probe]][None].expand(len(seeds),-1,-1))[i]
            original = cached_logits(native,data["wave_cache"][data["bank_map"][probe]],data["raw"][probe],data["physical"][probe])
            torch.testing.assert_close(batched,original,atol=3e-5,rtol=3e-5)
            error = float((batched-original).abs().max())
            row = int(probe[0]); bank_id = int(data["bank_map"][row])
            direct = native(torch.from_numpy(data["waveforms_cpu"][bank_id:bank_id+1]).cuda(),data["raw"][row:row+1],data["physical"][row:row+1])
            torch.testing.assert_close(direct,original[:1],atol=3e-5,rtol=3e-5)
        logits,probability = predict_native(native,data,spatial)
        record = {"event":event,"seed":seed,"best_epoch":int(best_epoch[i])+1,
                  "selection_loss":float(best_loss[i]),**metric_record(data["labels"][spatial],probability,.5)}
        pred_path = seed_folder / "spatial_predictions.npz"
        np.savez_compressed(pred_path,row_indices=data["rows"][spatial],sample_ids=data["ids"][spatial],
                            labels=data["labels"][spatial],logits=logits,probabilities=probability)
        with np.load(pred_path,allow_pickle=False) as a:
            np.testing.assert_array_equal(a["sample_ids"],data["ids"][spatial])
            recomputed = metric_record(a["labels"],a["probabilities"],.5)
            for field in ("auc","f1","ap","precision","recall","fpr","tn","fp","fn","tp"):
                assert recomputed[field] == record[field]
        write_json(seed_folder / "metrics.json",record)
        all_metrics.append(record)
        checks.append({"seed":seed,"native_batched_logit_max_error":error,
            "source_encoder_exact":True,"full_vs_cached_forward_verified":True,
            "checkpoint_sha256":sha256_file(seed_folder / "best.pt"),"predictions_sha256":sha256_file(pred_path)})
        del native
        if (i+1)%10 == 0 or i+1 == len(seeds):
            write_json(folder / "metrics.json",all_metrics)
            write_json(folder / "progress.json",{"state":"exporting_and_scoring","event":event,
                       "completed_epochs":epochs,"seeds":len(seeds),"exported_seeds":i+1})
            print(event,"EXPORTED",i+1,"/",len(seeds),flush=True)
    assert {p:sha256_file(p) for p in data["hashes"]} == data["hashes"]
    write_json(folder / "verification.json",{"checks":checks,"all_inputs_unchanged":True,
        "metrics_scored_with_original_model":True,"all_predictions_recomputed_after_save":True,
        "all_seeds_same_rows":True,"frozen_encoder_exact":True,"final_holdout_used":False})
    write_json(folder / "metrics.json",all_metrics)
    complete = {"state":"complete","event":event,"completed_seeds":seeds,"epochs_per_seed":epochs,
                "finished_utc":timestamp(),"elapsed_seconds":time.monotonic()-started}
    write_json(folder / "complete.json",complete)
    write_json(folder / "progress.json",complete)
    print(event,"COMPLETE",len(seeds),"seeds",flush=True)
    del model,data
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--event",choices=["noto","Kaikōura","both"],default="both")
    parser.add_argument("--smoke",action="store_true")
    args = parser.parse_args()
    for event in (["noto","Kaikōura"] if args.event == "both" else [args.event]):
        try:
            run_event(event,args.smoke)
        except BaseException as exc:
            folder = OUT / ("smoke" if args.smoke else "runs") / event
            write_json(folder / "failure.json",{"error":repr(exc),"traceback":traceback.format_exc(),"utc":timestamp()})
            raise

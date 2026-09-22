"""Target-local LN inversion and supervised fusion, with frozen Nepal attention.

All production model modules are imported unchanged. Spatial evaluation labels
never enter either optimizer, scaler fitting, or checkpoint selection.
"""
from copy import deepcopy
from datetime import datetime, timezone
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback

WORK = Path(__file__).resolve().parents[2]
ENGINE = WORK / "TransformerLandslide-main/TransformerLandslide-main"
SOURCE_RUN = ENGINE / "checkpoints/nepal_ln_repair_20260920"
SOURCE = ENGINE / "results/ln_repair_interim_20260920T163203/assisted_best_snapshot.pt"
SOURCE_SHA = os.environ.get("NEWPROGRAM_SOURCE_SHA256")
SPATIAL = ENGINE / "results/target_adaptation_aligned_20260915"
REFERENCE = ENGINE / "results/cross_event_aligned_20260915/predictions"
OUT = ENGINE / "results/target_local_ln_20260920"
sys.path[:0] = [str(ENGINE), str(WORK / "MLP-PINN")]

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset
from mlp_pinn.inversion import fit_inverse, export_parameters, load_inverse
from src.checkpoint import load_checkpoint, save_checkpoint, read_checkpoint
from src.common import seed_everything
from src.cross_event import metric_record, state_digest, write_json
from src.dataset_bundle import STATIC_FEATURES, sha256_file
from src.parameter_features import ParameterAugmentedTransformer
from src.traintransformer import _run_epoch, make_optimizer, binary_loss


def now():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


class CachedFrozenWaveform(torch.nn.Module):
    """Differentiable original static/fusion path; only frozen attention is cached."""
    def __init__(self, base, wave_features):
        super().__init__()
        self.base = base
        self.modelparam = base.modelparam
        self.register_buffer("wave_features", wave_features.detach().clone())

    def train(self, mode=True):
        super().train(mode)
        self.base.encoders.eval()
        return self

    def forward(self, bank_ids, covariates, parameters):
        normalized = (parameters.detach() - self.base.geotechnical_mean) / self.base.geotechnical_scale
        static = torch.relu(self.base.const_output(self.base.const_tower(
            torch.cat((covariates, normalized), dim=1))))
        fused = torch.cat((self.wave_features[bank_ids], static), dim=1)
        return self.base.classifier(self.base.mlp(fused))


def prepare(event, folder, smoke):
    split_path = SPATIAL / "splits" / f"{event}.csv"
    spatial = read(SPATIAL / "protocol_lock.json")
    assert sha256_file(split_path) == spatial["events"][event]["manifest_sha256"]
    split = pd.read_csv(split_path, dtype={"sample_id": str})
    pool = split.loc[split.partition == "adaptation_pool", "array_row_index"].to_numpy(np.int64)
    outer = split.loc[split.partition == "internal_validation", "array_row_index"].to_numpy(np.int64)
    # No label-stratified or metric-dependent split. Match the source 30% selection budget.
    opt, selection = train_test_split(pool, test_size=.3, random_state=420, shuffle=True)
    if smoke:
        opt, selection, outer = opt[:160], selection[:40], opt[160:200]
    fit, inverse_selection = train_test_split(opt, test_size=.2, random_state=420, shuffle=True)
    assert not (set(opt) & set(selection) or set(opt) & set(outer) or set(selection) & set(outer))
    assert set(fit) | set(inverse_selection) == set(opt)
    assert set(opt) | set(selection) <= set(pool)
    assert not (set(pool) & set(split.loc[split.partition != "adaptation_pool", "array_row_index"]))
    train_blocks = set(split.loc[split.array_row_index.isin(pool), "spatial_block_id"])
    outer_blocks = set(split.loc[split.array_row_index.isin(outer), "spatial_block_id"])
    if not smoke:
        assert not train_blocks & outer_blocks
    groups = {"classifier_optimization": opt, "classifier_selection": selection,
              "spatial_evaluation": outer, "inverse_fit": fit, "inverse_selection": inverse_selection}
    selected_rows = np.concatenate((opt, selection, outer))
    split_lookup = split.set_index("array_row_index")
    ids = split_lookup.loc[selected_rows, "sample_id"].to_numpy(str)
    mapping = {int(row): pos for pos, row in enumerate(selected_rows)}
    positions = {name: np.array([mapping[int(r)] for r in rows], dtype=np.int64) for name, rows in groups.items()}
    for name, rows in groups.items():
        pd.DataFrame({"array_row_index": rows, "sample_id": split_lookup.loc[rows, "sample_id"].to_numpy()}).to_csv(
            folder / f"{name}_ids.csv", index=False, encoding="utf-8")
    protocol = {"created_utc": now(), "event": event, "seed": 420,
        "source_checkpoint": str(SOURCE), "source_sha256": SOURCE_SHA, "source_epoch_one_based": None,
        "source_transfer_scope": "encoders only; frozen including dropout eval mode",
        "target_waveforms": "own event waveform bank, encoded with frozen Nepal weights",
        "target_initialized_from_scratch": ["inverse", "const_tower", "const_output", "mlp", "classifier"],
        "counts": {k: len(v) for k, v in groups.items()}, "available_adaptation_pool": len(pool),
        "spatial_split_sha256": sha256_file(split_path), "optimization_blocks": len(train_blocks),
        "spatial_evaluation_blocks": len(outer_blocks), "classifer_selection_fraction": .3,
        "inverse_selection_fraction_of_optimization": .2,
        "scaler_fit_scope": "inverse: inverse_fit; static/physical fusion: classifier_optimization",
        "selection_rule": "minimum own selection BCE; spatial evaluation excluded",
        "threshold": .5, "threshold_rule": "p > 0.5", "threshold_searches": 0,
        "final_holdout_used": False, "buffers_used": False, "monitor_enabled": False,
        "nepal_remains_paused": True, "smoke_only": smoke,
        "evaluation_scope": "previously used spatial internal validation, not pristine final test",
        "inverse_settings": read(SOURCE_RUN / "system_config.json")["inverse"],
        "classifier_settings": read(SOURCE_RUN / "assisted_config.json")}
    # Persist the complete label-independent protocol and row allocation first.
    write_json(folder / "protocol.json", protocol)
    np.savez_compressed(folder / "split_rows.npz", **groups)
    with np.load(REFERENCE / f"{event}_development.npz", allow_pickle=False) as a:
        reference_rows = a["row_indices"]
        lookup = {int(r): i for i, r in enumerate(reference_rows)}
        p = np.array([lookup[int(r)] for r in selected_rows])
        np.testing.assert_array_equal(ids, a["sample_ids"][p])
        labels = a["labels"][p].reshape(-1).astype(np.float32)
    root = WORK / "Dataset" / event
    # No access to labels.npy or final-holdout labels.
    index = pd.read_csv(root / "sample_index.csv", usecols=["array_row_index", "unit_id"])
    expected_ids = np.array([event + ":" + value for value in index.set_index("array_row_index").loc[selected_rows, "unit_id"]])
    np.testing.assert_array_equal(ids, expected_ids)
    covars = np.asarray(np.load(root / "covars_extended.npy", mmap_mode="r")[selected_rows], dtype=np.float32)
    assert np.isfinite(covars).all() and np.isin(labels, [0, 1]).all()
    table = pd.DataFrame(covars, columns=STATIC_FEATURES)
    table["sample_id"], table["Landslide"] = ids, labels
    bank_map = np.asarray(np.load(root / "waveform_index.npy", mmap_mode="r")[selected_rows], dtype=np.int64)
    bank = np.load(root / "waveform_bank.npy", mmap_mode="r")
    assert bank.shape[1:] == (3, 6513)
    used_bank, local_map = np.unique(bank_map, return_inverse=True)
    waves = np.asarray(bank[used_bank].transpose(0, 2, 1), dtype=np.float32).copy()
    assert np.isfinite(waves).all()
    protocol["positive_counts"] = {k: int(labels[p].sum()) for k, p in positions.items()}
    protocol["used_waveform_bank_ids"] = used_bank.tolist()
    write_json(folder / "protocol.json", protocol)
    np.savez_compressed(folder / "selected_rows.npz", row_indices=selected_rows, sample_ids=ids,
                        labels=labels, bank_indices=bank_map)
    return table, positions, waves, local_map, protocol


def cache_and_verify(model, waves, mapping, covars, parameters, labels, positions, device):
    model.eval()
    # no_grad, rather than inference_mode, permits use of cached tensors in autograd.
    with torch.no_grad():
        wave_features = []
        for wave in waves:
            x = torch.from_numpy(wave[None]).to(device)
            for encoder in model.encoders:
                x = encoder(x)
            wave_features.append(x.mean(dim=2 if model.pooling == "legacy_features" else 1))
        cache = torch.cat(wave_features)
    wrapper = CachedFrozenWaveform(model, cache)
    # Cover every waveform bank entry that occurs in the optimization sample.
    opt = positions["classifier_optimization"]
    probe = np.array([opt[np.flatnonzero(mapping[opt] == k)[0]] for k in np.unique(mapping[opt])])
    max_error = 0.
    wrapper.eval()
    with torch.no_grad():
        for p in probe:
            x, c, g = [torch.from_numpy(a).to(device) for a in
                       (waves[mapping[p]:mapping[p]+1], covars[p:p+1], parameters[p:p+1])]
            direct = model(x, c, g)
            cached = wrapper(torch.tensor([mapping[p]], device=device), c, g)
            torch.testing.assert_close(direct, cached, atol=2e-5, rtol=2e-5)
            max_error = max(max_error, float((direct-cached).abs().max()))
    # Verify the differentiable cached path has the same trainable gradients.
    p = int(probe[0])
    x, c, g, y = [torch.from_numpy(a).to(device) for a in
                  (waves[mapping[p]:mapping[p]+1], covars[p:p+1], parameters[p:p+1], labels[p:p+1, None])]
    model.zero_grad(set_to_none=True)
    binary_loss(model(x, c, g), y, model.modelparam).backward()
    expected = {n: v.grad.detach().clone() for n, v in model.named_parameters() if v.requires_grad}
    model.zero_grad(set_to_none=True)
    binary_loss(wrapper(torch.tensor([mapping[p]], device=device), c, g), y, model.modelparam).backward()
    for n, v in model.named_parameters():
        if v.requires_grad:
            torch.testing.assert_close(v.grad, expected[n], atol=2e-5, rtol=2e-4)
        else:
            assert v.grad is None
    model.zero_grad(set_to_none=True)
    wrapper.train()
    assert not any(m.training for m in model.encoders.modules())
    assert model.mlp.training and model.const_tower.training
    return wrapper, {"max_full_vs_cached_logit_error": max_error,
        "optimization_waveform_ids_checked": len(probe), "cached_gradient_parity": True,
        "frozen_encoder_no_gradient": True, "frozen_encoder_dropout_disabled": True}


@torch.no_grad()
def predict(wrapper, dataset, device):
    wrapper.eval()
    logits = []
    for bank, c, g, _ in DataLoader(dataset, batch_size=256, shuffle=False):
        logits.append(wrapper(bank.to(device), c.to(device), g.to(device)).cpu())
    z = torch.cat(logits)
    return z.numpy().reshape(-1), z.sigmoid().numpy().reshape(-1)


def run(event, smoke=False):
    folder = OUT / ("smoke" if smoke else "runs") / event
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "metrics.json").exists():
        raise FileExistsError(f"Completed run exists: {folder}")
    torch.set_num_threads(2)
    device = torch.device("cuda")
    started = time.monotonic()
    assert SOURCE_SHA and sha256_file(SOURCE) == SOURCE_SHA, "Set NEWPROGRAM_SOURCE_SHA256 to the independently verified source checkpoint SHA-256."
    assert read(SOURCE_RUN / "job_state.json")["state"] == "paused"
    source_files = [*sorted((ENGINE / "src").glob("*.py")),
                    *sorted((WORK / "MLP-PINN/mlp_pinn").glob("*.py")),
                    SOURCE_RUN / "assisted/best.pt", SOURCE_RUN / "assisted/last.pt",
                    SOURCE_RUN / "inverse_parameters.pt", SOURCE_RUN / "system_config.json",
                    SOURCE_RUN / "assisted_config.json", Path(__file__)]
    hashes = {str(p): sha256_file(p) for p in source_files}
    write_json(folder / "input_identity.json", hashes)
    status_path = folder / "progress.json"
    write_json(status_path, {"state": "preparing", "pid": os.getpid(), "started_utc": now(), "event": event})
    table, positions, waves, mapping, protocol = prepare(event, folder, smoke)
    covars = table[list(STATIC_FEATURES)].to_numpy(np.float32)
    labels = table.Landslide.to_numpy(np.float32)
    ids = table.sample_id.to_numpy(str)
    opt = positions["classifier_optimization"]
    inverse_cfg = deepcopy(protocol["inverse_settings"])
    if smoke:
        inverse_cfg["training"]["epochs"] = 2
    inverse_path = folder / "inverse_parameters.pt"
    write_json(status_path, {"state": "inverse_training", "pid": os.getpid(), "event": event,
                            "training_counts": protocol["counts"]})
    print(event, "INVERSE_START", protocol["counts"], flush=True)
    if inverse_path.exists():
        inverter, prep, provenance = load_inverse(inverse_path, device)
        assert provenance["fit_sample_ids"] == ids[positions["inverse_fit"]].tolist()
        assert provenance["selection_sample_ids"] == ids[positions["inverse_selection"]].tolist()
        assert provenance["training"]["epochs"] == inverse_cfg["training"]["epochs"]
    else:
        inverter, prep, provenance = fit_inverse(table.iloc[opt], ids[positions["inverse_fit"]],
            ids[positions["inverse_selection"]], model_config=inverse_cfg["model"],
            training=inverse_cfg["training"], preprocessing=inverse_cfg["preprocessing"],
            checkpoint_path=inverse_path, device=device)
    assert prep.fit_rows == len(positions["inverse_fit"])
    parameter_path = folder / "physical_parameters.npz"
    export_parameters(inverter, prep, provenance, table.drop(columns="Landslide"), parameter_path,
                      checkpoint_sha256=sha256_file(inverse_path), require_nondegenerate=True)
    with np.load(parameter_path, allow_pickle=False) as a:
        parameters = a["parameters"].copy()
        np.testing.assert_array_equal(ids, a["sample_ids"])
        inverse_meta = json.loads(a["metadata_json"].item())
    inverse_summary = {"epochs_completed": len(provenance["history"]),
        "best_epoch_one_based": provenance["best_epoch"] + 1,
        "selection_loss": provenance["history"][provenance["best_epoch"]]["val_loss"],
        "fit_rows": len(positions["inverse_fit"]), "selection_rows": len(positions["inverse_selection"]),
        "parameter_health": inverse_meta["parameter_health"], "partitions": {}}
    for name in ("classifier_optimization", "classifier_selection", "spatial_evaluation"):
        values = parameters[positions[name]]
        inverse_summary["partitions"][name] = {"rows": len(values),
            "min_phi_q": values.min(0).tolist(), "max_phi_q": values.max(0).tolist(),
            "mean_phi_q": values.mean(0).tolist(), "std_phi_q": values.std(0).tolist()}
    write_json(folder / "inverse_summary.json", inverse_summary)
    del inverter
    gc.collect()
    torch.cuda.empty_cache()
    seed_everything(420)
    modelparam = deepcopy(protocol["classifier_settings"]["modelparam"])
    modelparam["static_preprocessing"] = {"mode": "robust_asinh", "feature_names": list(STATIC_FEATURES)}
    modelparam.pop("geotechnical_mean", None)
    modelparam.pop("geotechnical_scale", None)
    model = ParameterAugmentedTransformer(modelparam)
    initial = {n: p.detach().clone() for n, p in model.named_parameters() if not n.startswith("encoders.")}
    donor = read_checkpoint(SOURCE)
    assert donor["epoch"] == 12
    encoder_state = {k.removeprefix("encoders."): v for k, v in donor["model_state_dict"].items() if k.startswith("encoders.")}
    model.encoders.load_state_dict(encoder_state, strict=True)
    for n, p in model.named_parameters():
        if not n.startswith("encoders."):
            torch.testing.assert_close(p, initial[n], atol=0, rtol=0)
    model.encoders.requires_grad_(False).eval()
    model.fit_static_scaler(covars[opt])
    model.fit_parameter_scaler(parameters[opt])
    np.testing.assert_array_equal(model.geotechnical_mean.numpy(), parameters[opt].mean(0))
    np.testing.assert_array_equal(model.geotechnical_scale.numpy(), parameters[opt].std(0))
    model.to(device)
    encoder_hash = state_digest(model.encoders)
    wrapper, verification = cache_and_verify(model, waves, mapping, covars, parameters, labels, positions, device)
    del donor
    seed_everything(420)
    datasets = {name: TensorDataset(torch.from_numpy(mapping[p]), torch.from_numpy(covars[p]),
                torch.from_numpy(parameters[p]), torch.from_numpy(labels[p, None])) for name, p in positions.items()}
    train_loader = DataLoader(datasets["classifier_optimization"], batch_size=16, shuffle=True,
                              generator=torch.Generator().manual_seed(420), num_workers=0)
    val_loader = DataLoader(datasets["classifier_selection"], batch_size=16, shuffle=False, num_workers=0)
    optimizer, scheduler = make_optimizer(model)
    epochs = 1 if smoke else int(protocol["classifier_settings"]["trainparam"]["nepoch"])
    history, best_loss, best_epoch = {}, float("inf"), -1
    metadata = {"protocol_path": str(folder / "protocol.json"), "source_encoder_sha256": encoder_hash,
        "source_checkpoint_sha256": SOURCE_SHA, "only_waveform_encoder_transferred": True,
        "encoder_frozen_during_target_training": True, "target_event": event,
        "geotechnical": {"generator_sha256": inverse_meta["generator_sha256"],
                         "archive_sha256": sha256_file(parameter_path)}, "final_holdout_used": False}
    write_json(folder / "pretraining_verification.json", verification)
    print(event, "CLASSIFIER_START", verification, flush=True)
    for epoch in range(epochs):
        logs = _run_epoch(wrapper, train_loader, device, False, optimizer, scheduler)
        logs.update({"val_" + k: v for k, v in _run_epoch(wrapper, val_loader, device, False).items()})
        for key, value in logs.items():
            history.setdefault(key, []).append(value)
        assert state_digest(model.encoders) == encoder_hash
        if logs["val_loss"] < best_loss:
            best_loss, best_epoch = logs["val_loss"], epoch
            save_checkpoint(model, folder / "assisted/best.pt", epoch=epoch, best_loss=best_loss,
                            history=history, metadata=metadata)
        save_checkpoint(model, folder / "assisted/last.pt", optimizer=optimizer, scheduler=scheduler,
                        epoch=epoch, best_loss=best_loss, history=history, metadata=metadata)
        write_json(folder / "history.json", history)
        write_json(status_path, {"state": "classifier_training", "pid": os.getpid(), "event": event,
            "completed_epochs": epoch+1, "total_epochs": epochs, "best_epoch_one_based": best_epoch+1,
            "best_selection_loss": best_loss, "latest": logs, "elapsed_seconds": time.monotonic()-started})
        print(f"{event} Fusion epoch {epoch+1}/{epochs} loss={logs['loss']:.6f} "
              f"val_loss={logs['val_loss']:.6f} val_auc={logs['val_auc']:.6f} val_f1={logs['val_f1']:.6f}", flush=True)
    model.load_state_dict(read_checkpoint(folder / "assisted/best.pt")["model_state_dict"])
    assert state_digest(model.encoders) == encoder_hash
    changed = {n: float((p.detach().cpu()-initial[n]).abs().max()) for n, p in model.named_parameters() if n in initial}
    for prefix in ("const_tower.", "const_output.", "mlp.", "classifier."):
        assert max(v for k, v in changed.items() if k.startswith(prefix)) > 0
    # Recheck full inference after training and after checkpoint serialization.
    wrapper, final_parity = cache_and_verify(model, waves, mapping, covars, parameters, labels, positions, device)
    records = []
    for name in ("classifier_optimization", "classifier_selection", "spatial_evaluation"):
        p = positions[name]
        logits, probability = predict(wrapper, datasets[name], device)
        y = labels[p]
        result = {"event": event, "model": "local_inverse_frozen_nepal_waveform_local_fusion", "partition": name,
                  **metric_record(y, probability, .5)}
        result["loss"] = float(torch.nn.functional.binary_cross_entropy_with_logits(torch.from_numpy(logits), torch.from_numpy(y)))
        np.savez_compressed(folder / f"{name}_predictions.npz", sample_ids=ids[p], labels=y,
            row_indices=np.load(folder / "selected_rows.npz")["row_indices"][p], logits=logits,
            probabilities=probability, parameters=parameters[p])
        with np.load(folder / f"{name}_predictions.npz", allow_pickle=False) as a:
            yy, pp = a["labels"], a["probabilities"]
            assert abs(roc_auc_score(yy, pp) - result["auc"]) < 1e-12
            assert abs(average_precision_score(yy, pp) - result["ap"]) < 1e-12
            tn, fp, fn, tp = map(int, confusion_matrix(yy, pp > .5, labels=[0, 1]).ravel())
            assert [tn, fp, fn, tp] == [result[k] for k in ("tn", "fp", "fn", "tp")]
            assert abs(2*tp/(2*tp+fp+fn)-result["f1"]) < 1e-12
        records.append(result)
    # The old transfer result is rescored on these exact spatial rows only.
    with np.load(SOURCE.parent / f"{event}_development.npz", allow_pickle=False) as a:
        outer_ids = ids[positions["spatial_evaluation"]]
        lookup = {str(value): i for i, value in enumerate(a["sample_ids"])}
        p = np.array([lookup[value] for value in outer_ids])
        np.testing.assert_array_equal(a["labels"][p].reshape(-1), labels[positions["spatial_evaluation"]])
        for name, key in (("frozen_nepal_repaired_best13", "repaired_probabilities"), ("frozen_nepal_baseline", "baseline_probabilities")):
            records.append({"event": event, "model": name, "partition": "spatial_evaluation",
                            **metric_record(labels[positions["spatial_evaluation"]], a[key][p], .5)})
    assert {str(p): sha256_file(p) for p in source_files} == hashes
    assert SOURCE_SHA and sha256_file(SOURCE) == SOURCE_SHA, "Set NEWPROGRAM_SOURCE_SHA256 to the independently verified source checkpoint SHA-256."
    verification.update(final_parity=final_parity, encoder_sha256=encoder_hash,
        encoder_identical_before_after=True, source_files_unchanged=True, static_and_fusion_updated=True,
        target_scalers_fit_on_optimization_only=True, only_nepal_encoders_loaded=True,
        saved_metrics_independently_recomputed=True, final_holdout_used=False,
        parameter_checkpoint_sha256=sha256_file(inverse_path), classifier_checkpoint_sha256=sha256_file(folder / "assisted/best.pt"),
        elapsed_seconds=time.monotonic()-started)
    write_json(folder / "verification.json", verification)
    write_json(folder / "metrics.json", records)
    write_json(status_path, {"state": "complete", "pid": os.getpid(), "event": event, "completed_utc": now(),
        "inverse_epochs": inverse_summary["epochs_completed"], "classifier_epochs": epochs,
        "best_classifier_epoch_one_based": best_epoch+1, "best_selection_loss": best_loss,
        "spatial_metrics": records[2], "elapsed_seconds": time.monotonic()-started})
    print(event, "COMPLETE", json.dumps(records[2], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--event", required=True, choices=["noto", "Kaikōura"])
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    try:
        run(args.event, args.smoke)
    except BaseException as exc:
        destination = OUT / ("smoke" if args.smoke else "runs") / args.event
        write_json(destination / "failure.json", {"error": repr(exc), "traceback": traceback.format_exc(), "utc": now()})
        raise

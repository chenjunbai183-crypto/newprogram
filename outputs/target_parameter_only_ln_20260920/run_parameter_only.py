"""Paired 12+2 static-only ablation of the completed target-local LN runs.

No waveform arrays, bank assignments, or Nepal trained weights are model inputs.
The two target inverters, row partitions, and scaling statistics are reused.
Shared layers start at exactly the same seed-420 initialization as the wave arm;
the first MLP drops only the 6513 waveform columns and preserves its static ones.
"""
from copy import deepcopy
from datetime import datetime, timezone
import argparse
import json
import os
from pathlib import Path
import sys
import time
import traceback

WORK = Path(__file__).resolve().parents[2]
ENGINE = WORK / "TransformerLandslide-main/TransformerLandslide-main"
PAIRED = ENGINE / "results/target_local_ln_20260920"
OUT = ENGINE / "results/target_parameter_only_ln_20260920"
NEPAL = ENGINE / "checkpoints/nepal_ln_repair_20260920"
sys.path[:0] = [str(ENGINE)]

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score
from src.checkpoint import read_checkpoint, save_checkpoint
from src.common import seed_everything
from src.cross_event import metric_record, write_json
from src.dataset_bundle import sha256_file, STATIC_FEATURES
from src.parameter_features import ParameterAugmentedTransformer
from src.traintransformer import _run_epoch, make_optimizer, binary_loss


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


class ParameterOnlyLN(nn.Module):
    model_type = "parameter_only_ln"

    def __init__(self, modelparam):
        super().__init__()
        self.modelparam = deepcopy(modelparam)
        # Fresh, untrained reference construction preserves the wave arm's RNG
        # initialization order. Its encoder is discarded without a forward call.
        fresh = ParameterAugmentedTransformer(self.modelparam)
        self.const_tower, self.const_output = fresh.const_tower, fresh.const_output
        self.mlp, self.classifier = fresh.mlp, fresh.classifier
        self.wave_width = fresh.timewindow if fresh.pooling == "legacy_features" else fresh.timefeature
        full_first = self.mlp[0]
        first = nn.Linear(int(self.modelparam["outfeatures"]), full_first.out_features)
        with torch.no_grad():
            first.weight.copy_(full_first.weight[:, self.wave_width:])
            first.bias.copy_(full_first.bias)
        self.mlp[0] = first
        self.register_buffer("geotechnical_mean", fresh.geotechnical_mean.detach().clone())
        self.register_buffer("geotechnical_scale", fresh.geotechnical_scale.detach().clone())

    def fit_scalers(self, covariates, parameters):
        self.modelparam["static_preprocessing"] = self.const_tower.input_scaler.fit(covariates)
        ParameterAugmentedTransformer.fit_parameter_scaler(self, parameters)

    def forward(self, covariates, parameters):
        normalized = (parameters.detach() - self.geotechnical_mean) / self.geotechnical_scale
        static = torch.relu(self.const_output(self.const_tower(torch.cat((covariates, normalized), dim=1))))
        return self.classifier(self.mlp(static))


def load_parameter_only(path, device="cpu"):
    payload = read_checkpoint(path)
    if payload["model_type"] != ParameterOnlyLN.model_type:
        raise ValueError("Expected a parameter-only LN checkpoint.")
    model = ParameterOnlyLN(payload["modelparam"])
    model.load_state_dict(payload["model_state_dict"], strict=True)
    return model.to(device).eval()


def verify_shared_initialization(model, params, covars, physical, y, opt):
    seed_everything(420)
    reference = ParameterAugmentedTransformer(params)
    reference.fit_static_scaler(covars[opt])
    reference.fit_parameter_scaler(physical[opt])
    reference.eval()
    model.eval()
    reference_state = reference.state_dict()
    for name, value in model.state_dict().items():
        expected = reference_state[name]
        if name == "mlp.0.weight":
            expected = expected[:, model.wave_width:]
        torch.testing.assert_close(value.cpu(), expected, atol=0, rtol=0)
    c, g, labels = [torch.from_numpy(a[opt[:16]].copy()) for a in (covars, physical, y[:, None])]
    normalized = (g - reference.geotechnical_mean) / reference.geotechnical_scale
    static = torch.relu(reference.const_output(reference.const_tower(torch.cat((c, normalized), dim=1))))
    zero_wave = torch.zeros((len(c), model.wave_width), dtype=static.dtype)
    expected_output = reference.classifier(reference.mlp(torch.cat((zero_wave, static), dim=1)))
    actual = model(c, g)
    torch.testing.assert_close(actual, expected_output, atol=2e-6, rtol=2e-5)
    binary_loss(expected_output, labels, reference.modelparam).backward()
    binary_loss(actual, labels, model.modelparam).backward()
    reference_params = dict(reference.named_parameters())
    for name, value in model.named_parameters():
        expected = reference_params[name].grad
        if name == "mlp.0.weight":
            expected = expected[:, model.wave_width:]
        torch.testing.assert_close(value.grad, expected, atol=2e-6, rtol=2e-4)
    model.zero_grad(set_to_none=True)
    assert not hasattr(model, "encoders")
    assert all(not name.startswith("encoders.") for name in model.state_dict())
    return {"shared_initial_weights_exact": True, "zero_waveform_logit_parity": True,
            "zero_waveform_gradient_parity": True, "waveform_encoder_absent": True,
            "max_zero_waveform_logit_difference": float((actual-expected_output).detach().abs().max()),
            "trainable_parameters": sum(p.numel() for p in model.parameters()),
            "wave_arm_trainable_parameters": sum(p.numel() for n, p in reference.named_parameters() if not n.startswith("encoders."))}


@torch.no_grad()
def predict(model, data, device):
    model.eval()
    logits = torch.cat([model(c.to(device), g.to(device)).cpu()
                        for c, g, _ in DataLoader(data, batch_size=256, shuffle=False)])
    return logits.numpy().reshape(-1), logits.sigmoid().numpy().reshape(-1)


def run(event, smoke=False):
    torch.set_num_threads(2)
    started = time.monotonic()
    paired = PAIRED / "runs" / event
    folder = OUT / ("smoke" if smoke else "runs") / event
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "metrics.json").exists():
        raise FileExistsError(f"Completed experiment exists: {folder}")
    source_protocol = read(paired / "protocol.json")
    assert read(paired / "progress.json")["state"] == "complete"
    assert read(NEPAL / "job_state.json")["state"] == "paused"
    inputs = [Path(__file__), *sorted((ENGINE / "src").glob("*.py")),
        paired / "protocol.json", paired / "split_rows.npz", paired / "selected_rows.npz",
        paired / "physical_parameters.npz", paired / "inverse_parameters.pt", paired / "assisted/best.pt",
        paired / "history.json", paired / "metrics.json", paired / "spatial_evaluation_predictions.npz",
        WORK / "Dataset" / event / "covars_extended.npy",
        NEPAL / "assisted/best.pt", NEPAL / "assisted/last.pt", NEPAL / "inverse_parameters.pt"]
    hashes = {str(p): sha256_file(p) for p in inputs}
    write_json(folder / "input_identity.json", hashes)
    with np.load(paired / "selected_rows.npz", allow_pickle=False) as a:
        rows, ids, labels = a["row_indices"].copy(), a["sample_ids"].copy(), a["labels"].reshape(-1).copy()
    with np.load(paired / "split_rows.npz", allow_pickle=False) as a:
        row_groups = {k: a[k].copy() for k in a.files if k.startswith("classifier_") or k == "spatial_evaluation"}
    row_to_pos = {int(row): i for i, row in enumerate(rows)}
    positions = {name: np.array([row_to_pos[int(r)] for r in rs]) for name, rs in row_groups.items()}
    if smoke:
        positions = {"classifier_optimization": positions["classifier_optimization"][:160],
                     "classifier_selection": positions["classifier_selection"][:40],
                     "spatial_evaluation": positions["classifier_optimization"][160:200]}
    opt, sel, spatial = [positions[name] for name in ("classifier_optimization", "classifier_selection", "spatial_evaluation")]
    assert not (set(opt)&set(sel) or set(opt)&set(spatial) or set(sel)&set(spatial))
    covars = np.asarray(np.load(WORK / "Dataset" / event / "covars_extended.npy", mmap_mode="r")[rows], dtype=np.float32)
    with np.load(paired / "physical_parameters.npz", allow_pickle=False) as a:
        np.testing.assert_array_equal(ids, a["sample_ids"])
        physical = a["parameters"].copy()
        inversion_meta = json.loads(a["metadata_json"].item())
    assert np.isfinite(covars).all() and np.isfinite(physical).all()
    assert np.isin(labels, [0, 1]).all()
    assert inversion_meta["checkpoint_sha256"] == hashes[str(paired / "inverse_parameters.pt")]
    expected_opt_ids = set(ids[positions["classifier_optimization"]]) if not smoke else set(ids[row_to_pos[int(r)]] for r in row_groups["classifier_optimization"])
    assert set(inversion_meta["provenance"]["fit_sample_ids"]) | set(inversion_meta["provenance"]["selection_sample_ids"]) == expected_opt_ids
    params = deepcopy(source_protocol["classifier_settings"]["modelparam"])
    params["static_preprocessing"] = {"mode": "robust_asinh", "feature_names": list(STATIC_FEATURES)}
    params.pop("geotechnical_mean", None)
    params.pop("geotechnical_scale", None)
    seed_everything(420)
    model = ParameterOnlyLN(params)
    model.fit_scalers(covars[opt], physical[opt])
    if not smoke:
        wave_payload = read_checkpoint(paired / "assisted/best.pt")
        assert model.modelparam["static_preprocessing"] == wave_payload["modelparam"]["static_preprocessing"]
        for name in ("geotechnical_mean", "geotechnical_scale"):
            assert model.modelparam[name] == wave_payload["modelparam"][name]
    verification = verify_shared_initialization(model, params, covars, physical, labels, opt)
    protocol = {"created_utc": datetime.now(timezone.utc).isoformat(), "event": event,
        "input_features": [*STATIC_FEATURES, "phi_rad", "cohesion_per_thickness_kpa_per_m"],
        "waveform_inputs": False, "waveform_encoder": False, "waveform_data_files_opened": 0,
        "nepal_trained_weights_loaded_into_model": False, "inverse_retrained": False,
        "paired_run": str(paired), "paired_input_sha256": hashes,
        "counts": {k: len(v) for k, v in positions.items()},
        "scalers": "identical to wave arm; fitted only on classifier optimization",
        "shared_initialization": "exact same seed-420 shared weights; drop only waveform columns in first MLP",
        "epochs": 1 if smoke else 20, "batch_size": 16, "seed": 420,
        "optimizer": "same Adam and scheduler as paired wave arm", "apply_class_weights": False,
        "selection_rule": "minimum classifier_selection BCE", "threshold": .5,
        "threshold_rule": "p > 0.5", "threshold_searches": 0, "final_holdout_used": False,
        "nepal_remains_paused": True, "monitor_enabled": False, "smoke_only": smoke,
        "architecture_counts": verification}
    write_json(folder / "protocol.json", protocol)
    write_json(folder / "preflight.json", verification)
    np.savez_compressed(folder / "split_rows.npz", **{k: rows[p] for k, p in positions.items()})
    initial = {n: p.detach().clone() for n, p in model.named_parameters()}
    device = torch.device("cuda")
    model.to(device)
    data = {name: TensorDataset(torch.from_numpy(covars[p]), torch.from_numpy(physical[p]),
                               torch.from_numpy(labels[p, None])) for name, p in positions.items()}
    seed_everything(420)
    train_loader = DataLoader(data["classifier_optimization"], batch_size=16, shuffle=True,
                             generator=torch.Generator().manual_seed(420), num_workers=0)
    val_loader = DataLoader(data["classifier_selection"], batch_size=16, shuffle=False, num_workers=0)
    optimizer, scheduler = make_optimizer(model)
    history, best_loss, best_epoch = {}, float("inf"), -1
    metadata = {"protocol_path": str(folder / "protocol.json"), "target_event": event,
        "parameter_only": True, "waveform_used": False, "paired_run": str(paired),
        "geotechnical": {"generator_sha256": inversion_meta["generator_sha256"],
                         "archive_sha256": hashes[str(paired / "physical_parameters.npz")]}}
    print(event, "PARAMETER_ONLY_START", verification, flush=True)
    for epoch in range(protocol["epochs"]):
        logs = _run_epoch(model, train_loader, device, False, optimizer, scheduler)
        logs.update({"val_"+k: v for k, v in _run_epoch(model, val_loader, device, False).items()})
        for k, v in logs.items():
            history.setdefault(k, []).append(v)
        if logs["val_loss"] < best_loss:
            best_loss, best_epoch = logs["val_loss"], epoch
            save_checkpoint(model, folder / "best.pt", epoch=epoch, best_loss=best_loss,
                            history=history, metadata=metadata)
        save_checkpoint(model, folder / "last.pt", epoch=epoch, best_loss=best_loss, history=history,
                        metadata=metadata, optimizer=optimizer, scheduler=scheduler)
        write_json(folder / "history.json", history)
        write_json(folder / "progress.json", {"state": "training", "pid": os.getpid(), "event": event,
            "completed_epochs": epoch+1, "total_epochs": protocol["epochs"], "best_epoch_one_based": best_epoch+1,
            "best_selection_loss": best_loss, "latest": logs, "elapsed_seconds": time.monotonic()-started})
        print(f"{event} epoch {epoch+1}/{protocol['epochs']} loss={logs['loss']:.6f} "
              f"val_loss={logs['val_loss']:.6f} val_auc={logs['val_auc']:.6f} val_f1={logs['val_f1']:.6f}", flush=True)
    model.load_state_dict(read_checkpoint(folder / "best.pt")["model_state_dict"])
    loaded = load_parameter_only(folder / "best.pt", device)
    model.eval()
    with torch.no_grad():
        c, g, _ = next(iter(DataLoader(data["classifier_optimization"], batch_size=16)))
        torch.testing.assert_close(model(c.to(device), g.to(device)), loaded(c.to(device), g.to(device)), atol=0, rtol=0)
    for prefix in ("const_tower.", "const_output.", "mlp.", "classifier."):
        assert max(float((p.detach().cpu()-initial[n]).abs().max()) for n, p in model.named_parameters() if n.startswith(prefix)) > 0
    records = []
    for name, p in positions.items():
        logits, probability = predict(loaded, data[name], device)
        result = {"event": event, "model": "parameters_only_12_plus_2", "partition": name,
                  **metric_record(labels[p], probability, .5)}
        result["loss"] = float(torch.nn.functional.binary_cross_entropy_with_logits(torch.from_numpy(logits), torch.from_numpy(labels[p])))
        pred_path = folder / f"{name}_predictions.npz"
        np.savez_compressed(pred_path, row_indices=rows[p], sample_ids=ids[p], labels=labels[p],
                            logits=logits, probabilities=probability, parameters=physical[p])
        with np.load(pred_path, allow_pickle=False) as a:
            y, pr = a["labels"], a["probabilities"]
            assert abs(roc_auc_score(y, pr)-result["auc"]) < 1e-12
            assert abs(average_precision_score(y, pr)-result["ap"]) < 1e-12
            tn, fp, fn, tp = map(int, confusion_matrix(y, pr > .5, labels=[0, 1]).ravel())
            assert [tn, fp, fn, tp] == [result[k] for k in ("tn", "fp", "fn", "tp")]
            assert abs(2*tp/(2*tp+fp+fn)-result["f1"]) < 1e-12
        records.append(result)
    if not smoke:
        with np.load(paired / "spatial_evaluation_predictions.npz", allow_pickle=False) as a:
            np.testing.assert_array_equal(ids[spatial], a["sample_ids"])
            np.testing.assert_array_equal(rows[spatial], a["row_indices"])
            np.testing.assert_array_equal(labels[spatial], a["labels"])
            np.testing.assert_array_equal(physical[spatial], a["parameters"])
            records.append({"event": event, "model": "parameters_plus_frozen_nepal_waveform", "partition": "spatial_evaluation",
                            **metric_record(a["labels"], a["probabilities"], .5)})
        old = next(r for r in read(paired / "metrics.json") if r["partition"] == "spatial_evaluation" and r["model"] == "local_inverse_frozen_nepal_waveform_local_fusion")
        for key in ("auc", "ap", "f1", "precision", "recall", "fpr"):
            assert abs(records[-1][key]-old[key]) < 1e-12
        write_json(folder / "waveform_gain.json", {k: records[-1][k]-records[2][k]
                   for k in ("auc", "ap", "f1", "precision", "recall", "fpr")})
    assert int(np.argmin(history["val_loss"])) == best_epoch
    assert {str(p): sha256_file(p) for p in inputs} == hashes
    verification.update(checkpoint_roundtrip_exact=True, all_static_layers_updated=True,
        saved_prediction_metrics_recomputed=True, same_spatial_rows_as_wave_arm=not smoke,
        same_inverted_parameters_as_wave_arm=True, protected_inputs_unchanged=True,
        model_has_no_waveform_weights=True, final_holdout_used=False,
        checkpoint_sha256=sha256_file(folder / "best.pt"))
    write_json(folder / "verification.json", verification)
    write_json(folder / "metrics.json", records)
    write_json(folder / "progress.json", {"state": "complete", "event": event, "pid": os.getpid(),
        "epochs_completed": protocol["epochs"], "best_epoch_one_based": best_epoch+1,
        "best_selection_loss": best_loss, "spatial_metrics": records[2],
        "elapsed_seconds": time.monotonic()-started})
    print(event, "COMPLETE", json.dumps(records[2], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--event", required=True, choices=["noto", "Kaikōura"])
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    try:
        run(args.event, args.smoke)
    except BaseException as exc:
        write_json(OUT / ("smoke" if args.smoke else "runs") / args.event / "failure.json",
                   {"error": repr(exc), "traceback": traceback.format_exc()})
        raise

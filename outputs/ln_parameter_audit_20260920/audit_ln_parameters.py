"""Read-only diagnosis of the saved LN inverter; no optimizer steps or exports.

Writes only audit.json beside this script. Uses CPU and source fit labels for
gradient probes; never reads waveform arrays or evaluates target holdout rows.
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

WORKSPACE = Path(__file__).resolve().parents[2]
ENGINE = WORKSPACE / "TransformerLandslide-main" / "TransformerLandslide-main"
RUN = ENGINE / "checkpoints" / "nepal_normalization_20260919"
sys.path.insert(0, str(WORKSPACE / "MLP-PINN"))
from mlp_pinn.data import align_table, read_table
from mlp_pinn.inversion import _calibration_logits, load_inverse
from mlp_pinn.model import ParameterInverter


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stats(values):
    x = np.asarray(values).astype(np.float64).reshape(-1)
    return dict(n=int(x.size), min=float(x.min()), max=float(x.max()),
                mean=float(x.mean()), std_ddof0=float(x.std()),
                quantiles=dict(zip(("p01", "p25", "p50", "p75", "p99"),
                                   map(float, np.quantile(x, [.01, .25, .5, .75, .99])))),
                unique=int(np.unique(x).size), finite=bool(np.isfinite(x).all()))


def hidden_and_raw(model, encoded):
    hidden = model.Sus_0(encoded)
    for index in range(1, model.depth + 1):
        hidden = model.hidden_layers[f"Sus_{index}"](hidden)
        hidden = F.relu(model.batch_normalizations[f"BatchNorm_{index}"](hidden))
    return hidden, model.geotechnical_param(hidden)


def physics_stages(parameters, slope, pga):
    radians = slope.reshape(-1, 1) * (math.pi / 180)
    fs_raw = (parameters[:, 1:2] * 1000 * (1 / (2300 * 9.81 * torch.sin(radians)))
              + torch.tan(parameters[:, :1]) / torch.tan(radians))
    fs = fs_raw.clamp(1.2, 15)
    ratio_raw = (fs - 1) * 9.81 * torch.sin(radians) / (pga.reshape(-1, 1) * 10)
    logits = _calibration_logits(parameters, slope, pga)
    probability = logits.sigmoid()
    return dict(
        fs_raw=stats(fs_raw.detach().numpy()),
        fs_clamped_low_fraction=float((fs_raw < 1.2).float().mean()),
        fs_clamped_high_fraction=float((fs_raw > 15).float().mean()),
        ratio_clamped_low_fraction=float((ratio_raw < .001).float().mean()),
        ratio_clamped_high_fraction=float((ratio_raw > .999).float().mean()),
        probability_at_or_beyond_clamp_fraction=float(
            ((probability <= 1e-7) | (probability >= 1 - 1e-7)).float().mean()),
        logits=stats(logits.detach().numpy()),
    )


def loss_values(logits, labels, stable):
    if stable:
        return F.binary_cross_entropy_with_logits(
            logits, labels, pos_weight=torch.tensor(5.), reduction="none")
    probability = torch.sigmoid(logits).clamp(1e-7, 1 - 1e-7)
    losses = -(labels * torch.log(probability) + (1 - labels) * torch.log1p(-probability))
    return losses * torch.where(labels > 0, 5., 1.)


def gradient_probe(model, values, labels, mode, stable):
    """One full-source-fit backward pass, no optimization or state mutation."""
    model.zero_grad(set_to_none=True)
    _, raw = hidden_and_raw(model, values["encoded_features"])
    raw.retain_grad()
    if mode == "legacy":
        phi, q = torch.sigmoid(F.relu(raw[:, 1])), F.relu(raw[:, 0])
    elif mode == "smooth_unscaled":
        # Minimal smooth replacement, retaining a one-radian phi span.
        phi, q = torch.sigmoid(raw[:, 1]), F.softplus(raw[:, 0])
    elif mode == "smooth_physical_init_example":
        # Illustrative prior, not an approved physical bound or trained model.
        # Nonzero original weights retain sample variation; no target data used.
        phi_max, phi0, q0, qscale = math.pi / 3, math.radians(35), 10., 10.
        phi_bias = math.log((phi0 / phi_max) / (1 - phi0 / phi_max))
        q_bias = math.log(math.expm1(q0 / qscale))
        phi = phi_max * torch.sigmoid(raw[:, 1] + phi_bias)
        q = qscale * F.softplus(raw[:, 0] + q_bias)
    else:
        raise ValueError(mode)
    parameters = torch.stack((phi, q), 1)
    parameters.retain_grad()
    logits = _calibration_logits(parameters, values["slope"], values["pga"])
    losses = loss_values(logits, labels, stable)
    loss = losses.mean()
    loss.backward()
    total_norm = math.sqrt(sum(float(p.grad.double().square().sum())
                               for p in model.parameters() if p.grad is not None))
    result = dict(mode=mode, stable_bce=stable, rows=len(labels),
                  weighted_loss=float(loss.detach()),
                  phi_rad=stats(phi.detach().numpy()), q_kpa_per_m=stats(q.detach().numpy()),
                  raw_head_nonzero_gradient_fraction=[float((raw.grad[:, j] != 0).float().mean()) for j in (0, 1)],
                  parameter_nonzero_gradient_fraction=[float((parameters.grad[:, j] != 0).float().mean()) for j in (0, 1)],
                  network_gradient_l2=total_norm,
                  network_nonzero_gradient_tensors=sum(bool(torch.count_nonzero(p.grad))
                                                       for p in model.parameters() if p.grad is not None),
                  physics=physics_stages(parameters.detach(), values["slope"], values["pga"]))
    model.zero_grad(set_to_none=True)
    return result


def main():
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    ln_folder = RUN / "robust_ln"
    paths = [WORKSPACE / "MLP-PINN/mlp_pinn" / name for name in ("model.py", "inversion.py", "data.py")]
    paths += [WORKSPACE / "Dataset/metadata.json", WORKSPACE / "Dataset/README.md",
              ENGINE / "src/parameter_features.py", ln_folder / "assisted/best.pt"]
    for variant in ("robust_ln", "robust_bn"):
        paths += [RUN / variant / "inverse_parameters.pt", RUN / variant / "physical_parameters.npz"]
    for event in ("Nepal", "noto", "Kaikōura"):
        paths += [ENGINE / "data_interfaces" / event / "pinn_features.csv"]
    for event in ("noto", "Kaikōura"):
        paths += [ln_folder / "cross_event" / f"{event}_parameters.npz",
                  ln_folder / "cross_event" / f"{event}_development.npz"]
    before = {str(p): sha256(p) for p in paths}
    report = dict(created_utc=datetime.now(timezone.utc).isoformat(),
                  scope="saved robust_ln checkpoint plus saved robust_bn source inverter reference",
                  device="cpu", torch_version=torch.__version__,
                  no_optimizer_steps=True, no_checkpoint_writes=True,
                  no_waveform_arrays_read=True, target_final_holdout_used=False)
    model, prep, provenance = load_inverse(ln_folder / "inverse_parameters.pt", "cpu")
    payload = torch.load(ln_folder / "inverse_parameters.pt", map_location="cpu", weights_only=True)
    torch.manual_seed(int(provenance["training"]["seed"]))
    initial = ParameterInverter(**payload["model_config"])
    delta = {k: float((v - initial.state_dict()[k]).abs().max())
             for k, v in payload["model_state_dict"].items()}
    history = provenance["history"]
    report["checkpoint"] = dict(path=str(ln_folder / "inverse_parameters.pt"),
        model_config=payload["model_config"], seed=provenance["training"]["seed"],
        tensors=len(delta), identical_initial_tensors=sum(v == 0 for v in delta.values()),
        max_initial_weight_delta=max(delta.values()), total_parameters=sum(p.numel() for p in model.parameters()),
        epochs=len(history), best_epoch_zero_based=provenance["best_epoch"],
        val_loss=stats([r["val_loss"] for r in history]),
        fit_loss=stats([r["loss"] for r in history]), history=history,
        fit_rows=len(provenance["fit_sample_ids"]), selection_rows=len(provenance["selection_sample_ids"]))
    report["events"] = {}
    source_table = None
    for event in ("Nepal", "noto", "Kaikōura"):
        export_path = (ln_folder / "physical_parameters.npz" if event == "Nepal"
                       else ln_folder / "cross_event" / f"{event}_parameters.npz")
        with np.load(export_path, allow_pickle=False) as a:
            ids, exported = a["sample_ids"].copy(), a["parameters"].copy()
            metadata = json.loads(a["metadata_json"].item())
            feature_names, feature_units = a["feature_names"].tolist(), a["feature_units"].tolist()
        table = align_table(read_table(ENGINE / "data_interfaces" / event / "pinn_features.csv"), ids)
        values = prep.transform(table)
        encoded = values["encoded_features"]
        params, heads, hidden_values = [], [], []
        with torch.no_grad():
            for start in range(0, len(table), 1024):
                batch = encoded[start:start + 1024]
                hidden, raw = hidden_and_raw(model, batch)
                params.append(model(batch).numpy())
                heads.append(raw.numpy())
                hidden_values.append(hidden.numpy())
        params, heads, hidden_values = map(np.concatenate, (params, heads, hidden_values))
        np.testing.assert_array_equal(params, exported)
        np.testing.assert_array_equal(table["sample_id"].to_numpy(), ids)
        assert metadata["checkpoint_sha256"] == before[str(ln_folder / "inverse_parameters.pt")]
        prediction_matches = None
        if event != "Nepal":
            with np.load(ln_folder / "cross_event" / f"{event}_development.npz", allow_pickle=False) as a:
                np.testing.assert_array_equal(a["sample_ids"], ids)
                np.testing.assert_array_equal(a["phi_rad"], params[:, 0])
                np.testing.assert_array_equal(a["cohesion_per_thickness_kpa_per_m"], params[:, 1])
                covars = np.load(WORKSPACE / "Dataset" / event / "covars_extended.npy", mmap_mode="r")
                np.testing.assert_array_equal(covars[a["row_indices"]], table[list(prep.numerical_columns)].to_numpy(dtype=np.float32))
            prediction_matches = True
        report["events"][event] = dict(rows=len(ids), phi_rad=stats(exported[:, 0]),
            q_kpa_per_m=stats(exported[:, 1]), raw_q_head=stats(heads[:, 0]), raw_phi_head=stats(heads[:, 1]),
            raw_q_nonpositive_fraction=float(np.mean(heads[:, 0] <= 0)),
            raw_phi_nonpositive_fraction=float(np.mean(heads[:, 1] <= 0)),
            phi_floor_fraction=float(np.mean(params[:, 0] == .5)),
            q_zero_fraction=float(np.mean(params[:, 1] == 0)),
            phi_degrees=float(np.degrees(params[0, 0])),
            nonconstant_encoded_columns=int(np.count_nonzero(encoded.numpy().std(0) > 0)),
            hidden_feature_std=stats(hidden_values.std(0)),
            original_slope_deg=stats(values["slope"].numpy()), original_pga=stats(values["pga"].numpy()),
            slope_physics_path_exact=bool(np.array_equal(values["slope"].numpy().ravel(), table.Slp_m.to_numpy(dtype=np.float32))),
            pga_physics_path_exact=bool(np.array_equal(values["pga"].numpy().ravel(), table.PGA_Usgs.to_numpy(dtype=np.float32))),
            replay_equals_export=True, target_prediction_parameters_equal=prediction_matches,
            feature_names=feature_names, feature_units=feature_units,
            generator_sha256=metadata["generator_sha256"], export_checkpoint_hash_verified=True)
        if event == "Nepal":
            source_table = table
        print(event, "rows", len(ids), "raw q range", heads[:, 0].min(), heads[:, 0].max(),
              "raw phi range", heads[:, 1].min(), heads[:, 1].max(), flush=True)

    fit = align_table(source_table, provenance["fit_sample_ids"])
    values = prep.transform(fit)
    labels = torch.from_numpy(fit["Landslide"].to_numpy(dtype=np.float32)).reshape(-1, 1)
    model.train().requires_grad_(True)
    report["gradient_probes"] = []
    for mode, stable in (("legacy", False), ("legacy", True), ("smooth_unscaled", False),
                         ("smooth_unscaled", True), ("smooth_physical_init_example", True)):
        probe = gradient_probe(model, values, labels, mode, stable)
        report["gradient_probes"].append(probe)
        print("gradient", mode, stable, "L2", probe["network_gradient_l2"],
              "active head fractions", probe["raw_head_nonzero_gradient_fraction"], flush=True)
    # Derivative computations may allocate grads but must not change any weights.
    assert all(torch.equal(v, payload["model_state_dict"][k]) for k, v in model.state_dict().items())
    report["gradient_probes_changed_weights"] = False

    bn = torch.load(RUN / "robust_bn/inverse_parameters.pt", map_location="cpu", weights_only=True)
    torch.manual_seed(bn["provenance"]["training"]["seed"])
    bn_initial = ParameterInverter(**bn["model_config"])
    with np.load(RUN / "robust_bn/physical_parameters.npz", allow_pickle=False) as a:
        bp = a["parameters"]
    report["bn_source_reference"] = dict(
        same_source_preprocessor=bn["preprocessor_state"] == payload["preprocessor_state"],
        same_fit_ids=bn["provenance"]["fit_sample_ids"] == provenance["fit_sample_ids"],
        same_training_settings=bn["provenance"]["training"] == provenance["training"],
        phi_rad=stats(bp[:, 0]), q_kpa_per_m=stats(bp[:, 1]),
        phi_floor_fraction=float(np.mean(bp[:, 0] == .5)), q_zero_fraction=float(np.mean(bp[:, 1] == 0)),
        best_epoch_zero_based=bn["provenance"]["best_epoch"],
        best_val_loss=min(r["val_loss"] for r in bn["provenance"]["history"]),
        max_initial_weight_delta=max(float((v - bn_initial.state_dict()[k]).abs().max())
                                     for k, v in bn["model_state_dict"].items()),
        note="Existing source inverter only; BN downstream suite was stopped, not compared here.")
    assisted = torch.load(ln_folder / "assisted/best.pt", map_location="cpu", weights_only=True)
    mean = np.array(assisted["modelparam"]["geotechnical_mean"])
    scale = np.array(assisted["modelparam"]["geotechnical_scale"])
    report["assisted_scaler"] = dict(mean=mean.tolist(), scale=scale.tolist(),
        transformed_constant=((np.array([.5, 0]) - mean) / scale).tolist(),
        sample_varying_information_in_two_parameters=False)
    report["unit_checks"] = dict(phi_export="rad, consumed directly by tan; .5 rad = 28.6478898 degrees",
        slope="original degrees converted to radians exactly once",
        q="kPa/m, multiplied by 1000 before SI density and g; dimensionally consistent",
        target_pga="g, according to current Dataset metadata; XML %g divided by 100 upstream",
        pga_conversion_legacy=10., pga_conversion_consistent_with_gravity=9.81,
        pga_relative_factor_error=float(10 / 9.81 - 1),
        nepal_original_pga_unit_independently_verified=False,
        note="The roughly 1.94 percent PGA conversion discrepancy cannot remove a dead output ReLU.")
    after = {str(p): sha256(p) for p in paths}
    assert before == after
    report["input_sha256"] = before
    report["audited_files_unchanged"] = True
    destination = Path(__file__).with_name("audit.json")
    destination.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    print("Saved", destination, flush=True)


if __name__ == "__main__":
    main()

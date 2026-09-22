"""Calibrate a frozen MLP inverter, then train paired baseline/assisted Transformers."""
import argparse
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

from .experiments import load_config, train_experiment
from .parameter_features import validated_ids
from .preparedata import binary_labels


def _path(root, value):
    path = Path(value)
    return path if path.is_absolute() else Path(root) / path


def comparison_split(base, ids, root):
    """Reproduce the original split without loading large waveform arrays."""
    data = base["dataprepinargs"]
    response = np.load(_path(root, data["response"]), allow_pickle=False)
    if response.ndim == 2:
        response = response[:, 0]
    labels = binary_labels(response)
    if len(labels) != len(ids):
        raise ValueError("Sample IDs and Transformer labels have different row counts.")
    rows = np.flatnonzero(labels > 0) if data.get("removezeros", False) else np.arange(len(labels))
    if data.get("sample_rows") is not None:
        rows = np.asarray(data["sample_rows"], dtype=np.int64)
        if not data.get("bundle_region") or rows.ndim != 1 or len(np.unique(rows)) != len(rows) or (rows < 0).any() or (rows >= len(labels)).any():
            raise ValueError("Explicit sample_rows require the bundle interface and unique valid row indices.")
    if not len(rows):
        raise ValueError("No samples remain for comparison.")
    train, test = train_test_split(
        rows, test_size=data.get("testsize", 0.1), random_state=int(data.get("random_state", 420)),
        stratify=labels[rows] if data.get("stratify", False) else None,
    )
    fraction = float(base["trainparam"].get("valsplit", 0.3))
    if not 0 < fraction < 1:
        raise ValueError("The paired system requires a nonempty Transformer validation partition.")
    split_at = int(len(train) * (1 - fraction))
    if split_at < 3 or split_at >= len(train):
        raise ValueError("Insufficient rows for inversion, Transformer validation, and test partitions.")
    return labels, rows, train, test, train[:split_at], train[split_at:]


def run_comparison(config, root=".", device="auto", prepare_only=False):
    try:
        from mlp_pinn import align_table, read_table, fit_inverse, export_parameters
        from mlp_pinn.inversion import file_sha256
    except ImportError as exc:
        raise ImportError("Install the minimal helper first: python -m pip install -e ../../MLP-PINN") from exc
    root = Path(root).resolve()
    base = load_config(_path(root, config["baseline_params"]))
    if base.get("model_type") != "transformer" or not base["modelparam"].get("includeconst", False):
        raise ValueError("Use the unchanged waveform+terrain baseline, e.g. paramsCombined.json.")
    if "transformer_epochs" in config:
        base["trainparam"]["nepoch"] = int(config["transformer_epochs"])
    ids = validated_ids(np.load(_path(root, config["sample_ids"]), allow_pickle=False))
    labels, rows, train_rows, test_rows, optimization_rows, validation_rows = comparison_split(base, ids, root)
    id_column = config.get("id_column", "sample_id")
    table = read_table(_path(root, config["pinn_features"]), id_column)
    aligned = align_table(table, ids[rows], id_column)
    if "Landslide" not in aligned:
        raise ValueError("Training the inverse module requires Landslide labels in the PINN feature table.")
    if not np.array_equal(aligned["Landslide"].to_numpy(dtype=np.float32), labels[rows]):
        raise ValueError("PINN and Transformer labels differ after ID alignment.")
    inverse = config.get("inverse", {})
    fraction = float(inverse.get("selection_fraction", 0.2))
    if not 0 < fraction < 1:
        raise ValueError("inverse.selection_fraction must be in (0,1).")
    inverse_fit, inverse_selection = train_test_split(
        ids[optimization_rows], test_size=fraction,
        random_state=int(inverse.get("training", {}).get("seed", base["trainparam"].get("seed", 420))),
    )
    output = _path(root, config.get("output_dir", "checkpoints/parameter_system")).resolve()
    output.mkdir(parents=True, exist_ok=True)
    inverse_path = output / "inverse_parameters.pt"
    parameter_path = output / "physical_parameters.npz"
    inverter, preprocessor, provenance = fit_inverse(
        aligned, inverse_fit, inverse_selection, id_column=id_column,
        model_config=inverse.get("model", {}), training=inverse.get("training", {}),
        checkpoint_path=inverse_path, device=device, preprocessing=inverse.get("preprocessing", {}),
    )
    export_table = align_table(table, ids, id_column) if base["dataprepinargs"].get("bundle_region") else aligned
    export_parameters(inverter, preprocessor, provenance, export_table, parameter_path,
                      id_column=id_column, checkpoint_sha256=file_sha256(inverse_path))
    frozen_state = {key: value.detach().cpu().clone() for key, value in inverter.state_dict().items()}
    # The frozen helper has finished its work; release its small CUDA allocation.
    inverter.to("cpu")
    baseline = deepcopy(base)
    baseline["trainparam"]["ckpt"] = str(output / "baseline/best.pt")
    assisted = deepcopy(base)
    assisted["model_type"] = "parameter_transformer"
    assisted["modelparam"]["infeatures"] = int(base["modelparam"]["infeatures"]) + 2
    assisted["dataprepinargs"].update(geotechnical=str(parameter_path),
                                    sample_ids=str(_path(root, config["sample_ids"]).resolve()))
    assisted["trainparam"]["ckpt"] = str(output / "assisted/best.pt")
    for name, settings in (("baseline_config.json", baseline), ("assisted_config.json", assisted)):
        (output / name).write_text(json.dumps(settings, indent=2), encoding="utf-8")
    partitions = {"transformer_optimization_ids": ids[optimization_rows].tolist(),
                  "transformer_validation_ids": ids[validation_rows].tolist(),
                  "test_ids": ids[test_rows].tolist(), "inverse_fit_ids": inverse_fit.tolist(),
                  "inverse_selection_ids": inverse_selection.tolist()}
    (output / "split_ids.json").write_text(json.dumps(partitions, indent=2), encoding="utf-8")
    summary = {"probability_predictor": "Final fusion MLP + sigmoid; waveform-only Transformer and static MLP supply features",
               "inverse_outputs": ["phi_rad", "c/t_kPa_per_m"],
               "parameter_file": str(parameter_path), "inverse_checkpoint": str(inverse_path),
               "same_transformer_training_settings": True, "same_test_rows": True,
               "baseline_source_params": str(_path(root, config["baseline_params"])),
               "baseline_source_unchanged": True, "prepared_only": bool(prepare_only)}
    if not prepare_only:
        results = {}
        for name, settings in (("baseline", baseline), ("assisted", assisted)):
            print(f"Training {name} Transformer", flush=True)
            model, history, scores = train_experiment(settings, root, device)
            results[name] = {"checkpoint": history.best_checkpoint, "best_epoch": history.best_epoch,
                             "trainable_parameters": sum(p.numel() for p in model.parameters()), **scores}
            del model
        with np.load(output / "baseline/test_predictions.npz") as left, np.load(output / "assisted/test_predictions.npz") as right:
            if not np.array_equal(left["row_indices"], right["row_indices"]) or not np.array_equal(left["labels"], right["labels"]):
                raise AssertionError("Paired comparison did not use identical held-out rows.")
            np.savez(output / "paired_test_predictions.npz",
                     sample_ids=ids[left["row_indices"]], row_indices=left["row_indices"],
                     labels=left["labels"], baseline_probabilities=left["probabilities"],
                     assisted_probabilities=right["probabilities"])
        summary["results"] = results
    import torch
    assert not any(parameter.requires_grad for parameter in inverter.parameters())
    assert all(torch.equal(value.detach().cpu(), frozen_state[key]) for key, value in inverter.state_dict().items())
    summary["inverse_frozen_and_unchanged"] = True
    (output / "comparison.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("params/paramsParameterSystem.json"))
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--device", default="auto")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--transformer-epochs", type=int)
    parser.add_argument("--inverse-epochs", type=int)
    args = parser.parse_args(argv)
    config = json.loads(args.config.read_text(encoding="utf-8"))
    if args.transformer_epochs is not None:
        config["transformer_epochs"] = args.transformer_epochs
    if args.inverse_epochs is not None:
        config.setdefault("inverse", {}).setdefault("training", {})["epochs"] = args.inverse_epochs
    run_comparison(config, args.root, args.device, args.prepare_only)


if __name__ == "__main__":
    main()

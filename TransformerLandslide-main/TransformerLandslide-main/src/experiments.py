"""Shared experiment configuration for CLI and notebooks."""
from copy import deepcopy
import json
from pathlib import Path

import numpy as np

from .annmodel import StaticLandslide
from .checkpoint import checkpoint_path, load_checkpoint
from .common import seed_everything
from .evaluation import binary_metrics
from .preparedata import readTransformerData
from .traintransformer import trainmodel
from .transformermodel import TransformerLandslide
from .parameter_features import (
    ParameterAugmentedData, ParameterAugmentedTransformer,
    validate_inverse_training_scope, validate_parameter_source,
)

EXPERIMENTS = {
    "onlypgv": ("paramsPGV.json", "ann", "Only PGV"),
    "onlyTerrain": ("paramsTerrain.json", "ann", "Only terrain"),
    "terrianandpgv": ("paramsANN.json", "ann", "Terrain and PGV"),
    "onlytimeseries": ("params.json", "transformer", "Only timeseries"),
    "timeseriesandconstant": ("paramsCombined.json", "transformer", "Timeseries and terrain"),
    "USGSPGV2020": ("paramsUSGS.json", "ann", "USGS PGV 2020"),
    "USGSPGA2020": ("paramsUSGS.json", "ann", "USGS PGA 2020"),
    "USGSPGV2015": ("paramsUSGS.json", "ann", "USGS PGV 2015"),
    "USGSPGA2015": ("paramsUSGS.json", "ann", "USGS PGA 2015"),
    "AriasIntensity": ("paramsArias.json", "ann", "Arias intensity"),
    "FilteredSignal": ("paramsFilter.json", "transformer", "Filtered signal and terrain"),
}
PRIMARY_EXPERIMENTS = ["timeseriesandconstant", "onlytimeseries", "terrianandpgv",
                       "onlyTerrain", "onlypgv"]


def load_config(path):
    with Path(path).open(encoding="utf-8") as stream:
        config = json.load(stream)
    for section in ("dataprepinargs", "modelparam", "trainparam"):
        if section not in config:
            raise ValueError(f"Configuration is missing {section}.")
    return config


def experiment_config(name, root="."):
    if name not in EXPERIMENTS:
        raise ValueError(f"Unknown experiment {name}; choose from {list(EXPERIMENTS)}.")
    filename, model_type, _ = EXPERIMENTS[name]
    config = load_config(Path(root) / "params" / filename)
    config["model_type"] = model_type
    config["trainparam"]["ckpt"] = f"checkpoints/{name}/best.pt"
    if name.startswith("USGS"):
        config["dataprepinargs"]["usgsmetric"] = f"Data/{name[4:]}.npy"
    return config


def dataset_inputs(dataset, model_type, split="all"):
    suffix = "" if split == "all" else "_" + split
    xc = getattr(dataset, "Xc" + suffix)
    if model_type == "ann":
        return xc
    if model_type == "parameter_transformer":
        return (getattr(dataset, "Xt" + suffix), xc, getattr(dataset, "Xg" + suffix))
    if model_type != "transformer":
        raise ValueError("model_type must be ann or transformer.")
    return (getattr(dataset, "Xt" + suffix), xc)


def prepare_dataset(config, root=".", inference=False):
    if config["dataprepinargs"].get("bundle_region"):
        raise ValueError("Dataset bundles require streaming: use open_config_bundle or train/predict_experiment.")
    settings = deepcopy(config["dataprepinargs"])
    settings["inference"] = inference
    reader = ParameterAugmentedData if config.get("model_type") == "parameter_transformer" else readTransformerData
    return reader(settings, base_dir=root).preparedata()


def resolve_checkpoint(config, root):
    path = checkpoint_path(config["trainparam"]["ckpt"])
    return path if path.is_absolute() else Path(root) / path


def validate_preprocessing(config, payload):
    """Allow relocated/external files, but reject a different feature transform."""
    saved = payload.get("metadata", {}).get("config")
    if saved is None:
        return
    if config.get("model_type", payload["model_type"]) != payload["model_type"]:
        raise ValueError("Configuration model_type differs from the trained checkpoint.")
    defaults = {
        "USGS": False, "Arias": False, "Filter": False, "terrain": False,
        "addPGV": False, "onlyPGV": False, "time_layout": "NCT",
        "pgv_mode": "legacy", "filter_mode": "legacy", "removezeros": False,
        "covariate_nonfinite": "zero",
    }
    before, after = saved["dataprepinargs"], config["dataprepinargs"]
    if before.get("Filter", False):
        defaults.update(fltfreq=None, dt=None)
    for key, default in defaults.items():
        if before.get(key, default) != after.get(key, default):
            raise ValueError(
                f"dataprepinargs.{key} differs from training. Keep the checkpoint's "
                "preprocessing; change data file paths for external inference."
            )
    old_model = payload.get("modelparam", saved.get("modelparam", {}))
    new_model = config.get("modelparam", {})
    for key, default in (("static_normalization", "legacy"), ("static_normalization_eps", 1e-3)):
        if old_model.get(key, default) != new_model.get(key, default):
            raise ValueError(f"modelparam.{key} differs from the trained checkpoint.")
    old_scale, new_scale = old_model.get("static_preprocessing", {}), new_model.get("static_preprocessing", {})
    if old_scale.get("mode", "none") != new_scale.get("mode", "none"):
        raise ValueError("Static preprocessing mode differs from the trained checkpoint.")
    for key in ("feature_names", "center", "scale"):
        if key in new_scale and old_scale.get(key) != new_scale[key]:
            raise ValueError(f"Static preprocessing {key} differs from the source-fitted checkpoint.")


def train_experiment(config, root=".", device="auto"):
    if config["dataprepinargs"].get("bundle_region"):
        from .bundle_experiments import train_bundle_experiment
        return train_bundle_experiment(config, root, device)
    config = deepcopy(config)
    kind = config.get("model_type")
    if kind not in {"ann", "transformer", "parameter_transformer"}:
        raise ValueError("Set model_type to ann, transformer, or parameter_transformer.")
    args = config["trainparam"]
    args["device"] = device
    seed_everything(int(args.get("seed", 420)))
    dataset = prepare_dataset(config, root)
    constructor = {"ann": StaticLandslide, "transformer": TransformerLandslide,
                   "parameter_transformer": ParameterAugmentedTransformer}[kind]
    model = constructor(config["modelparam"])
    if config["modelparam"].get("static_preprocessing", {}).get("mode", "none") != "none":
        # This opt-in preprocessing is fitted before trainmodel takes its tail validation split.
        if kind == "ann":
            raise ValueError("The new 12-field source scaler is supported by the Transformer bundle interface.")
        count = int(len(dataset.Y_train) * (1 - float(args.get("valsplit", .3))))
        model.fit_static_scaler(dataset.Xc_train[:count])
    if kind == "parameter_transformer":
        optimization_count = validate_inverse_training_scope(dataset, args)
        model.fit_parameter_scaler(dataset.Xg_train[:optimization_count])
    args["ckpt"] = str(resolve_checkpoint(config, root).resolve())
    args["metadata"] = {
        "config": deepcopy({key: value for key, value in config.items() if key != "trainparam"}),
        "train_indices": dataset.train_indices.tolist(),
        "test_indices": dataset.test_indices.tolist(),
        "data_row_count": len(dataset.indices),
    }
    if kind == "parameter_transformer":
        args["metadata"]["geotechnical"] = {
            "generator_sha256": dataset.geotechnical_metadata["generator_sha256"],
            "archive_sha256": dataset.geotechnical_archive_sha256,
            "sample_ids_sha256": dataset.sample_ids_sha256,
            "provenance": dataset.geotechnical_metadata["provenance"],
        }
    history = trainmodel(model, dataset_inputs(dataset, kind, "train"), dataset.Y_train, args)
    probabilities = model.predict(dataset_inputs(dataset, kind, "test"), batch_size=args["batchsize"])
    scores = binary_metrics(dataset.Y_test, probabilities)
    destination = Path(history.best_checkpoint).parent
    np.savez(destination / "test_predictions.npz", row_indices=dataset.test_indices,
             labels=dataset.Y_test, probabilities=probabilities)
    (destination / "test_metrics.json").write_text(
        json.dumps(scores, indent=2, allow_nan=False), encoding="utf-8")
    return model, history, scores


def predict_experiment(config, root=".", checkpoint=None, split="test", device="auto", batch_size=16):
    if config["dataprepinargs"].get("bundle_region"):
        from .bundle_experiments import predict_bundle_experiment
        return predict_bundle_experiment(config, root, checkpoint, split, device, batch_size)
    if split not in {"test", "all"}:
        raise ValueError("split must be test or all.")
    model, payload = load_checkpoint(checkpoint or resolve_checkpoint(config, root), device, True)
    validate_preprocessing(config, payload)
    dataset = prepare_dataset(config, root, inference=True)
    if model.model_type == "parameter_transformer":
        validate_parameter_source(dataset, payload.get("metadata", {}), split)
    inputs = dataset_inputs(dataset, model.model_type)
    labels, rows = dataset.Y, dataset.indices
    if split == "test":
        saved = payload.get("metadata", {}).get("test_indices")
        if saved is None:
            raise ValueError("This checkpoint has no held-out split. Use split='all' for external inference.")
        if payload["metadata"].get("data_row_count") != len(rows):
            raise ValueError("Dataset size changed; held-out evaluation requires the original row order.")
        positions = {int(row): position for position, row in enumerate(rows)}
        try:
            selection = np.array([positions[int(row)] for row in saved], dtype=np.int64)
        except KeyError as exc:
            raise ValueError("The checkpoint's test rows are absent from this dataset.") from exc
        inputs = tuple(value[selection] for value in inputs) if isinstance(inputs, tuple) else inputs[selection]
        rows = rows[selection]
        labels = None if labels is None else labels[selection]
    probabilities = model.predict(inputs, batch_size=batch_size)
    scores = None if labels is None else binary_metrics(labels, probabilities)
    return probabilities, labels, rows, scores

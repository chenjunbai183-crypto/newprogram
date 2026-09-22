"""Command-line training, inference, evaluation, and waveform explanation."""
import argparse
import json
from pathlib import Path

import numpy as np

from .checkpoint import load_checkpoint
from .experiments import (
    load_config, predict_experiment, prepare_dataset, train_experiment, validate_preprocessing,
)
from .explanations import explain_waveforms, save_explanations
from .parameter_features import validate_parameter_source


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("train", "predict", "evaluate", "explain"):
        command = commands.add_parser(name)
        command.add_argument("--params", required=True, type=Path)
        command.add_argument("--root", type=Path, default=Path.cwd(), help="Base for relative data/output paths")
        command.add_argument("--device", default="auto")
        if name == "train":
            command.add_argument("--epochs", type=int)
            command.add_argument("--checkpoint", type=Path)
        else:
            command.add_argument("--checkpoint", type=Path, required=True)
            command.add_argument("--batch-size", type=int, default=4)
            command.add_argument("--output", type=Path)
        if name in {"predict", "evaluate"}:
            command.add_argument("--split", choices=("test", "all"), default="test" if name == "evaluate" else "all")
        if name == "explain":
            command.add_argument("--method", choices=("gradient_ratio", "integrated_gradients"),
                                 default="gradient_ratio")
            command.add_argument("--steps", type=int, default=32)
    args = parser.parse_args(argv)
    args.root = args.root.resolve()
    for field in ("checkpoint", "output"):
        value = getattr(args, field, None)
        if value is not None and not value.is_absolute():
            setattr(args, field, args.root / value)
    config = load_config(args.params)
    if args.command == "train":
        if args.epochs is not None:
            config["trainparam"]["nepoch"] = args.epochs
        if args.checkpoint is not None:
            config["trainparam"]["ckpt"] = str(args.checkpoint)
        _, history, scores = train_experiment(config, args.root, args.device)
        print(json.dumps({"checkpoint": history.best_checkpoint, "test_metrics": scores}, indent=2))
    elif args.command in {"predict", "evaluate"}:
        p, labels, rows, scores = predict_experiment(
            config, args.root, args.checkpoint, args.split, args.device, args.batch_size)
        if args.command == "evaluate" and labels is None:
            parser.error("evaluate requires response labels; use predict for unlabeled data")
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            if args.command == "predict":
                if args.output.suffix.lower() != ".npz":
                    parser.error("Prediction --output must end in .npz")
                values = {"probabilities": p, "row_indices": rows}
                if labels is not None:
                    values["labels"] = labels
                np.savez(args.output, **values)
            else:
                args.output.write_text(json.dumps(scores, indent=2, allow_nan=False), encoding="utf-8")
        print(json.dumps({"split": args.split, "n_samples": len(rows), "metrics": scores}, indent=2))
    else:
        if config["dataprepinargs"].get("bundle_region"):
            from .bundle_experiments import explain_bundle_experiment
            output = args.output or args.root / "results/bundle_explanations"
            shape = explain_bundle_experiment(config, args.root, args.checkpoint, output,
                                               device=args.device, method=args.method,
                                               steps=args.steps, batch_size=args.batch_size)
            print(f"Saved {shape} waveform attributions to {output}")
            return
        model, payload = load_checkpoint(args.checkpoint, args.device, return_payload=True)
        validate_preprocessing(config, payload)
        dataset = prepare_dataset(config, args.root, inference=True)
        if model.model_type == "parameter_transformer":
            validate_parameter_source(dataset, payload.get("metadata", {}), "all")
        scores = explain_waveforms(model, dataset.Xt, dataset.Xc, method=args.method,
                                   batch_size=args.batch_size, steps=args.steps,
                                   parameters=getattr(dataset, "Xg", None))
        output = args.output or args.root / "Data" / "ExplainedGradients"
        save_explanations(output, dataset.Xt, scores, method=args.method, row_indices=dataset.indices)
        print(f"Saved {scores.shape} waveform attributions to {output}")


if __name__ == "__main__":
    main()

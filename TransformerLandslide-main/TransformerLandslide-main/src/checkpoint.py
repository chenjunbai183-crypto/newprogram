"""Portable tensor/state-dict checkpoints; no serialized model objects."""
from pathlib import Path

import torch

from .annmodel import StaticLandslide
from .common import resolve_device
from .transformermodel import TransformerLandslide
from .parameter_features import ParameterAugmentedTransformer

FORMAT_VERSION = 1


def checkpoint_path(path):
    path = Path(path)
    if path.suffix.lower() not in {".pt", ".pth"}:
        path = path / "best.pt"
    return path


def save_checkpoint(model, path, *, optimizer=None, scheduler=None, epoch=None,
                    best_loss=None, history=None, metadata=None):
    path = checkpoint_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format_version": FORMAT_VERSION,
        "model_type": model.model_type,
        "modelparam": model.modelparam,
        "model_state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()},
        "epoch": epoch, "best_loss": best_loss, "history": history or {},
        "metadata": metadata or {},
    }
    if optimizer is not None:
        payload["optimizer_state_dict"] = optimizer.state_dict()
    if scheduler is not None:
        payload["scheduler_state_dict"] = scheduler.state_dict()
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)
    return path


def read_checkpoint(path):
    path = checkpoint_path(path)
    if not path.is_file():
        raise FileNotFoundError(f"PyTorch checkpoint not found: {path}. Train the experiment first.")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or payload.get("format_version") != FORMAT_VERSION:
        raise ValueError("Unsupported checkpoint format; expected a Transformer Landslide .pt checkpoint.")
    return payload


def load_checkpoint(path, device="auto", return_payload=False):
    payload = read_checkpoint(path)
    constructors = {"transformer": TransformerLandslide, "ann": StaticLandslide,
                    "parameter_transformer": ParameterAugmentedTransformer}
    if payload.get("model_type") not in constructors:
        raise ValueError("Unknown checkpoint model_type.")
    model = constructors[payload["model_type"]](payload["modelparam"])
    model.load_state_dict(payload["model_state_dict"], strict=True)
    model.to(resolve_device(device)).eval()
    return (model, payload) if return_payload else model

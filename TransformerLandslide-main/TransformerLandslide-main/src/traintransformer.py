"""Native PyTorch training, staircase Adam schedule, best-checkpoint selection."""
from dataclasses import dataclass, field
import json

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset

from .checkpoint import checkpoint_path, read_checkpoint, save_checkpoint
from .common import resolve_device, seed_everything
from .evaluation import binary_metrics
from .preparedata import LandslideDataset


def make_optimizer(model):
    p = model.modelparam
    decay_steps, decay_rate = int(p.get("decay_steps", 50000)), float(p.get("decay_rate", 0.95))
    lr = float(p.get("lr", 1e-4))
    if decay_steps < 1 or not 0 < decay_rate <= 1 or lr <= 0:
        raise ValueError("Require lr>0, decay_steps>=1, and 0<decay_rate<=1.")
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, eps=1e-7)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda=lambda step: decay_rate ** (step // decay_steps)
    )
    return optimizer, scheduler


def binary_loss(logits, targets, modelparam, apply_class_weights=False):
    losses = nn.functional.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    if apply_class_weights:
        positive = float(modelparam.get("weight_landslide", 1))
        negative = float(modelparam.get("weight_nolandslide", 1))
        if min(positive, negative) <= 0 or not np.isfinite([positive, negative]).all():
            raise ValueError("Class weights must be finite and positive.")
        losses = losses * torch.where(targets > 0.5, positive, negative)
    return losses.mean()


@dataclass
class History:
    history: dict = field(default_factory=dict)
    epoch: list = field(default_factory=list)
    best_epoch: int = -1
    best_checkpoint: str = ""

    def add(self, epoch, logs):
        self.epoch.append(epoch)
        for key, value in logs.items():
            self.history.setdefault(key, []).append(value)


def _run_epoch(model, loader, device, weighted, optimizer=None, scheduler=None, grad_clip=None):
    training = optimizer is not None
    model.train(training)
    total_loss, labels, predictions = 0.0, [], []
    with torch.set_grad_enabled(training):
        for batch in loader:
            *inputs, targets = [item.to(device) for item in batch]
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(*inputs)
            loss = binary_loss(logits, targets, model.modelparam, weighted)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite loss; inspect inputs and learning rate.")
            if training:
                loss.backward()
                if grad_clip is not None:
                    nn.utils.clip_grad_norm_(model.parameters(), float(grad_clip), error_if_nonfinite=True)
                optimizer.step()
                scheduler.step()
            total_loss += float(loss.detach()) * len(targets)
            labels.append(targets.detach().cpu().numpy())
            predictions.append(torch.sigmoid(logits.detach()).cpu().numpy())
    y, p = np.concatenate(labels), np.concatenate(predictions)
    scores = binary_metrics(y, p)
    scores.pop("n_samples")
    return {"loss": total_loss / len(y), **scores}


def trainmodel(model, xdata, ydata, args, validation_data=None):
    """Fit arrays; validation is the last fraction BEFORE training shuffling.

    The default loss is unweighted, matching the source. Class weights are
    activated only by apply_class_weights=true. Returns History.history.
    """
    epochs, batch_size = int(args.get("nepoch", 20)), int(args.get("batchsize", 16))
    if epochs < 1 or batch_size < 1:
        raise ValueError("nepoch and batchsize must be positive.")
    seed = int(args.get("seed", 420))
    seed_everything(seed)
    device = resolve_device(args.get("device", "auto"))
    model.to(device)
    dataset = LandslideDataset(xdata, ydata)
    if not len(dataset):
        raise ValueError("Cannot train on an empty dataset.")
    fraction = float(args.get("valsplit", 0.3))
    if not 0 <= fraction < 1:
        raise ValueError("valsplit must be in [0,1).")
    if validation_data is not None:
        training_data = dataset
        validation = LandslideDataset(*validation_data)
        if not len(validation):
            raise ValueError("Explicit validation data is empty.")
    else:
        split_at = int(len(dataset) * (1 - fraction))
        if split_at < 1:
            raise ValueError("Validation split leaves no training samples.")
        training_data = Subset(dataset, range(split_at))
        validation = Subset(dataset, range(split_at, len(dataset))) if fraction else None
    workers = int(args.get("num_workers", 0))
    if workers < 0:
        raise ValueError("num_workers must be nonnegative.")
    loader = DataLoader(training_data, batch_size=batch_size, shuffle=True,
                        generator=torch.Generator().manual_seed(seed), num_workers=workers)
    val_loader = None if validation is None else DataLoader(
        validation, batch_size=batch_size, shuffle=False, num_workers=workers)
    # New optimizer state for each fit, after the device transfer.
    optimizer, scheduler = make_optimizer(model)
    model.optimizer, model.scheduler = optimizer, scheduler
    hist = History()
    best_loss = float("inf")
    destination = checkpoint_path(args.get("ckpt", "checkpoints/model/best.pt"))
    weighted = bool(args.get("apply_class_weights", False))
    verbose = bool(args.get("verbose", True))
    for epoch in range(epochs):
        logs = _run_epoch(model, loader, device, weighted, optimizer, scheduler, args.get("grad_clip"))
        if val_loader is not None:
            logs.update({"val_" + key: value for key, value in
                         _run_epoch(model, val_loader, device, weighted).items()})
        logs["lr"] = float(optimizer.param_groups[0]["lr"])
        hist.add(epoch, logs)
        monitored = logs["val_loss"] if val_loader is not None else logs["loss"]
        if monitored < best_loss:
            best_loss, hist.best_epoch = monitored, epoch
            hist.best_checkpoint = str(save_checkpoint(
                model, destination, optimizer=optimizer, scheduler=scheduler, epoch=epoch,
                best_loss=best_loss, history=hist.history,
                metadata={"trainparam": dict(args), **args.get("metadata", {})},
            ))
        if verbose:
            suffix = f" val_loss={logs['val_loss']:.6f}" if val_loader is not None else ""
            print(f"Epoch {epoch + 1}/{epochs} loss={logs['loss']:.6f}{suffix} lr={logs['lr']:.3g}")
    if args.get("restore_best", True):
        model.load_state_dict(read_checkpoint(destination)["model_state_dict"])
    model.eval()
    report = {"history": hist.history, "best_epoch": hist.best_epoch,
              "best_checkpoint": hist.best_checkpoint, "epoch_indexing": "zero-based"}
    destination.with_name(destination.stem + ".history.json").write_text(
        json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    return hist

"""Batched probability inference without dropping the final partial batch."""
import numpy as np
import torch
from torch.utils.data import DataLoader

from .common import resolve_device
from .preparedata import LandslideDataset


def predict(model, xdata, batch_size=16, device=None):
    if batch_size < 1:
        raise ValueError("batch_size must be positive.")
    original_device = next(model.parameters()).device
    target_device = original_device if device is None else resolve_device(device)
    dataset = LandslideDataset(xdata)
    if not len(dataset):
        return np.empty((0, 1), dtype=np.float32)
    was_training = model.training
    model.to(target_device).eval()
    try:
        outputs = []
        with torch.inference_mode():
            for batch in DataLoader(dataset, batch_size=batch_size, shuffle=False):
                inputs = [value.to(target_device) for value in batch]
                probabilities = torch.sigmoid(model(*inputs))
                if not torch.isfinite(probabilities).all():
                    raise FloatingPointError("The model produced nonfinite probabilities.")
                outputs.append(probabilities.cpu().numpy())
        return np.concatenate(outputs, axis=0)
    finally:
        model.to(original_device).train(was_training)

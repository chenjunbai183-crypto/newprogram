"""Waveform attributions using native torch.autograd.

gradient_ratio reproduces the paper repository's custom formula, not SHAP.
integrated_gradients implements trapezoidal integration from a zero baseline.
Static covariates are held fixed for both methods.
"""
from pathlib import Path
import json

import numpy as np
import torch

from .preparedata import input_tensors


def explain_waveforms(model, waveforms, covariates=None, *, method="gradient_ratio",
                      batch_size=4, steps=32, epsilon=1e-10, parameters=None):
    if model.model_type not in {"transformer", "parameter_transformer"}:
        raise ValueError("Waveform explanations require a transformer checkpoint.")
    if model.model_type == "parameter_transformer" and (parameters is None or covariates is None):
        raise ValueError("Parameter-assisted explanations require static features and the two fixed parameters.")
    if model.model_type == "transformer" and parameters is not None:
        raise ValueError("The baseline Transformer does not accept physical parameters.")
    if batch_size < 1 or steps < 1 or epsilon <= 0:
        raise ValueError("batch_size, steps, and epsilon must be positive.")
    if method not in {"gradient_ratio", "integrated_gradients"}:
        raise ValueError("method must be gradient_ratio or integrated_gradients.")
    arrays = (waveforms,) if covariates is None else (waveforms, covariates)
    if parameters is not None:
        arrays = (*arrays, parameters)
    tensors = input_tensors(arrays)
    waveform = tensors[0]
    static = tensors[1] if len(tensors) > 1 else None
    auxiliary = tensors[2] if len(tensors) > 2 else None
    if not len(waveform):
        return np.empty(tuple(waveform.shape), dtype=np.float32)
    device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    chunks = []
    try:
        with torch.enable_grad():
            for start in range(0, len(waveform), batch_size):
                x = waveform[start:start + batch_size].to(device)
                st = None if static is None else static[start:start + batch_size].to(device)
                physical = None if auxiliary is None else auxiliary[start:start + batch_size].to(device)

                def gradient(point):
                    point = point.detach().requires_grad_(True)
                    logits = model(point, st) if physical is None else model(point, st, physical)
                    output = torch.sigmoid(logits)
                    return torch.autograd.grad(output.sum(), point, create_graph=False)[0]

                if method == "gradient_ratio":
                    baseline_gradient = gradient(torch.zeros_like(x))
                    input_gradient = gradient(x)
                    values = x * input_gradient / (input_gradient - baseline_gradient + epsilon)
                else:
                    integral = torch.zeros_like(x)
                    for index in range(steps + 1):
                        weight = 0.5 if index in {0, steps} else 1.0
                        integral += weight * gradient(x * (index / steps))
                    values = x * integral / steps
                if not torch.isfinite(values).all():
                    raise FloatingPointError("Nonfinite attribution; try integrated_gradients.")
                chunks.append(values.detach().cpu().numpy())
        return np.concatenate(chunks, axis=0)
    finally:
        model.train(was_training)


def _means_from_peak(values, peak, width):
    before = [values[max(0, end - width):end].mean() for end in range(peak, 0, -width)][::-1]
    after = [values[start:start + width].mean() for start in range(peak, len(values), width)]
    return before, after


def _pad(rows, left=False):
    length = max((len(row) for row in rows), default=0)
    array = np.full((len(rows), length), np.nan, dtype=np.float32)
    for index, row in enumerate(rows):
        if row:
            start = length - len(row) if left else 0
            array[index, start:start + len(row)] = row
    return array


def peak_segments(waveforms, scores, axis="all", segment_size=30):
    waveform, scores = np.asarray(waveforms), np.asarray(scores)
    if waveform.shape != scores.shape or waveform.ndim != 3 or not waveform.shape[1]:
        raise ValueError("Waveforms and scores must have equal nonempty [N,T,C] shapes.")
    if not np.isfinite(waveform).all() or not np.isfinite(scores).all() or segment_size < 1:
        raise ValueError("Finite inputs and positive segment_size are required.")
    if axis == "all":
        gm, effects = waveform.max(axis=2), scores.mean(axis=2)
    else:
        if not isinstance(axis, int) or not 0 <= axis < waveform.shape[2]:
            raise ValueError("axis must be 'all' or a valid component index.")
        gm, effects = waveform[:, :, axis], scores[:, :, axis]
    peak = gm.argmax(axis=1)
    pre_gm, post_gm, pre_score, post_score = [], [], [], []
    for index, peak_index in enumerate(peak):
        before, after = _means_from_peak(gm[index], int(peak_index), segment_size)
        pre_gm.append(before)
        post_gm.append(after)
        before, after = _means_from_peak(effects[index], int(peak_index), segment_size)
        pre_score.append(before)
        post_score.append(after)
    return {"prepeakgm": _pad(pre_gm, left=True), "postpeakgm": _pad(post_gm),
            "prepeakshap": _pad(pre_score, left=True), "postpeakshap": _pad(post_score)}


def save_explanations(directory, waveforms, scores, *, method="gradient_ratio",
                      segment_size=30, row_indices=None):
    output = Path(directory)
    output.mkdir(parents=True, exist_ok=True)
    np.save(output / "all_scores_3d.npy", scores)
    for axis in [*range(waveforms.shape[2]), "all"]:
        for name, values in peak_segments(waveforms, scores, axis, segment_size).items():
            np.save(output / f"{name}_{axis}.npy", values)
    if row_indices is not None:
        np.save(output / "row_indices.npy", row_indices)
    (output / "metadata.json").write_text(json.dumps({
        "method": method, "segment_size": segment_size, "baseline": "zero waveform",
        "output": "probability", "static_covariates": "held fixed",
        "padding": "NaN", "legacy_shap_filenames": "These files contain custom gradients, not SHAP."
    }, indent=2), encoding="utf-8")

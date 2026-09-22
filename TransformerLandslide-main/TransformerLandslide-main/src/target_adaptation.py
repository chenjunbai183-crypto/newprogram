"""Small supervised adapters; all fit functions receive adaptation rows only."""
import warnings

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score
from sklearn.preprocessing import StandardScaler
import torch

from .cross_event import encode_waveforms, require_frozen, state_digest
from .parameter_features import ParameterAugmentedTransformer


def score_metrics(labels, scores, threshold=0.0):
    """Rank with float64 decision scores; decide using strict score > threshold."""
    y, s = np.asarray(labels, dtype=np.int8), np.asarray(scores, dtype=np.float64)
    if y.ndim != 1 or s.shape != y.shape or not len(y) or not np.isfinite(s).all():
        raise ValueError("Require finite, aligned, nonempty labels and scores.")
    if not np.isin(y, [0, 1]).all():
        raise ValueError("Labels must be binary.")
    prediction, p = s > threshold, expit(s)
    tn, fp, fn, tp = map(int, confusion_matrix(y, prediction, labels=[0, 1]).ravel())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    fpr = fp / (tn + fp) if tn + fp else None
    both = bool(np.unique(y).size == 2)
    return {
        "n_samples": len(y), "positives": int(y.sum()), "negatives": int((1-y).sum()),
        "prevalence": float(y.mean()), "auc": float(roc_auc_score(y, s)) if both else None,
        "ap": float(average_precision_score(y, s)) if y.sum() else None,
        "f1": 2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.0,
        "precision": precision, "recall": recall, "fpr": fpr,
        "balanced_accuracy": (recall+1-fpr)/2 if both else None,
        "accuracy": (tp+tn)/len(y), "bce": float(np.mean(np.logaddexp(0, s)-y*s)),
        "brier": float(np.mean((p-y)**2)), "predicted_positive_fraction": float(prediction.mean()),
        "tn": tn, "fp": fp, "fn": fn, "tp": tp, "threshold_logit": float(threshold),
    }


def fit_bias(logits, labels):
    """Unique intercept-only BCE optimum; no class weighting or slope change."""
    x, y = np.asarray(logits, dtype=np.float64), np.asarray(labels, dtype=np.float64)
    if x.shape != y.shape or np.unique(y).size != 2 or not np.isfinite(x).all():
        raise ValueError("Bias fitting requires aligned finite logits and both classes.")
    return float(brentq(lambda b: expit(x+b).mean()-y.mean(),
                        -float(x.max())-50, -float(x.min())+50, xtol=1e-12))


def fit_f1_threshold(logits, labels):
    """Fit a strict > cutoff, grouping ties; tied optima choose the higher cutoff."""
    x, y = np.asarray(logits, dtype=np.float64), np.asarray(labels, dtype=np.int8)
    if x.shape != y.shape or np.unique(y).size != 2 or not np.isfinite(x).all():
        raise ValueError("Threshold fitting requires aligned finite logits and both classes.")
    order = np.argsort(-x, kind="stable")
    sorted_x, sorted_y = x[order], y[order]
    ends = np.r_[np.flatnonzero(sorted_x[:-1] != sorted_x[1:]), len(x)-1]
    tp, count = np.cumsum(sorted_y)[ends], ends+1
    f1 = 2*tp/(count+int(y.sum()))
    best = int(np.argmax(f1))
    return float(np.nextafter(sorted_x[ends[best]], -np.inf))


def fit_linear(features, labels, c=1.0, max_iter=2000, tol=1e-7):
    """Fit train-only scaling and an L2 logistic head, with prespecified C."""
    x, y = np.asarray(features, dtype=np.float64), np.asarray(labels, dtype=np.int8)
    if np.unique(y).size != 2 or not np.isfinite(x).all():
        raise ValueError("Linear probing requires finite features and both classes.")
    scaler = StandardScaler().fit(x)
    model = LogisticRegression(C=c, penalty="l2", solver="lbfgs", class_weight=None,
                               max_iter=max_iter, tol=tol, fit_intercept=True)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        model.fit(scaler.transform(x), y)
    state = {"mean": scaler.mean_, "scale": scaler.scale_, "coef": model.coef_[0],
             "intercept": model.intercept_, "iterations": int(model.n_iter_[0]),
             "features": x.shape[1], "train_samples": len(y), "C": float(c)}
    np.testing.assert_allclose(linear_scores(x, state), model.decision_function(scaler.transform(x)),
                               atol=1e-8, rtol=1e-8)
    return state


def linear_scores(features, state):
    weights = state["coef"] / state["scale"]
    offset = float(state["intercept"][0] - state["mean"] @ weights)
    return np.asarray(features, dtype=np.float64) @ weights + offset


def fusion_rows(cache, positions):
    positions = np.asarray(positions, dtype=np.int64)
    return np.concatenate((cache["waveform_features"][cache["waveform_map"][positions]],
                           cache["static_features"][positions]), axis=1).astype(np.float64)


def fusion_scores(cache, state, positions):
    """Algebraically exact linear inference without repeating 6,513 waveform columns."""
    positions = np.asarray(positions, dtype=np.int64)
    width = cache["waveform_features"].shape[1]
    w = state["coef"] / state["scale"]
    offset = float(state["intercept"][0] - state["mean"] @ w)
    bank_scores = cache["waveform_features"].astype(np.float64) @ w[:width]
    result = bank_scores[cache["waveform_map"][positions]] + offset
    for start in range(0, len(positions), 4096):
        part = positions[start:start+4096]
        result[start:start+len(part)] += cache["static_features"][part].astype(np.float64) @ w[width:]
    return result


@torch.inference_mode()
def extract_fusion(model, waveforms, waveform_indices, covariates, physical, saved_logits, batch_size=256):
    """Cache the actual input to model.mlp, with original-forward and logit parity."""
    require_frozen(model)
    before, device = state_digest(model), next(model.parameters()).device
    bank_ids, mapping = np.unique(waveform_indices, return_inverse=True)
    bank = torch.stack([encode_waveforms(model, torch.tensor(
        np.asarray(waveforms[i]).T[None], dtype=torch.float32, device=device))[0] for i in bank_ids])
    n = len(covariates)
    static_cache = np.empty((n, int(model.modelparam["outfeatures"])), dtype=np.float32)
    reconstructed = np.empty(n, dtype=np.float32)
    assisted = isinstance(model, ParameterAugmentedTransformer)
    if assisted and (physical is None or physical.shape != (n, 2)):
        raise ValueError("Expected aligned current-version source PINN features.")
    for start in range(0, n, batch_size):
        stop = min(n, start+batch_size)
        x = torch.tensor(covariates[start:stop], dtype=torch.float32, device=device)
        if assisted:
            params = torch.tensor(physical[start:stop], dtype=torch.float32, device=device)
            x = torch.cat((x, (params-model.geotechnical_mean)/model.geotechnical_scale), dim=1)
        encoded = torch.relu(model.const_output(model.const_tower(x)))
        static_cache[start:stop] = encoded.cpu().numpy()
        fused = torch.cat((bank[mapping[start:stop]], encoded), dim=1)
        reconstructed[start:stop] = model.classifier(model.mlp(fused)).flatten().cpu().numpy()
    np.testing.assert_allclose(reconstructed, saved_logits, atol=2e-5, rtol=2e-5)
    cache = {"waveform_features": bank.cpu().numpy(), "waveform_map": mapping,
             "waveform_bank_ids": bank_ids, "static_features": static_cache}
    # Capture the actual pre-MLP input on every represented waveform and additional rows.
    checks = sorted(set([int(np.flatnonzero(mapping == i)[0]) for i in range(len(bank_ids))]
                        + np.linspace(0, n-1, 8, dtype=int).tolist()))
    captured = []
    handle = model.mlp.register_forward_pre_hook(lambda _module, inputs: captured.append(inputs[0].cpu().numpy()))
    direct_diff = 0.0
    try:
        for pos in checks:
            wave = torch.tensor(np.asarray(waveforms[waveform_indices[pos]]).T[None], dtype=torch.float32, device=device)
            x = torch.tensor(covariates[pos:pos+1], dtype=torch.float32, device=device)
            params = torch.tensor(physical[pos:pos+1], dtype=torch.float32, device=device) if assisted else None
            direct = model(wave, x, params) if assisted else model(wave, x)
            np.testing.assert_allclose(captured.pop(), fusion_rows(cache, [pos]), atol=2e-5, rtol=2e-5)
            np.testing.assert_allclose(direct.cpu().numpy().reshape(-1), reconstructed[pos:pos+1], atol=2e-5, rtol=2e-5)
            direct_diff = max(direct_diff, abs(float(direct.item())-float(reconstructed[pos])))
    finally:
        handle.remove()
    if before != state_digest(model):
        raise AssertionError("Frozen encoder weights or BatchNorm buffers changed.")
    if not np.isfinite(static_cache).all() or not np.isfinite(cache["waveform_features"]).all():
        raise FloatingPointError("Nonfinite cached representations.")
    return cache, {"state_before": before, "state_after": state_digest(model), "frozen": True,
                   "rows": n, "unique_waveforms": len(bank_ids), "waveform_width": bank.shape[1],
                   "static_width": static_cache.shape[1], "fusion_width": bank.shape[1]+static_cache.shape[1],
                   "direct_forward_checks": len(checks), "max_direct_logit_difference": direct_diff,
                   "max_saved_logit_difference": float(np.max(np.abs(reconstructed-saved_logits))),
                   "layer": "input to model.mlp; pooled waveform concatenated with ReLU const_output"}

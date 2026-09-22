"""Plots shared by the migrated notebooks; plotting imports are optional."""
from pathlib import Path
import json

import numpy as np


def plot_roc(results, output):
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_curve, roc_auc_score
    fig, ax = plt.subplots(figsize=(5, 5), dpi=150)
    plotted = False
    for name, labels, probabilities in results:
        if labels is None or np.unique(labels).size < 2:
            continue
        p = np.asarray(probabilities).reshape(-1)
        fpr, tpr, _ = roc_curve(labels, p)
        ax.plot(fpr, tpr, label=f"{name} (AUC={roc_auc_score(labels, p):.3f})", lw=1)
        plotted = True
    ax.plot([0, 1], [0, 1], "--", color="grey")
    ax.set(xlabel="False positive rate", ylabel="True positive rate", xlim=(0, 1), ylim=(0, 1))
    if plotted:
        ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output)
    return fig


def _segment_arrays(directory, axis, mask, dt):
    directory = Path(directory)
    metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    pre = np.load(directory / f"prepeakshap_{axis}.npy")
    post = np.load(directory / f"postpeakshap_{axis}.npy")
    before = np.load(directory / f"prepeakgm_{axis}.npy")
    after = np.load(directory / f"postpeakgm_{axis}.npy")
    mask = np.asarray(mask, dtype=bool)
    if mask.shape != (len(pre),):
        raise ValueError("Selection mask and attribution rows differ.")
    time = np.arange(-pre.shape[1], post.shape[1]) * dt * metadata["segment_size"]
    return time, np.clip(np.abs(np.hstack((pre, post))[mask]), 0, 1), np.hstack((before, after))[mask]


def plot_attribution_density(directory, mask, output, dt=0.03136454464284435):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(3, sharex=True, figsize=(7, 6), dpi=150)
    for axis, ax in enumerate(axes):
        time, score, _ = _segment_arrays(directory, axis, mask, dt)
        x = np.broadcast_to(time, score.shape)
        keep = np.isfinite(score) & (score != 0)
        if keep.any():
            ax.hexbin(x[keep], score[keep], gridsize=80, cmap="summer", mincnt=1)
        else:
            ax.text(0.5, 0.5, "No selected nonzero attributions", transform=ax.transAxes, ha="center")
        ax.set(ylabel=f"Component {axis}", ylim=(0, 1))
        ax.axvline(0, color="grey", lw=0.7)
    axes[-1].set_xlabel("Time relative to peak (s)")
    fig.tight_layout()
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=300)
    return fig


def plot_attribution_cases(directory, mask, output, case_indices=None, axis=0,
                           dt=0.03136454464284435):
    import matplotlib.pyplot as plt
    time, score, waveform = _segment_arrays(directory, axis, mask, dt)
    indices = list(range(min(3, len(score)))) if case_indices is None else list(case_indices)
    if any(index < 0 or index >= len(score) for index in indices):
        raise ValueError("Requested case index exceeds the selected sample count.")
    fig, axes = plt.subplots(max(1, len(indices)), sharex=True, squeeze=False, figsize=(7, 6), dpi=150)
    for row, index in enumerate(indices):
        ax = axes[row, 0]
        ax.plot(time, score[index], color="red", lw=0.7)
        ax.set_ylabel("Attribution")
        twin = ax.twinx()
        twin.plot(time, waveform[index], color="green", lw=0.7)
        twin.set_ylabel("Waveform")
    if not indices:
        axes[0, 0].text(0.5, 0.5, "No selected samples", transform=axes[0, 0].transAxes, ha="center")
    axes[-1, 0].set_xlabel("Time relative to peak (s)")
    fig.tight_layout()
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=300)
    return fig

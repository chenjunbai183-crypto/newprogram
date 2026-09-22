"""Create the 600-dpi English publication figure for the Nepal comparison."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.colors import Normalize


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RUN_DIR = PROJECT_ROOT / "checkpoints" / "nepal_comparison_20260914"
COMPARISON_PATH = RUN_DIR / "comparison.json"
RECONCILIATION_PATH = RUN_DIR / "assisted_confusion_matrix_reconciled.json"
OUTPUT_DIR = RUN_DIR / "figures"


def load_inputs():
    comparison = json.loads(COMPARISON_PATH.read_text(encoding="utf-8"))
    reconciliation = json.loads(RECONCILIATION_PATH.read_text(encoding="utf-8"))
    return comparison, reconciliation


def configure_fonts():
    # The Windows Times New Roman family is installed and registered with Matplotlib.
    font_manager.findfont("Times New Roman", fallback_to_default=False)
    mpl.rcParams.update(
        {
            "font.family": "Times New Roman",
            "font.serif": ["Times New Roman"],
            "mathtext.fontset": "stix",
            "axes.unicode_minus": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.linewidth": 0.8,
            "xtick.major.width": 0.7,
            "ytick.major.width": 0.7,
        }
    )


def make_figure(comparison, reconciliation):
    baseline = comparison["results"]["baseline"]
    assisted = comparison["results"]["assisted"].copy()
    derived = reconciliation["derived_metrics"]
    for key in ("binary_accuracy", "balanced_accuracy", "binary_io_u"):
        assisted[key] = derived[key]

    metric_keys = (
        "auc",
        "f1",
        "precision",
        "recall",
        "binary_accuracy",
        "balanced_accuracy",
        "binary_io_u",
    )
    metric_labels = (
        "AUC",
        "F1-score",
        "Precision",
        "Recall",
        "Accuracy",
        "Balanced\naccuracy",
        "IoU",
    )
    baseline_values = np.array([baseline[key] for key in metric_keys], dtype=float)
    assisted_values = np.array([assisted[key] for key in metric_keys], dtype=float)

    # A compact, journal-style two-panel composition.
    fig = plt.figure(figsize=(7.25, 4.95), dpi=600)
    grid = fig.add_gridspec(
        1,
        2,
        width_ratios=(1.72, 1.0),
        wspace=0.34,
        left=0.075,
        right=0.985,
        top=0.97,
        bottom=0.12,
    )
    ax_metrics = fig.add_subplot(grid[0, 0])
    ax_cm = fig.add_subplot(grid[0, 1])

    x = np.arange(len(metric_keys))
    width = 0.36
    baseline_color = "#2F5597"
    assisted_color = "#C0504D"
    edge_color = "#2B2B2B"
    bars_a = ax_metrics.bar(
        x - width / 2,
        baseline_values,
        width,
        label="Original Transformer",
        color=baseline_color,
        edgecolor=edge_color,
        linewidth=0.45,
        zorder=3,
    )
    bars_b = ax_metrics.bar(
        x + width / 2,
        assisted_values,
        width,
        label="Parameter-assisted Transformer",
        color=assisted_color,
        edgecolor=edge_color,
        linewidth=0.45,
        zorder=3,
    )
    ax_metrics.set_ylim(0.78, 1.0)
    ax_metrics.set_ylabel("Metric value", fontsize=10)
    ax_metrics.set_xticks(x, metric_labels, fontsize=9)
    ax_metrics.set_yticks(np.arange(0.80, 1.001, 0.05))
    ax_metrics.tick_params(axis="y", labelsize=9, length=3)
    ax_metrics.grid(axis="y", color="#BFBFBF", linewidth=0.45, alpha=0.75, zorder=0)
    ax_metrics.spines["top"].set_visible(False)
    ax_metrics.spines["right"].set_visible(False)
    ax_metrics.legend(
        loc="upper left",
        frameon=False,
        fontsize=8.8,
        handlelength=1.2,
        handletextpad=0.45,
        borderaxespad=0.0,
    )
    for bars in (bars_a, bars_b):
        for bar in bars:
            value = bar.get_height()
            ax_metrics.text(
                bar.get_x() + bar.get_width() / 2,
                value + 0.004,
                f"{value:.3f}",
                ha="center",
                va="bottom",
                fontsize=7.2,
                rotation=90,
                clip_on=False,
            )
    ax_metrics.text(
        -0.10,
        1.035,
        "(a)",
        transform=ax_metrics.transAxes,
        fontsize=11,
        fontweight="bold",
        va="bottom",
    )

    cm = np.asarray(
        reconciliation["derivation"]["selected_confusion_matrix_labels_0_1"],
        dtype=int,
    )
    image = ax_cm.imshow(
        cm,
        cmap="Blues",
        norm=Normalize(vmin=0, vmax=int(cm.max())),
        interpolation="nearest",
        aspect="equal",
    )
    ax_cm.set_xticks([0, 1], ["Non-landslide", "Landslide"], fontsize=9)
    ax_cm.set_yticks([0, 1], ["Non-landslide", "Landslide"], fontsize=9)
    ax_cm.set_xlabel("Predicted class", fontsize=10, labelpad=5)
    ax_cm.set_ylabel("True class", fontsize=10, labelpad=5)
    ax_cm.tick_params(length=0)
    for row in range(cm.shape[0]):
        for col in range(cm.shape[1]):
            color = "white" if cm[row, col] > cm.max() * 0.52 else "#1F1F1F"
            ax_cm.text(
                col,
                row,
                f"{cm[row, col]:,}",
                ha="center",
                va="center",
                color=color,
                fontsize=11,
                fontweight="bold",
            )
    for spine in ax_cm.spines.values():
        spine.set_linewidth(0.8)
        spine.set_color("#444444")
    ax_cm.text(
        -0.18,
        1.035,
        "(b)",
        transform=ax_cm.transAxes,
        fontsize=11,
        fontweight="bold",
        va="bottom",
    )

    return fig


def main():
    configure_fonts()
    comparison, reconciliation = load_inputs()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    figure = make_figure(comparison, reconciliation)
    png_path = OUTPUT_DIR / "nepal_parameter_assisted_comparison_600dpi.png"
    pdf_path = OUTPUT_DIR / "nepal_parameter_assisted_comparison.pdf"
    tiff_path = OUTPUT_DIR / "nepal_parameter_assisted_comparison_600dpi.tif"
    figure.savefig(png_path, dpi=600, facecolor="white")
    figure.savefig(tiff_path, dpi=600, facecolor="white", pil_kwargs={"compression": "tiff_lzw"})
    figure.savefig(pdf_path, facecolor="white")
    plt.close(figure)
    print(json.dumps(
        {
            "png": str(png_path),
            "tiff": str(tiff_path),
            "pdf": str(pdf_path),
            "dpi": 600,
            "font": "Times New Roman",
            "size_inches": [7.25, 4.95],
        },
        indent=2,
    ))


if __name__ == "__main__":
    main()

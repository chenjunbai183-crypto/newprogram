"""Binary metrics and optional row-aligned geospatial exports."""
from pathlib import Path

import numpy as np
from sklearn import metrics

from .preparedata import binary_labels


def binary_metrics(labels, probabilities, threshold=0.5):
    y = binary_labels(labels)
    p = np.asarray(probabilities).reshape(-1)
    if not len(y) or len(y) != len(p) or not np.isfinite(p).all():
        raise ValueError("Metrics require equally sized, nonempty finite arrays.")
    if np.any((p < 0) | (p > 1)) or not 0 <= threshold <= 1:
        raise ValueError("Probabilities and threshold must be in [0,1].")
    predicted = p > threshold
    both_classes = np.unique(y).size == 2
    return {
        "auc": float(metrics.roc_auc_score(y, p)) if both_classes else None,
        "binary_accuracy": float(metrics.accuracy_score(y, predicted)),
        "balanced_accuracy": float(metrics.balanced_accuracy_score(y, predicted)) if both_classes else None,
        "binary_io_u": float(metrics.jaccard_score(y, predicted, zero_division=0)),
        "f1": float(metrics.f1_score(y, predicted, zero_division=0)),
        "precision": float(metrics.precision_score(y, predicted, zero_division=0)),
        "recall": float(metrics.recall_score(y, predicted, zero_division=0)),
        "n_samples": int(len(y)),
    }


def prediction_groups(labels, terrain_pgv, timeseries_terrain, threshold=0.5):
    y = binary_labels(labels).astype(bool)
    tp, tt = np.asarray(terrain_pgv).reshape(-1), np.asarray(timeseries_terrain).reshape(-1)
    if tp.shape != y.shape or tt.shape != y.shape:
        raise ValueError("Predictions must align with the labels.")
    if not np.isfinite(tp).all() or not np.isfinite(tt).all():
        raise ValueError("Predictions must be finite.")
    # Disjoint true-positive groups, with the previously undefined arrays explicit.
    changed = y & (tp <= threshold) & (tt > threshold)
    both = y & (tp > threshold) & (tt > threshold)
    return changed, both


def export_geospatial(stations_path, output_dir, predictions, row_indices,
                      changed=None, both=None):
    import geopandas as gpd
    stations = gpd.read_file(stations_path)
    rows = np.asarray(row_indices, dtype=np.int64)
    if rows.ndim != 1 or len(np.unique(rows)) != len(rows) or np.any(rows < 0) or np.any(rows >= len(stations)):
        raise ValueError("Invalid source-row indices for station geometries.")
    locations = stations.iloc[rows].copy()
    for name, values in predictions.items():
        values = np.asarray(values).reshape(-1)
        if len(values) != len(locations):
            raise ValueError(f"Prediction length does not match station rows: {name}")
        locations[name] = values
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    locations.to_file(output / "allProbs.gpkg", driver="GPKG")
    for name, mask in (("changed_preds", changed), ("both_preds", both)):
        if mask is not None:
            mask = np.asarray(mask, dtype=bool)
            if mask.shape != (len(locations),):
                raise ValueError("Geospatial selection mask has the wrong shape.")
            locations.loc[mask].to_file(output / f"{name}.gpkg", driver="GPKG")
    return locations

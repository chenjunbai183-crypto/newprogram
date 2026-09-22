"""Minimal source-compatible preprocessing and explicit sample-ID alignment."""
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch

NUMERICAL_COLUMNS = ("Est_m", "Nrt_m", "HC_m", "VC_m", "Slp_m", "Prc_m",
                     "NDVI_m", "PGA_Usgs", "Sand_m", "Silt_m", "Clay_m", "Bdod_m")


def sample_ids(values):
    array = np.asarray(values)
    if array.ndim != 1 or pd.isna(array).any():
        raise ValueError("Sample IDs must be a one-dimensional nonmissing array.")
    ids = np.array([value.decode("utf-8") if isinstance(value, bytes) else str(value)
                    for value in array], dtype=str)
    if any(not value.strip() for value in ids) or len(np.unique(ids)) != len(ids):
        raise ValueError("Sample IDs must be nonempty and unique.")
    return ids


def read_table(path, id_column="sample_id"):
    path = Path(path)
    if path.suffix.lower() == ".csv":
        table = pd.read_csv(path, dtype={id_column: str, "GLG": str}, keep_default_na=False)
    elif path.suffix.lower() in {".gpkg", ".shp", ".geojson"}:
        import geopandas as gpd
        table = gpd.read_file(path)
    elif path.suffix.lower() in {".parquet", ".pq"}:
        table = pd.read_parquet(path)
    else:
        raise ValueError("PINN table must be CSV, GeoPackage, shapefile, GeoJSON, or Parquet.")
    if id_column not in table:
        raise ValueError(f"PINN table requires explicit ID column {id_column!r}.")
    table = table.copy()
    table[id_column] = sample_ids(table[id_column].to_numpy())
    return table


def align_table(table, ids, id_column="sample_id"):
    requested = sample_ids(ids)
    available = sample_ids(table[id_column].to_numpy())
    positions = {value: index for index, value in enumerate(available)}
    missing = [value for value in requested if value not in positions]
    if missing:
        raise ValueError(f"PINN feature table is missing sample IDs: {missing[:5]}")
    return table.iloc[[positions[value] for value in requested]].copy()


class TabularPreprocessor:
    def __init__(self, max_tokens=9, include_lithology=True, numeric_transform="standard"):
        if max_tokens < 2:
            raise ValueError("max_tokens must include an OOV bucket and at least one category.")
        self.max_tokens = int(max_tokens)
        if numeric_transform not in {"standard", "robust_asinh"}:
            raise ValueError("numeric_transform must be standard or robust_asinh.")
        self.numeric_transform = numeric_transform
        self.numerical_columns = NUMERICAL_COLUMNS
        self.categorical_columns = ("GLG",) if include_lithology else ()
        self.fitted = False

    def _numeric(self, table):
        required = set(self.numerical_columns) | set(self.categorical_columns)
        missing = required.difference(table.columns)
        if missing:
            raise ValueError(f"Missing PINN features: {sorted(missing)}")
        values = table.loc[:, list(self.numerical_columns)].to_numpy(dtype=np.float32, copy=True)
        if not np.isfinite(values).all():
            raise ValueError("PINN numeric features must be finite; no implicit imputation.")
        return values

    @staticmethod
    def _categories(table, column):
        return [value.decode("utf-8") if isinstance(value, bytes) else str(value)
                for value in table[column].to_numpy()]

    def fit(self, table):
        values = self._numeric(table)
        if not len(values):
            raise ValueError("Cannot fit preprocessing on an empty table.")
        self.means = values.mean(0, dtype=np.float32).tolist()
        self.variances = values.var(0, dtype=np.float32).tolist()
        if self.numeric_transform == "robust_asinh":
            # Same source-only algorithm as the independent Transformer package.
            numeric64 = values.astype(np.float64)
            center = np.median(numeric64, axis=0)
            q25, q75 = np.quantile(numeric64, [.25, .75], axis=0)
            scale = (q75 - q25) / 1.3489795003921634
            tolerance = np.finfo(np.float64).eps * np.maximum(1., np.max(np.abs(numeric64), axis=0)) * 32
            fallback = scale <= tolerance
            scale = np.where(fallback, numeric64.std(axis=0, ddof=0), scale)
            constant = scale <= tolerance
            scale = np.where(constant, 1., scale)
            self.robust_center = center.astype(np.float32).tolist()
            self.robust_scale = scale.astype(np.float32).tolist()
            self.fit_rows = len(values)
        self.category_vocabularies = {}
        for column in self.categorical_columns:
            counts = Counter(self._categories(table, column))
            self.category_vocabularies[column] = sorted(
                counts, key=lambda token: (counts[token], token), reverse=True
            )[:self.max_tokens - 1]
        self.fitted = True
        return self

    @property
    def encoded_feature_count(self):
        if not self.fitted:
            raise ValueError("Preprocessor is not fitted.")
        return len(self.numerical_columns) + sum(len(v) + 1 for v in self.category_vocabularies.values())

    def transform(self, table):
        if not self.fitted:
            raise ValueError("Preprocessor is not fitted.")
        numeric = self._numeric(table)
        means, variances = np.asarray(self.means, dtype=np.float32), np.asarray(self.variances, dtype=np.float32)
        scale = np.maximum(np.sqrt(variances), np.finfo(np.float32).eps)
        if self.numeric_transform == "robust_asinh":
            center = np.asarray(self.robust_center, dtype=np.float32)
            robust_scale = np.asarray(self.robust_scale, dtype=np.float32)
            parts = [np.arcsinh((numeric - center) / robust_scale)]
        else:
            parts = [(numeric - means) / scale]
        for column in self.categorical_columns:
            vocabulary = self.category_vocabularies[column]
            mapping = {token: index + 1 for index, token in enumerate(vocabulary)}
            index = np.array([mapping.get(value, 0) for value in self._categories(table, column)])
            parts.append(np.eye(len(vocabulary) + 1, dtype=np.float32)[index])
        return {"encoded_features": torch.from_numpy(np.concatenate(parts, axis=1).astype(np.float32)),
                "slope": torch.from_numpy(numeric[:, self.numerical_columns.index("Slp_m")].copy())[:, None],
                "pga": torch.from_numpy(numeric[:, self.numerical_columns.index("PGA_Usgs")].copy())[:, None]}

    def state_dict(self):
        if not self.fitted:
            raise ValueError("Preprocessor is not fitted.")
        state = {"numerical_columns": list(self.numerical_columns), "categorical_columns": list(self.categorical_columns),
                "max_tokens": self.max_tokens, "means": self.means, "variances": self.variances,
                "category_vocabularies": self.category_vocabularies, "fitted": True,
                "lithology_scheme": "raw" if self.categorical_columns else "none"}
        if self.numeric_transform == "robust_asinh":
            state.update(numeric_transform=self.numeric_transform, robust_center=self.robust_center,
                         robust_scale=self.robust_scale, fit_rows=self.fit_rows, fit_scope="inverse_fit_only")
        return state

    @classmethod
    def from_state_dict(cls, state):
        if state.get("lithology_scheme", "raw") not in {"raw", "none"}:
            raise ValueError("Only original raw-lithology or explicit numeric-only preprocessing is supported.")
        instance = cls(state["max_tokens"], numeric_transform=state.get("numeric_transform", "standard"))
        instance.numerical_columns = tuple(state["numerical_columns"])
        instance.categorical_columns = tuple(state["categorical_columns"])
        instance.means = [float(value) for value in state["means"]]
        instance.variances = [float(value) for value in state["variances"]]
        instance.category_vocabularies = {key: list(values) for key, values in state["category_vocabularies"].items()}
        instance.fitted = bool(state.get("fitted", True))
        if not instance.fitted or len(instance.means) != len(instance.numerical_columns):
            raise ValueError("Invalid preprocessing state.")
        if not np.isfinite(instance.means).all() or not np.isfinite(instance.variances).all() or np.any(np.array(instance.variances) < 0):
            raise ValueError("Invalid preprocessing statistics.")
        if instance.numeric_transform == "robust_asinh":
            instance.robust_center = [float(v) for v in state["robust_center"]]
            instance.robust_scale = [float(v) for v in state["robust_scale"]]
            instance.fit_rows = int(state["fit_rows"])
            if (len(instance.robust_center) != len(instance.numerical_columns)
                    or len(instance.robust_scale) != len(instance.numerical_columns)
                    or not np.isfinite(instance.robust_center).all() or not np.isfinite(instance.robust_scale).all()
                    or np.any(np.asarray(instance.robust_scale) <= 0) or instance.fit_rows < 1):
                raise ValueError("Invalid robust source preprocessing statistics.")
        return instance

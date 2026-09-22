"""Read the supplied dense/indexed earthquake dataset without expanding waveforms."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .parameter_features import PARAMETER_NAMES, PARAMETER_UNITS, validated_ids
from .preparedata import binary_labels

STATIC_FEATURES = ("Est_m", "Nrt_m", "HC_m", "VC_m", "Slp_m", "Prc_m",
                   "NDVI_m", "PGA_Usgs", "Sand_m", "Silt_m", "Clay_m", "Bdod_m")


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024**2), b""):
            digest.update(chunk)
    return digest.hexdigest()


class EarthquakeBundle:
    """Memory-mapped storage; waveform conversion occurs only for requested rows."""
    def __init__(self, root, region):
        self.root = Path(root).resolve()
        self.region = str(region)
        self.metadata = json.loads((self.root / "metadata.json").read_text(encoding="utf-8"))
        if self.region not in self.metadata["folders"]:
            raise ValueError(f"Unknown dataset region: {region}")
        self.folder = self.root / self.region
        columns = tuple(item["name"] for item in self.metadata["static_feature_columns"])
        if columns != STATIC_FEATURES:
            raise ValueError("Dataset numeric feature order differs from the declared 12-column interface.")
        self.covariates = np.load(self.folder / "covars_extended.npy", mmap_mode="r", allow_pickle=False)
        self.labels = binary_labels(np.load(self.folder / "labels.npy", allow_pickle=False))
        n = len(self.labels)
        if not n or self.covariates.shape != (n, len(STATIC_FEATURES)) or not np.isfinite(self.covariates).all():
            raise ValueError("Expected nonempty finite [N,12] static features aligned with labels.")
        with (self.folder / "sample_index.csv").open(encoding="utf-8", newline="") as stream:
            self.index = list(csv.DictReader(stream))
        if len(self.index) != n or any(int(row["array_row_index"]) != i for i, row in enumerate(self.index)):
            raise ValueError("sample_index.csv must follow contiguous array_row_index order.")
        self.sample_ids = validated_ids(np.array([f"{region}:{row['unit_id']}" for row in self.index]))
        if any(not row["unit_id"].strip() for row in self.index):
            raise ValueError("unit_id cannot be empty.")
        self.sample_ids_sha256 = hashlib.sha256(json.dumps(
            self.sample_ids.tolist(), ensure_ascii=True).encode("utf-8")).hexdigest()
        index_path = self.folder / "waveform_index.npy"
        if index_path.exists():
            self.waveforms = np.load(self.folder / "waveform_bank.npy", mmap_mode="r", allow_pickle=False)
            self.waveform_index = np.load(index_path, mmap_mode="r", allow_pickle=False)
            if (self.waveform_index.shape != (n,) or self.waveform_index.dtype.kind not in "iu"
                    or (self.waveform_index < 0).any() or (self.waveform_index >= len(self.waveforms)).any()):
                raise ValueError("Invalid sample-to-waveform-bank indices.")
            self.storage = "indexed"
        else:
            self.waveforms = np.load(self.folder / "v_TP_flt.npy", mmap_mode="r", allow_pickle=False)
            self.waveform_index = None
            self.storage = "dense"
            if len(self.waveforms) != n:
                raise ValueError("Dense waveform and label row counts differ.")
        contract = self.metadata["waveform_contract"]
        expected = (len(contract["components"]), int(contract["samples_per_record"]))
        if self.waveforms.ndim != 3 or self.waveforms.shape[1:] != expected or expected[0] != 3:
            raise ValueError("Waveform storage must be [N_or_K,3,T] matching metadata.")
        if contract["components"] != ["E", "N", "U"]:
            raise ValueError("Expected E, N, U waveform order.")
        self.timewindow = expected[1]

    def __len__(self):
        return len(self.labels)

    def waveform(self, row):
        bank_row = row if self.waveform_index is None else int(self.waveform_index[row])
        values = np.array(self.waveforms[bank_row].T, dtype=np.float32, order="C", copy=True)
        if not np.isfinite(values).all():
            raise ValueError(f"Nonfinite waveform for sample {self.sample_ids[row]}.")
        return values

    def dataset(self, rows=None, parameters=None, include_labels=True):
        return BundleSamples(self, rows, parameters, include_labels)

    def signature(self):
        """Small-file content hashes and storage identity; full hashes are audited separately."""
        files = ("covars_extended.npy", "labels.npy", "sample_index.csv", "waveform_index.npy")
        return {"region": self.region, "sample_ids_sha256": self.sample_ids_sha256,
                "row_count": len(self), "feature_names": list(STATIC_FEATURES),
                "storage": self.storage, "timewindow": self.timewindow,
                "files_sha256": {name: sha256_file(self.folder / name)
                                 for name in files if (self.folder / name).is_file()},
                "waveform_files": {path.name: {"bytes": path.stat().st_size,
                                             "mtime_ns": path.stat().st_mtime_ns}
                                   for path in self.folder.glob("*.npy") if path.name in
                                   {"waveform_bank.npy", "v_TP_flt.npy"}}}

    def report(self):
        return {"region": self.region, "samples": len(self),
                "label_counts": {str(int(k)): int(v) for k, v in zip(*np.unique(self.labels, return_counts=True))},
                "static_features": list(STATIC_FEATURES), "static_shape": list(self.covariates.shape),
                "waveform_storage": self.storage, "stored_waveform_shape": list(self.waveforms.shape),
                "logical_waveform_shape": [len(self), 3, self.timewindow],
                "sample_ids_unique": True, "csv_array_rows_aligned": True,
                "numeric_features_finite": True, "lithology_GLG_present": "GLG" in self.index[0],
                "waveform_check": "Only requested waveform rows are checked; use file hash audit for full integrity."}


class BundleSamples(Dataset):
    def __init__(self, bundle, rows=None, parameters=None, include_labels=True):
        self.bundle = bundle
        self.rows = np.arange(len(bundle), dtype=np.int64) if rows is None else np.asarray(rows, dtype=np.int64)
        if self.rows.ndim != 1 or (self.rows < 0).any() or (self.rows >= len(bundle)).any():
            raise ValueError("Invalid sample row selection.")
        self.parameters = parameters
        if parameters is not None and np.shape(parameters) != (len(bundle), 2):
            raise ValueError("Physical parameter array must be aligned [N,2].")
        self.include_labels = bool(include_labels)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = int(self.rows[index])
        values = [torch.from_numpy(self.bundle.waveform(row)),
                  torch.tensor(np.asarray(self.bundle.covariates[row]), dtype=torch.float32)]
        if self.parameters is not None:
            values.append(torch.tensor(self.parameters[row], dtype=torch.float32))
        if self.include_labels:
            values.append(torch.tensor([self.bundle.labels[row]], dtype=torch.float32))
        return tuple(values)


def read_bundle_parameters(path, bundle):
    """Align only the two frozen physical features to authoritative bundle IDs."""
    path = Path(path)
    with np.load(path, allow_pickle=False) as archive:
        if tuple(archive["feature_names"].tolist()) != PARAMETER_NAMES or tuple(archive["feature_units"].tolist()) != PARAMETER_UNITS:
            raise ValueError("Expected phi in radians and cohesion per thickness in kPa/m.")
        ids = validated_ids(archive["sample_ids"])
        values = np.asarray(archive["parameters"], dtype=np.float32)
        metadata = json.loads(str(archive["metadata_json"].item()))
    if values.shape != (len(ids), 2) or not np.isfinite(values).all():
        raise ValueError("Expected finite [N,2] physical parameters.")
    if np.any((values[:, 0] < 0) | (values[:, 0] >= np.pi / 2)) or np.any(values[:, 1] < 0):
        raise ValueError("Invalid physical parameter values.")
    if metadata.get("format") != "mlp-pinn-parameters-v1" or metadata.get("generator_frozen") is not True:
        raise ValueError("Expected a frozen documented parameter generator.")
    if not isinstance(metadata.get("generator_sha256"), str) or len(metadata["generator_sha256"]) != 64:
        raise ValueError("Missing inverse generator fingerprint.")
    positions = {value: i for i, value in enumerate(ids)}
    missing = [value for value in bundle.sample_ids if value not in positions]
    if missing:
        raise ValueError(f"No physical parameters for IDs: {missing[:5]}")
    return values[[positions[value] for value in bundle.sample_ids]], metadata, sha256_file(path)


def open_config_bundle(config, root):
    data = config["dataprepinargs"]
    base = Path(data["bundle_root"])
    bundle = EarthquakeBundle(base if base.is_absolute() else Path(root) / base, data["bundle_region"])
    if any(data.get(key, False) for key in ("removezeros", "Filter", "USGS", "Arias", "terrain", "addPGV", "onlyPGV")):
        raise ValueError("The bundle interface uses provided full waveforms and 12 static features without extra transforms.")
    if data.get("time_layout", "NCT") != "NCT":
        raise ValueError("The dataset bundle stores waveforms in NCT order.")
    p = config["modelparam"]
    expected = 14 if config.get("model_type") == "parameter_transformer" else 12
    if int(p["infeatures"]) != expected or not p.get("includeconst", False):
        raise ValueError(f"Bundle static branch requires infeatures={expected} and includeconst=true.")
    if int(p["timewindow"]) != bundle.timewindow or int(p["timefeature"]) != 3:
        raise ValueError("Model waveform dimensions differ from the dataset bundle.")
    return bundle

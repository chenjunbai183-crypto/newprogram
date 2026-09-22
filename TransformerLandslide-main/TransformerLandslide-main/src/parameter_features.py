"""Optional two-parameter assistance. The original Transformer is untouched."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .preparedata import readTransformerData
from .transformermodel import TransformerLandslide

PARAMETER_NAMES = ("friction_angle_rad", "cohesion_per_thickness_kpa_per_m")
PARAMETER_UNITS = ("rad", "kPa/m")


def validated_ids(values):
    values = np.asarray(values)
    if values.ndim != 1 or values.dtype.kind not in "USiu":
        raise ValueError("sample_ids must be a 1-D non-pickled string or integer array.")
    ids = np.array([value.decode("utf-8") if isinstance(value, bytes) else str(value)
                    for value in values], dtype=str)
    if any(not value.strip() for value in ids) or len(set(ids)) != len(ids):
        raise ValueError("Sample IDs must be unique and nonempty.")
    return ids


class ParameterAugmentedTransformer(TransformerLandslide):
    """Composite predictor with feature fusion AFTER waveform-only attention.

    Encoders receive waveforms only. Original static features plus frozen phi
    and c/t enter the static MLP; its features concatenate with pooled waveform
    features immediately before the final MLP/classifier. The class name refers
    to the complete predictor, not to the attention encoder alone.
    """
    model_type = "parameter_transformer"

    def __init__(self, modelparam):
        if not modelparam.get("includeconst", False):
            raise ValueError("Parameter assistance requires includeconst=true.")
        if int(modelparam["infeatures"]) < 3:
            raise ValueError("infeatures must include static features plus exactly two physical inputs.")
        super().__init__(modelparam)
        self.base_infeatures = int(self.modelparam["infeatures"]) - 2
        mean = torch.as_tensor(self.modelparam.get("geotechnical_mean", [0., 0.]), dtype=torch.float32)
        scale = torch.as_tensor(self.modelparam.get("geotechnical_scale", [1., 1.]), dtype=torch.float32)
        if mean.shape != (2,) or scale.shape != (2,) or not torch.isfinite(mean).all() or not torch.isfinite(scale).all() or not (scale > 0).all():
            raise ValueError("Invalid geotechnical normalization state.")
        self.register_buffer("geotechnical_mean", mean)
        self.register_buffer("geotechnical_scale", scale)

    def fit_parameter_scaler(self, training_parameters):
        values = np.asarray(training_parameters, dtype=np.float32)
        if values.ndim != 2 or values.shape[1] != 2 or not len(values) or not np.isfinite(values).all():
            raise ValueError("Scaler requires nonempty finite [N,2] training parameters.")
        mean, scale = values.mean(0), values.std(0)
        scale = np.where(scale > 1e-6, scale, 1.0)
        self.geotechnical_mean.copy_(torch.from_numpy(mean).to(self.geotechnical_mean))
        self.geotechnical_scale.copy_(torch.from_numpy(scale).to(self.geotechnical_scale))
        self.modelparam.update(geotechnical_mean=mean.tolist(), geotechnical_scale=scale.tolist())

    def forward(self, waveform, covariates=None, parameters=None):
        if isinstance(waveform, (list, tuple)):
            if len(waveform) != 3 or covariates is not None or parameters is not None:
                raise ValueError("Expected [waveform, covariates, two_parameters].")
            waveform, covariates, parameters = waveform
        if covariates is None or covariates.ndim != 2 or covariates.shape != (len(waveform), self.base_infeatures):
            raise ValueError(f"Static features must have shape [N,{self.base_infeatures}].")
        if parameters is None or parameters.shape != (len(waveform), 2):
            raise ValueError("Physical inputs must be [N,2]: phi_rad then cohesion_per_thickness.")
        if not torch.isfinite(parameters).all() or not ((parameters[:, 0] >= 0) & (parameters[:, 0] < np.pi / 2)).all() or not (parameters[:, 1] >= 0).all():
            raise ValueError("Physical inputs require 0<=phi<pi/2 radians and c/t>=0 kPa/m.")
        # The base forward sends this tensor only through const_tower/const_output.
        # Encoders still see waveform alone; self.mlp receives the fused features.
        # Explicit stop-gradient prevents final-loss gradients reaching the inverter.
        normalized = (parameters.detach() - self.geotechnical_mean) / self.geotechnical_scale
        return super().forward(waveform, torch.cat((covariates, normalized), dim=1))


class ParameterAugmentedData(readTransformerData):
    """Read separately exported parameters, matching IDs rather than assuming row order."""
    def _covariates(self):
        result = super()._covariates()
        self.original_row_count = len(result)
        return result

    def _path(self, key):
        if not self.dataparam.get(key):
            raise ValueError(f"Parameter assistance requires dataprepinargs.{key}.")
        path = Path(self.dataparam[key])
        return path if path.is_absolute() else self.base_dir / path

    def preparedata(self):
        super().preparedata()
        ids = validated_ids(np.load(self._path("sample_ids"), allow_pickle=False))
        if len(ids) != self.original_row_count:
            raise ValueError("sample_ids.npy must match the original waveform/covariate row count.")
        path = self._path("geotechnical")
        with np.load(path, allow_pickle=False) as archive:
            expected = {"sample_ids", "parameters", "feature_names", "feature_units", "metadata_json"}
            if not expected.issubset(archive.files):
                raise ValueError("Incomplete physical-parameter archive.")
            if tuple(archive["feature_names"].tolist()) != PARAMETER_NAMES or tuple(archive["feature_units"].tolist()) != PARAMETER_UNITS:
                raise ValueError("Wrong physical parameter order or units; expected phi in radians, c/t in kPa/m.")
            parameter_ids = validated_ids(archive["sample_ids"])
            values = np.asarray(archive["parameters"], dtype=np.float32)
            metadata = json.loads(str(archive["metadata_json"].item()))
        if values.shape != (len(parameter_ids), 2) or not np.isfinite(values).all():
            raise ValueError("Physical parameter values must be finite [N,2] arrays.")
        if np.any((values[:, 0] < 0) | (values[:, 0] >= np.pi / 2)) or np.any(values[:, 1] < 0):
            raise ValueError("Invalid friction angle or cohesion per unit thickness.")
        if metadata.get("format") != "mlp-pinn-parameters-v1" or metadata.get("generator_frozen") is not True:
            raise ValueError("Parameters must come from a frozen, documented inverse generator.")
        if not isinstance(metadata.get("generator_sha256"), str) or len(metadata["generator_sha256"]) != 64:
            raise ValueError("Missing inverse-generator fingerprint.")
        self.geotechnical_metadata = metadata
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        self.geotechnical_archive_sha256 = digest.hexdigest()
        positions = {value: index for index, value in enumerate(parameter_ids)}

        def select(rows):
            requested = ids[rows]
            missing = [value for value in requested if value not in positions]
            if missing:
                raise ValueError(f"No inverted parameters for sample IDs: {missing[:5]}")
            return values[[positions[value] for value in requested]].copy(), requested

        self.sample_ids = ids[self.indices]
        self.sample_ids_sha256 = hashlib.sha256(
            json.dumps(self.sample_ids.tolist(), ensure_ascii=True).encode("utf-8")
        ).hexdigest()
        if self.dataparam.get("inference", False):
            self.Xg, self.sample_ids = select(self.indices)
        else:
            self.Xg_train, self.sample_ids_train = select(self.train_indices)
            self.Xg_test, self.sample_ids_test = select(self.test_indices)
        return self


def validate_inverse_training_scope(dataset, trainparam):
    """Neither PINN fitting nor its model selection may inspect outer val/test labels."""
    split_at = int(len(dataset.Y_train) * (1 - float(trainparam.get("valsplit", 0.3))))
    if split_at < 1:
        raise ValueError("No Transformer optimization samples remain.")
    provenance = dataset.geotechnical_metadata.get("provenance", {})
    if provenance.get("scope") != "explicit_ids":
        raise ValueError("Inverse training IDs are unverified. Recalibrate on the Transformer training partition before a held-out comparison.")
    fit = provenance.get("fit_sample_ids")
    selection = provenance.get("selection_sample_ids")
    if not isinstance(fit, list) or not isinstance(selection, list) or not fit or not selection:
        raise ValueError("Missing inverse fit/selection IDs.")
    fit, selection = validated_ids(np.array(fit)), validated_ids(np.array(selection))
    if set(fit) & set(selection):
        raise ValueError("Inverse fit and selection IDs overlap.")
    allowed = set(dataset.sample_ids_train[:split_at])
    if not (set(fit) | set(selection)).issubset(allowed):
        raise ValueError("Data leakage: inverse fitting/model selection used Transformer validation or test IDs.")
    return split_at


def validate_parameter_source(dataset, checkpoint_metadata, split):
    expected = checkpoint_metadata.get("geotechnical")
    if expected is None:
        raise ValueError("Checkpoint lacks its inverse-generator provenance.")
    if expected["generator_sha256"] != dataset.geotechnical_metadata["generator_sha256"]:
        raise ValueError("The inverse generator differs from the one used to train this Transformer.")
    if split == "test" and expected["archive_sha256"] != dataset.geotechnical_archive_sha256:
        raise ValueError("Held-out parameter archive changed; use the training archive for test evaluation.")
    if split == "test" and expected.get("sample_ids_sha256") != dataset.sample_ids_sha256:
        raise ValueError("Held-out sample IDs or their row order changed since training.")

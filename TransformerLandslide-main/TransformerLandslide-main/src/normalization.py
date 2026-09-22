"""Opt-in, source-fitted numeric scaling inside the static model branch."""
import numpy as np
import torch
from torch import nn

STATIC_NAMES = ("Est_m", "Nrt_m", "HC_m", "VC_m", "Slp_m", "Prc_m",
                "NDVI_m", "PGA_Usgs", "Sand_m", "Silt_m", "Clay_m", "Bdod_m")
IQR_NORMAL = 1.3489795003921634


def robust_statistics(values):
    """Median and normal-consistent IQR, with std/constant-column fallbacks.

    Matches mlp_pinn.data's independent-package implementation. No labels or
    target statistics are accepted; the caller must pass optimization rows.
    """
    x = np.asarray(values, dtype=np.float64)
    if x.ndim != 2 or not len(x) or x.shape[1] != 12 or not np.isfinite(x).all():
        raise ValueError("Static scaling requires finite nonempty [N,12] training inputs.")
    center = np.median(x, axis=0)
    q25, q75 = np.quantile(x, [.25, .75], axis=0)
    scale = (q75 - q25) / IQR_NORMAL
    tolerance = np.finfo(np.float64).eps * np.maximum(1., np.max(np.abs(x), axis=0)) * 32
    fallback = scale <= tolerance
    scale = np.where(fallback, x.std(axis=0, ddof=0), scale)
    constant = scale <= tolerance
    scale = np.where(constant, 1., scale)
    return center.astype(np.float32), scale.astype(np.float32), fallback, constant


class StaticInputScaler(nn.Module):
    """Transform only the 12 raw covariates; leave appended phi/c/t untouched."""
    def __init__(self, state):
        super().__init__()
        if state.get("mode") != "robust_asinh" or tuple(state.get("feature_names", STATIC_NAMES)) != STATIC_NAMES:
            raise ValueError("Expected robust_asinh and the dataset's ordered 12 numeric fields.")
        self.fit_rows = int(state.get("fit_rows", 0))
        self.fitted = "center" in state and "scale" in state
        if ("center" in state) != ("scale" in state):
            raise ValueError("Both source scaler center and scale are required.")
        center = torch.tensor(state.get("center", [0.] * 12), dtype=torch.float32)
        scale = torch.tensor(state.get("scale", [1.] * 12), dtype=torch.float32)
        if center.shape != (12,) or scale.shape != (12,) or not torch.isfinite(center).all() or not torch.isfinite(scale).all() or not (scale > 0).all():
            raise ValueError("Invalid source static scaler state.")
        self.register_buffer("center", center)
        self.register_buffer("scale", scale)
        self.std_fallback_columns = list(state.get("std_fallback_columns", []))
        self.constant_columns = list(state.get("constant_columns", []))

    def fit(self, values):
        center, scale, fallback, constant = robust_statistics(values)
        self.center.copy_(torch.as_tensor(center, device=self.center.device))
        self.scale.copy_(torch.as_tensor(scale, device=self.scale.device))
        self.fit_rows, self.fitted = len(values), True
        self.std_fallback_columns = [STATIC_NAMES[i] for i in np.flatnonzero(fallback)]
        self.constant_columns = [STATIC_NAMES[i] for i in np.flatnonzero(constant)]
        return self.config()

    def config(self):
        if not self.fitted:
            raise ValueError("Fit static preprocessing on source optimization rows first.")
        return {"mode": "robust_asinh", "feature_names": list(STATIC_NAMES),
                "center": self.center.detach().cpu().tolist(), "scale": self.scale.detach().cpu().tolist(),
                "fit_rows": self.fit_rows, "fit_scope": "source_optimization_only",
                "std_fallback_columns": self.std_fallback_columns, "constant_columns": self.constant_columns}

    def forward(self, values):
        if not self.fitted:
            raise ValueError("Fit static preprocessing on source optimization rows first.")
        if values.ndim != 2 or values.shape[1] not in (12, 14):
            raise ValueError("Static preprocessing expects 12 raw fields plus optionally 2 normalized parameters.")
        numeric = torch.asinh((values[:, :12] - self.center) / self.scale)
        return torch.cat((numeric, values[:, 12:]), dim=1) if values.shape[1] == 14 else numeric

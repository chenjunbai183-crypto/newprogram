"""Distribution checks for parameter inversion, separate from classifier scores."""
import math

import numpy as np


class DegenerateInversionError(RuntimeError):
    """Finite outputs have failed to learn distinct physical parameters."""


def parameter_health(parameters, model, min_std=(1e-6, 1e-5)):
    values = np.asarray(parameters, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 2 or not len(values):
        raise ValueError("Parameter health requires nonempty [N,2] values.")
    thresholds = np.asarray(min_std, dtype=np.float64)
    if thresholds.shape != (2,) or not np.isfinite(thresholds).all() or (thresholds < 0).any():
        raise ValueError("min_std must contain two finite nonnegative physical-unit thresholds.")
    if not np.isfinite(values).all():
        raise FloatingPointError("Inverter produced nonfinite parameters.")
    if (values[:, 0] < 0).any() or (values[:, 0] >= math.pi / 2).any() or (values[:, 1] < 0).any():
        raise FloatingPointError("Inverter produced parameters outside rad/kPa-per-m physical domains.")
    smooth = model.output_parameterization != "legacy"
    lower, upper = (model.phi_min_rad, model.phi_max_rad) if smooth else (.5, 1.)
    if (values[:, 0] < lower).any() or (values[:, 0] > upper).any():
        raise FloatingPointError("Friction angle is outside the configured parameterization.")
    columns = []
    for index, name in enumerate(("phi_rad", "cohesion_per_thickness_kpa_per_m")):
        x = values[:, index]
        q = np.quantile(x, [.01, .25, .5, .75, .99])
        columns.append({"name": name, "min": float(x.min()), "max": float(x.max()),
                        "mean": float(x.mean()), "std_ddof0": float(x.std()),
                        "p01": float(q[0]), "p25": float(q[1]), "median": float(q[2]),
                        "p75": float(q[3]), "p99": float(q[4]),
                        "constant_or_near_constant": bool(len(x) > 1 and x.std() <= thresholds[index])})
    width = upper - lower
    boundary = {"phi_near_lower_fraction": float(np.mean(values[:, 0] <= lower + width * 1e-4)),
                "phi_near_upper_fraction": float(np.mean(values[:, 0] >= upper - width * 1e-4)),
                "cohesion_near_zero_fraction": float(np.mean(values[:, 1] <= 1e-6))}
    warnings = [f"{key} exceeds 0.99" for key, fraction in boundary.items() if fraction > .99]
    return {"rows": len(values), "output_parameterization": model.output_parameterization,
            "columns": columns, "min_std": thresholds.tolist(), "boundary": boundary,
            "degenerate": any(column["constant_or_near_constant"] for column in columns),
            "warnings": warnings}


def require_healthy(health, context):
    if health["degenerate"]:
        names = [c["name"] for c in health["columns"] if c["constant_or_near_constant"]]
        raise DegenerateInversionError(f"{context}: constant or near-constant inverse outputs: {names}")

"""Pre-call gain features for the original 12-static + 2-parameter LN student."""
import numpy as np

from .computation_gain import CHEAP_FEATURE_NAMES, cheap_features, plan_calls


PARAMETER_GAIN_FEATURE_NAMES = (
    CHEAP_FEATURE_NAMES[:12] + ("normalized_phi_rad", "normalized_c_over_t_kpa_per_m")
    + tuple(name.replace("source_abs_z", "student_reference_abs_z")
            for name in CHEAP_FEATURE_NAMES[12:]))


def parameter_gain_features(static, physical_parameters, student, xy, groups,
                            station_distance_km, reference_center, reference_scale,
                            physical_center, physical_scale, neighbors=16):
    """Only inputs available after the static student's ordinary inference.

    Reuse that student's frozen training-only scalers. The physical parameters
    are its two existing inputs, never inferred from expert predictions.
    """
    physical = np.asarray(physical_parameters, dtype=float)
    center, scale = np.asarray(physical_center), np.asarray(physical_scale)
    if (physical.shape != (len(student), 2) or center.shape != (2,) or scale.shape != (2,)
            or not np.isfinite(physical).all() or not np.isfinite(center).all()
            or not np.isfinite(scale).all() or (scale <= 0).any()):
        raise ValueError("Expected two finite physical parameters and frozen physical scaling.")
    base = cheap_features(static, student, xy, groups, station_distance_km,
                          reference_center, reference_scale, neighbors)
    return np.column_stack((base[:, :12], (physical-center)/scale, base[:, 12:]))


def mean_gain_plan(model, features, groups, cost_profile, minimum_gain=.01):
    """Predict conditional mean Brier gain before any selected expert call.

    A row must exceed minimum_gain, and its group's surplus must cover the
    once-per-cold-bank encoding cost. There is no quota or uncertainty guard.
    """
    if not np.isfinite(minimum_gain) or minimum_gain < 0:
        raise ValueError("minimum_gain must be finite and nonnegative.")
    row_ms = float(cost_profile["row_ms"])
    if not np.isfinite(row_ms) or row_ms <= 0:
        raise ValueError("Positive finite profiled row cost required.")
    gains = model.predict(features)
    plan = plan_calls(gains, groups, row_ms, cost_profile["setup_ms"],
                      cost_weight=minimum_gain/row_ms)
    return gains, plan

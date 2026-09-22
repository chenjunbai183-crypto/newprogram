"""Post-freeze scoring and explicitly nondeployable oracle diagnostics."""
import numpy as np

from .computation_gain import observed_gain, point_loss
from .cross_event import metric_record


def quality(labels, probabilities):
    labels = np.asarray(labels, dtype=np.float64)
    record = metric_record(labels, probabilities, .5)
    record["brier"] = float(point_loss(labels, probabilities).mean())
    reasons = []
    if record["auc"] is None:
        reasons.append("auc: only one observed class")
    if record["ap"] is None:
        reasons.append("ap: no positive labels (repository convention)")
    if record["fpr"] is None:
        reasons.append("fpr: no negative labels")
    record["undefined_metric_reasons"] = "; ".join(reasons)
    record["zero_division_convention"] = "precision/recall/f1 use original zero_division=0"
    return record


def gain_masses(gain, mask):
    n, count = len(gain), int(np.count_nonzero(mask))
    return dict(positive_gain_mass=float(np.maximum(gain[mask], 0).sum() / n),
                harm_mass=float(np.maximum(-gain[mask], 0).sum() / n),
                harmful_fraction=float((gain[mask] < 0).mean()) if count else None)


def score_output(labels, student, offline_expert, output):
    # Use actually executed values at called rows, including CPU rounding.
    expert = np.asarray(offline_expert, dtype=float).copy()
    expert[output.called] = output.expert[output.called]
    gain = observed_gain(labels, student, expert)
    called, accepted = output.called, output.accepted
    record = quality(labels, output.final)
    conditional_reasons = []
    if not called.any():
        conditional_reasons.append("No calls; post rejection/harmful call fractions undefined")
    if not accepted.any():
        conditional_reasons.append("No adoptions; harmful adoption fraction undefined")
    record.update(n_samples=len(labels), called_n=int(called.sum()), accepted_n=int(accepted.sum()),
                  call_rate=float(called.mean()), adoption_rate=float(accepted.mean()),
                  post_rejection_rate=float((called & ~accepted).sum() / called.sum()) if called.any() else None,
                  conditional_rate_reason="; ".join(conditional_reasons),
                  uses_test_labels=False, deployable=True)
    for prefix, mask in (("called", called), ("accepted", accepted)):
        record.update({prefix + "_" + k: v for k, v in gain_masses(gain, mask).items()})
    rejected = called & ~accepted
    record.update(recovered_harm=float(np.maximum(-gain[rejected], 0).sum() / len(gain)),
                  forgone_positive_gain=float(np.maximum(gain[rejected], 0).sum() / len(gain)),
                  student_brier=float(point_loss(labels, student).mean()))
    direct = np.where(called, expert, student)
    oracle_mask = called & (gain > 0)
    oracle = np.where(oracle_mask, expert, student)
    diagnostic = quality(labels, oracle)
    diagnostic.update(uses_test_labels=True, deployable=False, called_n=int(called.sum()),
                      accepted_n=int(oracle_mask.sum()), call_rate=float(called.mean()),
                      adoption_rate=float(oracle_mask.mean()),
                      direct_brier=float(point_loss(labels, direct).mean()),
                      recoverable_called_harm=record["called_harm_mass"])
    return record, diagnostic, gain


def protection_metrics(labels, student, output, gain, predicted_harm, regions, folds, budget, tolerance):
    records = []
    # Budgets are checked per actual deployment batch/fold, never by pooling folds.
    for fold in np.unique(folds):
        for region in np.unique(regions[folds == fold]):
            rows = (regions == region) & (folds == fold)
            count = int(rows.sum())
            called, accepted = rows & output.called, rows & output.accepted
            predicted = float(predicted_harm[called].sum() / count)
            actual_called = float(np.maximum(-gain[called], 0).sum() / count)
            actual_accepted = float(np.maximum(-gain[accepted], 0).sum() / count)
            records.append(dict(fold_id=int(fold), protection_region_id=str(region), n_region=count,
                epsilon=budget, predicted_called_harm=predicted,
                predicted_accepted_harm=float(predicted_harm[accepted].sum() / count),
                actual_called_harm=actual_called, actual_accepted_harm=actual_accepted,
                predicted_budget_satisfied=bool(budget is None or predicted <= budget + tolerance),
                actual_called_budget_exceeded=bool(budget is not None and actual_called > budget + tolerance),
                actual_accepted_budget_exceeded=bool(budget is not None and actual_accepted > budget + tolerance),
                called_n=int(called.sum()), accepted_n=int(accepted.sum()),
                student_brier=float(point_loss(labels[rows], student[rows]).mean()),
                final_brier=float(point_loss(labels[rows], output.final[rows]).mean()),
                final_auc=quality(labels[rows], output.final[rows])["auc"],
                final_ap=quality(labels[rows], output.final[rows])["ap"],
                undefined_metric_reasons=quality(labels[rows], output.final[rows])["undefined_metric_reasons"]))
    return records

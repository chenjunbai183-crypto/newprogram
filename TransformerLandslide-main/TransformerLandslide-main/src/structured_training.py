"""Offline spatial nesting for the structured router; no base-model training."""
from pathlib import Path
import shutil

import joblib
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor

from .computation_gain import buffered_folds
from .cross_event import write_json
from .harm_data import equal, read_npz, training_pairs
from .parameter_gain import mean_gain_plan


def crossfit_prior(features, gain, blocks, xy, source_positions, folder, forest_settings, splits=3):
    """Every policy-training prior excludes its own target and spatial buffer."""
    folder = Path(folder)
    folder.mkdir(parents=True)
    output = np.full(len(gain), np.nan)
    counts = []
    for fold, (train, test) in enumerate(buffered_folds(blocks, xy, splits, 1000., 10000.)):
        model = ExtraTreesRegressor(**forest_settings).fit(features[train], gain[train])
        output[test] = model.predict(features[test])
        np.savez_compressed(folder / f"fold_{fold}.npz", fit_positions=source_positions[train],
                            predict_positions=source_positions[test])
        counts.append(dict(fold=fold, fit_n=len(train), predict_n=len(test)))
    if not np.isfinite(output).all():
        raise ValueError("Spatial gain cross-fitting did not cover every policy-training row.")
    return output, counts


def prepare_fold(data, fold, folder, config):
    folder = Path(folder)
    folder.mkdir(parents=True)
    train, y, e, gain, _ = training_pairs(data, fold)
    test, buffer = data.splits[fold][1:]
    blocks, xy = data.batch.protection_region_ids[train], data.xy[train]
    inner_fit, inner_validation = next(buffered_folds(blocks, xy, 3, 1000., 10000.))
    inner_buffer = np.setdiff1d(np.arange(len(train)), np.union1d(inner_fit, inner_validation))
    split = dict(train_positions=train, test_positions=test, buffer_positions=buffer,
                 inner_fit_positions=train[inner_fit], inner_validation_positions=train[inner_validation],
                 inner_buffer_positions=train[inner_buffer])
    np.savez_compressed(folder / "split.npz", **split)
    base = data.baseline_folder / f"fold_{fold}"
    source = base / "gain_mean.joblib"
    gain_model = joblib.load(source)
    mu, plan = mean_gain_plan(gain_model, data.batch.features[test], data.batch.shared_group_ids[test],
                             data.profile, config["minimum_brier_gain"])
    original = read_npz(base / "pre_call_plan.npz")
    equal(mu, original["gains"], "original mean gains")
    equal(plan.rows, original["selected_local_positions"], "original mean calls")
    shutil.copyfile(source, folder / "gain_mean.joblib")
    forest = config["gain_model"]
    inner_gain = ExtraTreesRegressor(**forest).fit(data.batch.features[train[inner_fit]], gain[inner_fit])
    joblib.dump(inner_gain, folder / "inner_gain.joblib")
    mu_validation = inner_gain.predict(data.batch.features[train[inner_validation]])
    mu_inner, audit_inner = crossfit_prior(data.batch.features[train[inner_fit]], gain[inner_fit],
        blocks[inner_fit], xy[inner_fit], train[inner_fit], folder / "inner_prior_splits", forest)
    mu_train, audit_outer = crossfit_prior(data.batch.features[train], gain, blocks, xy, train,
                                         folder / "refit_prior_splits", forest)
    np.savez_compressed(folder / "offline_training.npz", source_positions=train,
        sample_ids=data.batch.sample_ids[train], labels=y, expert=e, student=data.batch.student[train],
        mean_gain_oof=mu_train, inner_fit_local=inner_fit, inner_validation_local=inner_validation,
        inner_prior_oof=mu_inner, inner_validation_prior=mu_validation)
    write_json(folder / "training_audit.json", dict(train_n=len(train), evaluation_n=len(test),
        buffer_n=len(buffer), inner_fit_n=len(inner_fit), inner_validation_n=len(inner_validation),
        inner_buffer_n=len(inner_buffer), prior_crossfit_inner=audit_inner, prior_crossfit_refit=audit_outer,
        gain_baseline_reused_exact=True, gain_model_for_inner_validation="fit only inner training rows",
        policy_training_prior="three spatial folds with 1km buffer, excludes own target",
        base_model_updates=0, harm_model_fitted=False, post_model_fitted=False,
        threshold_and_epoch_selection="inner spatial validation only", outer_label_selection=False))
    return dict(gain_model=gain_model, mean_gain=mu, mean_rows=plan.rows,
        train=(data.batch.take(train), mu_train, y, e),
        inner_train=(data.batch.take(train[inner_fit]), mu_inner, y[inner_fit], e[inner_fit]),
        inner_validation=(data.batch.take(train[inner_validation]), mu_validation, y[inner_validation], e[inner_validation]))

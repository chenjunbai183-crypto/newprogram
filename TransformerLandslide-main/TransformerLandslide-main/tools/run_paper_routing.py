"""E3/E4/E5: freeze all query sets, cross-fit/calibrate, then freeze call plans.

No final labels or final expert probabilities are opened by this program.
Already frozen base predictions support retrospective development profiling;
real timing is measured separately by the live executor.
"""
import argparse
from pathlib import Path
import sys
import time
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import joblib
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from threadpoolctl import threadpool_limits
from src.calibrated_mean_routing import choose_operating_point
from src.computation_gain import buffered_folds, observed_gain
from src.one_shot_gain import select_profile
from src.paper_deferral import MildLinear
from src.paper_experiments import (ALPHAS, BUDGETS, CALIBRATED, EVENTS, OUTPUT, SEEDS,
    SPLITS, SharedCost, archive, get_unit, kcenter_profile, now, plan_scores, quality, read, sha, write)

METHODS = ("random", "spatial_random", "representative_shared", "kcenter",
           "representation_only", "state_spatial", "no_shared_optimization")
CURVE_ALPHAS = (*ALPHAS, 8., 16., 32., 64.)


def trial_path(split, event, method, budget, seed):
    return OUTPUT / "profiling" / f"split_{split}" / event / method / f"b{round(budget*100):03d}" / f"s{seed}"


def candidate_record(alpha, called, cost, d, q):
    p = np.where(called[q], d["pool_expert"][q], d["pool_student"][q])
    return dict(id=f"alpha_{alpha:g}", kind="router", alpha=float(alpha),
                proxy_ms=cost, **quality(d["pool_y"][q], p))


def calibrate(scores, d, q, planner="shared", minimum=.01):
    candidates = []
    for alpha in ALPHAS:
        called, cost = plan_scores(scores, d["pool"]["groups"], d["profile"], alpha, planner, minimum)
        candidates.append(candidate_record(alpha, called, cost, d, q))
    candidates.append(dict(id="student", kind="student", alpha=None, proxy_ms=0.,
                           **quality(d["pool_y"][q], d["pool_student"][q])))
    choice = choose_operating_point(candidates)
    return candidates, next(c for c in candidates if c["id"] == choice["chosen_id"])


def freeze_queries(split, event, d):
    pool = d["pool"]
    cost = SharedCost(d["profile"]["row_ms"], d["profile"]["setup_ms"])
    full_cost = cost.total(np.arange(len(pool["features"])), pool["groups"])
    specs = [(m, b, s) for m in METHODS for b in BUDGETS[:-1] for s in SEEDS]
    specs.append(("full", 1., 420))
    for method, budget, seed in specs:
        dest = trial_path(split, event, method, budget, seed)
        if (dest / "query_receipt.json").exists():
            continue
        dest.mkdir(parents=True, exist_ok=True)
        start = time.perf_counter()
        old = d["final_dir"] / "trials" / method / f"b{round(budget*100):03d}" / f"s{seed}"
        if (old / "query.npz").exists():
            source = archive(old / "query.npz")
            q = source["positions"]
            np.testing.assert_array_equal(source["row_indices"], pool["row_indices"][q])
            audit = dict(reused_query=str(old/"query.npz"), source_sha256=sha(old/"query.npz"), target_access=False)
        elif method == "kcenter":
            q, audit = kcenter_profile(pool["features"], pool["groups"], cost, budget*full_cost, seed)
        else:
            selection = select_profile(pool["features"], pool["groups"], pool["blocks"], cost,
                                       budget*full_cost, seed, method, d["selection"])
            q, audit = selection.rows, selection.audit
        elapsed = (time.perf_counter()-start)*1000
        assert cost.total(q, pool["groups"]) <= budget*full_cost+1e-8
        np.savez_compressed(dest/"query.npz", positions=q, row_indices=pool["row_indices"][q])
        write(dest/"query_receipt.json", dict(event=event, split=split, method=method, budget=budget,
            seed=seed, queried_n=len(q), actual_profile_fraction=cost.total(q, pool["groups"])/full_cost,
            full_profile_proxy_ms=full_cost, profile_proxy_ms=cost.total(q, pool["groups"]),
            selection_wall_ms=elapsed, selection_timing_is_replay="reused_query" in audit,
            queried_groups=np.unique(pool["groups"][q]).tolist(), queried_blocks=len(np.unique(pool["blocks"][q])),
            frozen_utc=now(), query_sha256=sha(dest/"query.npz"), audit=audit))
    write(OUTPUT/"profiling"/f"split_{split}"/event/"query_freeze.json",
          dict(created_utc=now(), all_queries_frozen_before_new_gain_fits=True,
               final_labels_accessed=False, count=len(specs)))
    return specs


def profiling_unit(split, event):
    d = get_unit(split, event, load_expert_answers=False)
    specs = freeze_queries(split, event, d)
    d = get_unit(split, event)
    pool, test = d["pool"], d["test"]
    x, xt = pool["features"], test["features"]
    folds = list(buffered_folds(pool["blocks"], pool["xy"], 4, 1000., 10000.))
    for number, (method, budget, seed) in enumerate(specs):
        dest = trial_path(split, event, method, budget, seed)
        if (dest/"receipt.json").exists():
            continue
        q = archive(dest/"query.npz")["positions"]
        gain = observed_gain(d["pool_y"][q], d["pool_student"][q], d["pool_expert"][q])
        np.savez_compressed(dest/"queried_answers.npz", positions=q, gains=gain,
                            student=d["pool_student"][q], expert=d["pool_expert"][q], labels=d["pool_y"][q])
        reuse = CALIBRATED/f"split_{split}"/event/method/f"b{round(budget*100):03d}"/f"s{seed}"/"features25"
        started = time.perf_counter()
        feasible = len(q) >= 8 and len(np.unique(d["pool_y"][q])) == 2
        feasible &= all(np.isin(q, tr).sum() >= 8 for tr, _ in folds)
        if not feasible:
            scores, oof = np.zeros(len(xt)), np.zeros(len(x))
            candidates = []
            chosen = dict(id="student", kind="student", alpha=None, proxy_ms=0.)
            fit_ms, cal_ms, reused = 0., 0., False
        elif (reuse/"calibration.json").exists():
            np.testing.assert_array_equal(q, archive(reuse.parent/"query.npz")["positions"])
            model = joblib.load(reuse/"gain_mean.joblib")
            oof = archive(reuse/"spatial_oof.npz")["gains"]
            cal = read(reuse/"calibration.json")
            candidates, chosen = cal["candidates"], cal["selected"]
            scores = model.predict(xt)
            joblib.dump(model, dest/"gain_model.joblib")
            fit_ms, cal_ms, reused = 0., cal["calibration_ms"], True
        else:
            oof = np.full(len(x), np.nan)
            for tr, va in folds:
                mask = np.isin(q, tr)
                model = ExtraTreesRegressor(**d["config"]["gain_model"]).fit(x[q[mask]], gain[mask])
                oof[va] = model.predict(x[va])
            assert np.isfinite(oof).all()
            candidates, chosen = calibrate(oof, d, q)
            cal_ms = (time.perf_counter()-started)*1000
            started = time.perf_counter()
            model = ExtraTreesRegressor(**d["config"]["gain_model"]).fit(x[q], gain)
            scores = model.predict(xt)
            fit_ms, reused = (time.perf_counter()-started)*1000, False
            joblib.dump(model, dest/"gain_model.joblib")
        if chosen["kind"] == "student":
            called, expense = np.zeros(len(xt), bool), 0.
        else:
            called, expense = plan_scores(scores, test["groups"], d["profile"], chosen["alpha"])
        np.savez_compressed(dest/"pre_call_plan.npz", row_indices=test["row_indices"], scores=scores, called=called)
        np.savez_compressed(dest/"spatial_oof.npz", scores=oof)
        write(dest/"calibration.json", dict(candidates=candidates, selected=chosen, calibration_ms=cal_ms,
              quality_scope="only original Q, unweighted; all cheap DG rows used for map cost",
              extra_expert_queries=0, final_labels_accessed=False))
        receipt = read(dest/"query_receipt.json")
        receipt.update(fit_ms=fit_ms, calibration_ms=cal_ms, reused_fitted_router=reused,
            reused_from=str(reuse) if reused else None, alpha=chosen["alpha"], policy_kind=chosen["kind"],
            called_n=int(called.sum()), call_rate=float(called.mean()), deployment_proxy_ms=expense,
            opened_groups=np.unique(test["groups"][called]).tolist(), plan_sha256=sha(dest/"pre_call_plan.npz"),
            status="ready" if feasible else "cheap_fallback_insufficient_queried_spatial_training",
            final_labels_accessed=False, final_expert_answers_accessed=False)
        write(dest/"receipt.json", receipt)
        if (number+1)%12 == 0 or method == "full":
            print(f"PROFILE FROZEN {split} {event}: {number+1}/{len(specs)}", flush=True)


def route_unit(split, event):
    d = get_unit(split, event)
    folder = OUTPUT/"routing"/f"split_{split}"/event
    if (folder/"receipt.json").exists():
        return
    folder.mkdir(parents=True, exist_ok=True)
    pool, test = d["pool"], d["test"]
    x, xt = pool["features"], test["features"]
    q = np.arange(len(x))
    full = trial_path(split, event, "full", 1., 420)
    full_oof = archive(full/"spatial_oof.npz")["scores"]
    full_scores = archive(full/"pre_call_plan.npz")["scores"]
    folds = list(buffered_folds(pool["blocks"], pool["xy"], 4, 1000., 10000.))
    own_loss = (d["pool_y"]-d["pool_student"])**2
    oof = np.full(len(x), np.nan)
    for tr, va in folds:
        reg = ExtraTreesRegressor(**d["config"]["gain_model"]).fit(x[tr], own_loss[tr])
        oof[va] = reg.predict(x[va])
    reg = ExtraTreesRegressor(**d["config"]["gain_model"]).fit(x, own_loss)
    joblib.dump(reg, folder/"error_model.joblib")
    definitions = [("SCGR-Full", full_oof, full_scores, "shared", .01, 420),
                   ("Independent-cost", full_oof, full_scores, "independent", .01, 420),
                   ("Error-routing", oof, reg.predict(xt), "shared", 0., 420),
                   ("Uncertainty-routing", d["pool_student"]*(1-d["pool_student"]),
                    test["student"]*(1-test["student"]), "shared", 0., 420)]
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        definitions.append(("Random-routing", rng.random(len(x))*.25, rng.random(len(xt))*.25, "shared", 0., seed))
    records = []
    for name, dev_scores, scores, planner, minimum, seed in definitions:
        dest = folder/name/f"s{seed}"
        dest.mkdir(parents=True, exist_ok=True)
        candidates, selected = calibrate(dev_scores, d, q, planner, minimum)
        curves = {}
        for alpha in CURVE_ALPHAS:
            called, cost = plan_scores(scores, test["groups"], d["profile"], alpha, planner, minimum)
            curves[f"alpha_{alpha:g}"] = called
        curves["student"] = np.zeros(len(xt), bool)
        curves["all"] = np.ones(len(xt), bool)
        np.savez_compressed(dest/"pre_call_plans.npz", row_indices=test["row_indices"], scores=scores, **curves)
        np.savez_compressed(dest/"development_scores.npz", row_indices=pool["row_indices"], scores=dev_scores)
        write(dest/"calibration.json", dict(candidates=candidates, selected=selected, planner=planner,
              minimum=minimum, final_labels_accessed=False))
        records.append(dict(method=name, seed=seed, path=str(dest), chosen=selected["id"],
                            plan_sha256=sha(dest/"pre_call_plans.npz")))
    # MILD is a separate published-method adaptation, not a system component.
    mfolder = folder/"MILD-linear-Brier"/"s420"
    mfolder.mkdir(parents=True, exist_ok=True)
    cost = SharedCost(d["profile"]["row_ms"], d["profile"]["setup_ms"])
    average = cost.total(q, pool["groups"])/len(q)
    expert_loss = (d["pool_y"]-d["pool_expert"])**2
    plans, candidates, training = {}, [], []
    for alpha in CURVE_ALPHAS:
        extra = alpha*.01/d["profile"]["row_ms"]*average
        options = []
        for margin_scale in (.5, 1., 2.):
            oof = np.empty(len(x))
            for tr, va in folds:
                model = MildLinear(margin_scale).fit(x[tr], own_loss[tr], expert_loss[tr], extra)
                oof[va] = model.predict(x[va])
            called = oof >= 0
            record = candidate_record(alpha, called, cost.total(np.flatnonzero(called), pool["groups"]), d, q)
            record["margin_scale"] = margin_scale
            options.append(record)
        opt = min(options, key=lambda r:(r["brier"], -r["auc"], r["margin_scale"]))
        model = MildLinear(opt["margin_scale"]).fit(x, own_loss, expert_loss, extra)
        joblib.dump(model, mfolder/f"alpha_{alpha:g}.joblib")
        plans[f"alpha_{alpha:g}"] = model.predict(xt) >= 0
        training.append(dict(alpha=alpha, options=options, selected=opt, solver=model.fit_status,
                             rho=model.rho.tolist(), average_development_row_cost=average))
        if alpha in ALPHAS:
            candidates.append(opt)
    plans["student"], plans["all"] = np.zeros(len(xt), bool), np.ones(len(xt), bool)
    candidates.append(dict(id="student", kind="student", alpha=None, proxy_ms=0.,
                           **quality(d["pool_y"], d["pool_student"])))
    chosen = choose_operating_point(candidates)["chosen_id"]
    np.savez_compressed(mfolder/"pre_call_plans.npz", row_indices=test["row_indices"], **plans)
    write(mfolder/"calibration.json", dict(candidates=candidates, selected=next(c for c in candidates if c["id"]==chosen),
          adaptation="linear binary MILD logistic; squared probability costs; average shared-map fee; data-dependent cube-root reward-mass margins, three scales; L2=.001",
          source="https://arxiv.org/html/2604.27723#S5.SS3", training=training, final_labels_accessed=False))
    records.append(dict(method="MILD-linear-Brier", seed=420, path=str(mfolder), chosen=chosen,
                        plan_sha256=sha(mfolder/"pre_call_plans.npz")))
    write(folder/"receipt.json", dict(event=event, split=split, records=records,
          frozen_utc=now(), final_labels_accessed=False, final_expert_answers_accessed=False))
    print(f"ROUTES FROZEN {split} {event}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("profiling", "routing", "all"), default="all")
    parser.add_argument("--split", type=int, choices=SPLITS)
    parser.add_argument("--event", choices=EVENTS)
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        for split in ([args.split] if args.split else SPLITS):
            for event in ([args.event] if args.event else EVENTS):
                if args.stage in ("profiling", "all"):
                    profiling_unit(split, event)
                if args.stage in ("routing", "all"):
                    route_unit(split, event)


if __name__ == "__main__":
    main()

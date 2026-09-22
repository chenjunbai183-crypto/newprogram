"""Resumable exploratory query-seed search; no monitoring or scheduler needed.

Search changes only one-shot acquisition RNG, retaining the three spatial
splits, seed-420 gain forests, and development-only lambda calibration. Final
holdout labels explicitly rank seeds, so winners are selection-biased results.
Frozen expert predictions provide oracle replay, not a new live timing test.
"""
import os

for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_key] = "1"

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
import multiprocessing
from pathlib import Path
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from threadpoolctl import threadpool_limits

from src.active_gain import ProfilingCost
from src.computation_gain import buffered_folds, observed_gain
from src.one_shot_gain import select_profile
from src.calibrated_mean_routing import decoupled_mean_plan
from run_cost_calibrated_gain import make_candidates, quality

SOURCE = ROOT / "results/repartition_transfer_20260922/run01"
PREVIOUS = ROOT / "results/cost_calibrated_gain_20260922/run01"
DEFAULT_OUT = ROOT / "results/noto_oneshot_seed_search_20260922/run01"
_DATA = None
_PROTOCOL = None
_OUT = None
_LIMITER = None


def now():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(temporary, path)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def array_hash(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def archive(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k].copy() for k in z.files}


def check(out):
    protocol = read(out / "protocol_lock.json")
    for path, expected in {**protocol["input_sha256"], **protocol["implementation_sha256"]}.items():
        assert sha(path) == expected, path
    return protocol


def init(out, workers):
    if out.exists():
        raise FileExistsError(out)
    prior = read(PREVIOUS / "protocol_lock.json")
    paths = [PREVIOUS / "protocol_lock.json", PREVIOUS / "records.json", PREVIOUS / "metrics_by_seed.json"]
    for split in (42, 43, 44):
        run = SOURCE / f"split_{split}"
        paths += [run / "baseline_config.json", run / "final_config.json"]
        paths += [run / "final/noto" / n for n in ("gain_pool.npz", "final_cheap_inputs.npz", "cost_policy.json", "full_expert_output.npz", "final_labels_for_scoring.npz")]
        paths += [run / f"base_{arm}/runs/noto/spatial_evaluation_predictions.npz" for arm in ("student", "expert")]
    code = [Path(__file__), ROOT / "tools/run_cost_calibrated_gain.py", ROOT / "src/one_shot_gain.py",
            ROOT / "src/calibrated_mean_routing.py", ROOT / "src/computation_gain.py", ROOT / "src/parameter_gain.py", ROOT / "src/active_gain.py"]
    out.mkdir(parents=True)
    write(out / "protocol_lock.json", dict(created_utc=now(), event="noto", variant="calibrated24",
        seed_start=0, seed_end_inclusive=1000, seed_count=1001, budgets=[.3, .4], split_seeds=[42,43,44],
        searched_seed="one-shot query acquisition RNG only", gain_forest_seed=420,
        target_models_retrained=False, spatial_partitions_changed=False,
        ranking=["descending mean final-holdout AUC over three spatial splits", "ascending mean Brier", "descending mean F1", "ascending seed"],
        primary_top_k=5, top_k_per_budget=True, final_holdout_used_for_seed_selection=True,
        reporting_status="exploratory best-of-1001 selection; not independent generalization performance",
        expert_execution="replay frozen expert outputs; only Q answers exposed to gain fitting/calibration",
        no_new_deployment_wall_time_claim=True, no_external_monitoring=True,
        removed_feature="shared_group_fraction", acquisition_features=25, gain_features=24,
        alpha_grid=prior["alpha_grid"], minimum_gain=prior["minimum_gain"],
        auc_tolerance=prior["auc_tolerance"], brier_tolerance=prior["brier_tolerance"],
        folds=4, buffer_m=1000., block_size_m=10000.,
        calibration_quality="only Q expert answers; no final labels used to choose lambda",
        calibration_cost="single stitched spatial-OOF development map, cold setup paid once per group",
        workers=workers, threads_per_worker=1, pilot_seeds=[42,43,44,0,1,2,3,4,5,6,7,8],
        pilot_results_reused_in_full_search=True,
        input_sha256={str(p.resolve()):sha(p) for p in paths},
        implementation_sha256={str(p.resolve()):sha(p) for p in code}))
    print(f"Locked 1001 seeds x 2 budgets x 3 splits, {workers} worker processes", flush=True)


def worker_init(out):
    global _DATA, _PROTOCOL, _OUT, _LIMITER
    _OUT = Path(out)
    _PROTOCOL = read(_OUT / "protocol_lock.json")
    _LIMITER = threadpool_limits(limits=1)
    _DATA = {}
    for split in _PROTOCOL["split_seeds"]:
        run = SOURCE / f"split_{split}"
        folder = run / "final/noto"
        pool, final = archive(folder / "gain_pool.npz"), archive(folder / "final_cheap_inputs.npz")
        ds, de = [archive(run / f"base_{arm}/runs/noto/spatial_evaluation_predictions.npz") for arm in ("student", "expert")]
        np.testing.assert_array_equal(ds["row_indices"], pool["row_indices"])
        np.testing.assert_array_equal(de["row_indices"], pool["row_indices"])
        np.testing.assert_array_equal(ds["labels"], de["labels"])
        pe, labels = archive(folder / "full_expert_output.npz"), archive(folder / "final_labels_for_scoring.npz")
        for a in (pe, labels):
            np.testing.assert_array_equal(a["row_indices"], final["row_indices"])
        assert not np.intersect1d(pool["row_indices"], final["row_indices"]).size
        profile = read(folder / "cost_policy.json")["profile"]
        cost = ProfilingCost(profile["row_ms"], profile["setup_ms"])
        names = pool["feature_names"].astype(str).tolist()
        columns = np.delete(np.arange(len(names)), names.index("shared_group_fraction"))
        assert len(columns) == 24
        _DATA[split] = dict(pool=pool, final=final, dev_student=ds, dev_expert=de,
            final_expert=pe["probabilities"].astype(float), labels=labels["labels"],
            profile=profile, cost=cost, full_cost=cost.total(np.arange(len(pool["groups"])), pool["groups"]),
            selection=read(run / "final_config.json")["selection"],
            model_settings=read(run / "baseline_config.json")["gain_model"],
            columns=columns, x=pool["features"][:,columns], final_x=final["features"][:,columns],
            folds=list(buffered_folds(pool["blocks"],pool["xy"],4,1000.,10000.)))


def evaluate(seed, split, budget, destination=None):
    d = _DATA[split]
    start = time.perf_counter()
    pool = d["pool"]
    selection = select_profile(pool["features"], pool["groups"], pool["blocks"], d["cost"],
        budget*d["full_cost"], seed, "representative_shared", d["selection"])
    q = selection.rows
    assert len(q) and selection.audit["status"] == "ok"
    y = d["dev_student"]["labels"][q].astype(float)
    ps, pe = d["dev_student"]["probabilities"][q].astype(float), d["dev_expert"]["probabilities"][q].astype(float)
    g = observed_gain(y,ps,pe)
    answers = dict(labels=y, student=ps, expert=pe)
    oof = np.full(len(d["x"]), np.nan)
    training_audit = []
    for fold, (train,test) in enumerate(d["folds"]):
        tr = np.flatnonzero(np.isin(q,train))
        assert len(tr) >= 8 and not np.intersect1d(q[tr],test).size
        model = ExtraTreesRegressor(**d["model_settings"]).fit(d["x"][q[tr]],g[tr])
        oof[test] = model.predict(d["x"][test])
        training_audit.append(dict(fold=fold, train_n=len(tr), queried_validation_n=int(np.isin(q,test).sum())))
    assert np.isfinite(oof).all()
    candidates, choice, selected = make_candidates(oof,pool,q,answers,d["profile"],_PROTOCOL)
    model = ExtraTreesRegressor(**d["model_settings"]).fit(d["x"][q],g)
    mu = model.predict(d["final_x"])
    called = np.zeros(len(mu), bool)
    proxy_ms = 0.
    if selected["kind"] == "router":
        plan = decoupled_mean_plan(mu,d["final"]["groups"],d["profile"],cost_weight=selected["cost_weight"])
        called[plan.rows] = True
        proxy_ms = plan.modeled_cost
    # Final labels enter only after Q, fitted forest and lambda have been fixed.
    output = np.where(called,d["final_expert"],d["final"]["student"])
    result = dict(event="noto", variant="calibrated24", seed=int(seed), split_seed=int(split), budget=float(budget),
        **quality(d["labels"],output), call_rate=float(called.mean()), called_n=int(called.sum()),
        queried_n=len(q), actual_profile_fraction=d["cost"].total(q,pool["groups"])/d["full_cost"],
        queried_groups=",".join(np.unique(pool["groups"][q]).astype(str)), policy_kind=selected["kind"],
        alpha=selected["alpha"], cost_weight=selected["cost_weight"], deployment_proxy_ms=proxy_ms,
        calibration_auc=selected["auc"], calibration_brier=selected["brier"],
        folds_with_queried_validation=sum(a["queried_validation_n"]>0 for a in training_audit),
        query_sha256=array_hash(q.astype(np.int64)), gain_sha256=array_hash(mu), called_sha256=array_hash(called),
        compute_wall_seconds=time.perf_counter()-start)
    if destination is not None:
        destination.mkdir(parents=True,exist_ok=False)
        joblib.dump(model,destination/"gain_mean24.joblib")
        np.savez_compressed(destination/"selection_and_predictions.npz", query_pool_positions=q,
            query_row_indices=pool["row_indices"][q], final_row_indices=d["final"]["row_indices"],
            gains=mu,called=called,probabilities=output,feature_columns=d["columns"])
        write(destination/"calibration.json",dict(candidates=candidates,choice=choice,selected=selected,folds=training_audit))
        write(destination/"metrics.json",result)
    return result


def compute_seed(seed):
    started = time.perf_counter()
    rows = [evaluate(seed,split,budget) for split in _PROTOCOL["split_seeds"] for budget in _PROTOCOL["budgets"]]
    record = dict(seed=int(seed),completed_utc=now(),wall_seconds=time.perf_counter()-started,rows=rows)
    write(_OUT/"trials"/f"seed_{seed:04d}.json",record)
    return dict(seed=int(seed),wall_seconds=record["wall_seconds"])


def execute_seeds(out,seeds,workers):
    successes,errors=[],[]
    started=time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context("spawn"),
                             initializer=worker_init,initargs=(str(out),)) as executor:
        futures={executor.submit(compute_seed,seed):seed for seed in seeds}
        for future in as_completed(futures):
            seed=futures[future]
            try:
                successes.append(future.result())
            except Exception:
                error=dict(seed=seed,traceback=traceback.format_exc())
                errors.append(error)
                write(out/"errors"/f"seed_{seed:04d}.json",error)
                print(f"Seed {seed} failed; details saved",flush=True)
            if len(successes)%50==0 and successes:
                print(f"Completed {len(successes)}/{len(seeds)} remaining seed jobs",flush=True)
    return dict(wall_seconds=time.perf_counter()-started,successes=successes,errors=errors)


def pilot(out):
    protocol=check(out)
    if (out/"pilot.json").exists():
        raise FileExistsError("Pilot already completed")
    result=execute_seeds(out,protocol["pilot_seeds"],protocol["workers"])
    assert not result["errors"]
    previous_metrics=read(PREVIOUS/"metrics_by_seed.json")
    previous_plans=read(PREVIOUS/"records.json")
    differences=[]
    for seed in (42,43,44):
        for row in read(out/"trials"/f"seed_{seed:04d}.json")["rows"]:
            keys=("event","variant","seed","split_seed","budget")
            old=next(r for r in previous_metrics if r["method"]=="representative_shared" and all(r[k]==row[k] for k in keys))
            old_plan=next(r for r in previous_plans if r["method"]=="representative_shared" and all(r[k]==row[k] for k in keys))
            folder=Path(old_plan["path"])
            q=archive(folder.parent/"query.npz")["positions"]
            p=archive(folder/"pre_call_plan.npz")
            assert array_hash(q.astype(np.int64))==row["query_sha256"]
            assert array_hash(p["gains"])==row["gain_sha256"]
            assert array_hash(p["called"])==row["called_sha256"]
            assert row["alpha"]==old_plan["alpha"] and row["policy_kind"]==old_plan["policy_kind"]
            for key in ("auc","brier","f1","call_rate"):
                delta=abs(row[key]-old[key])
                assert delta<1e-10,(key,delta)
                differences.append(delta)
    per_seed=np.array([r["wall_seconds"] for r in result["successes"]])
    remaining=protocol["seed_count"]-len(result["successes"])
    compute_estimate=remaining*float(per_seed.mean())/protocol["workers"]
    throughput_estimate=remaining*result["wall_seconds"]/len(result["successes"])
    # Report a range with allowance for sustained thermal/load variation.
    low=max(compute_estimate,throughput_estimate*.85)*1.10+45
    high=max(compute_estimate,throughput_estimate)*1.50+120
    write(out/"pilot.json",dict(completed_utc=now(),**result,baseline_configs_reproduced=18,
        max_previous_metric_difference=max(differences),per_seed_mean_seconds=float(per_seed.mean()),
        per_seed_median_seconds=float(np.median(per_seed)),remaining_seeds=remaining,
        estimated_remaining_minutes_low=low/60,estimated_remaining_minutes_high=high/60,
        estimate_includes_winner_reproduction=True))
    check(out)
    print(json.dumps({"pilot_seed_jobs":len(result["successes"]),"pilot_wall_seconds":result["wall_seconds"],
        "baseline_configs_verified":18,"estimated_remaining_minutes":[low/60,high/60]}),flush=True)


def table(columns,rows):
    return ["| "+" | ".join(columns)+" |","|"+"---|"*len(columns)]+["| "+" | ".join(map(str,r))+" |" for r in rows]


def finish(out,protocol):
    records=[read(out/"trials"/f"seed_{seed:04d}.json") for seed in range(protocol["seed_start"],protocol["seed_end_inclusive"]+1)]
    raw=pd.DataFrame([row for r in records for row in r["rows"]])
    assert len(raw)==6006 and not raw.duplicated(["seed","split_seed","budget"]).any()
    raw.to_csv(out/"all_split_results.csv",index=False,encoding="utf-8-sig")
    aggregates=[]
    for (budget,seed),part in raw.groupby(["budget","seed"]):
        assert len(part)==3
        row=dict(budget=float(budget),seed=int(seed),split_count=3)
        for metric in ("auc","brier","f1","call_rate","deployment_proxy_ms"):
            row[metric+"_mean"]=float(part[metric].mean())
            row[metric+"_sd"]=float(part[metric].std(ddof=1))
        row["zero_call_splits"]=int((part.called_n==0).sum())
        aggregates.append(row)
    ranking=pd.DataFrame(aggregates).sort_values(["budget","auc_mean","brier_mean","f1_mean","seed"],ascending=[True,False,True,False,True])
    ranking["rank"]=ranking.groupby("budget").cumcount()+1
    ranking.to_csv(out/"all_seeds_ranked.csv",index=False,encoding="utf-8-sig")
    winners=ranking[ranking["rank"]<=5].copy()
    winners.to_csv(out/"top5_by_budget.csv",index=False,encoding="utf-8-sig")
    write(out/"top5_by_budget.json",json.loads(winners.to_json(orient="records",double_precision=15)))
    top_splits=raw.merge(winners[["budget","seed","rank"]],on=["budget","seed"])
    top_splits.to_csv(out/"top5_per_split.csv",index=False,encoding="utf-8-sig")
    # Persist just the winning forests/plans, then verify exact reproduction.
    worker_init(str(out))
    for winner in winners.to_dict("records"):
        for split in protocol["split_seeds"]:
            dest=out/"winner_artifacts"/f'b{round(winner["budget"]*100):03d}'/f's{winner["seed"]}'/f"split_{split}"
            if dest.exists():
                reproduction=read(dest/"metrics.json")
            else:
                reproduction=evaluate(int(winner["seed"]),split,float(winner["budget"]),dest)
            original=raw[(raw.seed==winner["seed"])&(raw.budget==winner["budget"])&(raw.split_seed==split)].iloc[0]
            for key in ("query_sha256","gain_sha256","called_sha256"):
                assert reproduction[key]==original[key]
            for key in ("auc","brier","f1","call_rate"):
                assert reproduction[key]==original[key]
    lines=["# 能登 One-shot 查询种子 0–1000 寻优", "",
        "搜索对象：One-shot 30% 和 40%，校准成本权重＋从收益森林移除 shared_group_fraction。只改变查询采样种子；森林种子固定 420，空间划分固定 42/43/44，基础模型不重训。", "",
        "每个预算独立按三个最终保留区的等权平均 AUC 降序排序，AUC 相同按平均 Brier 升序，再按平均 F1 降序、种子升序。统计为三个空间划分的均值±样本标准差（ddof=1）。", "",
        "这些是使用最终保留区筛选出的 best-of-1001 探索性结果，存在选择偏差，不是独立泛化成绩。全部 6006 条结果一并保留。每个候选的 λ 仍仅使用自身查询集 Q 的开发空间 OOF 选择。专家概率复用冻结输出，未重复进行波形推理或新的耗时测试。", ""]
    for budget in protocol["budgets"]:
        lines += [f"## {budget:.0%} profiling 预算：前五名", ""]
        lines += table(["排名","查询种子","AUC","Brier","F1","调用率","零调用划分"],[
            [r["rank"],r["seed"],f'{r["auc_mean"]:.6f} ± {r["auc_sd"]:.6f}',
             f'{r["brier_mean"]:.6f} ± {r["brier_sd"]:.6f}',f'{r["f1_mean"]:.6f} ± {r["f1_sd"]:.6f}',
             f'{r["call_rate_mean"]:.2%} ± {r["call_rate_sd"]:.2%}',f'{r["zero_call_splits"]}/3']
            for r in winners[winners.budget==budget].to_dict("records")])+[""]
    lines += ["## 每个最优种子的逐划分结果", ""]
    lines += table(["预算","排名","种子","划分","AUC","Brier","调用率","α"],[
        [f'{r["budget"]:.0%}',r["rank"],r["seed"],r["split_seed"],f'{r["auc"]:.6f}',f'{r["brier"]:.6f}',
         f'{r["call_rate"]:.2%}',"纯学生" if r["policy_kind"]=="student" else f'{r["alpha"]:g}']
        for r in top_splits.sort_values(["budget","rank","split_seed"]).to_dict("records")])
    lines += ["", "完整排序见 all_seeds_ranked.csv；所有逐划分结果见 all_split_results.csv；最优模型、查询位置、调用计划和预测见 winner_artifacts。"]
    (out/"能登种子寻优前五名.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    check(out)
    write(out/"completion.json",dict(status="complete",completed_utc=now(),seed_jobs=1001,split_evaluations=6006,
        winners_per_budget=5,winner_models_reproduced=30,all_source_inputs_unchanged=True,
        final_holdout_used_for_seed_selection=True,ranking_rule=protocol["ranking"]))
    write(out/"delivery_manifest.json",{str(p.relative_to(out)):sha(p) for p in out.glob("*")
        if p.is_file() and p.name not in ("delivery_manifest.json","run_receipt.json") and p.suffix not in (".log",".tmp")})
    print(winners[["budget","rank","seed","auc_mean","brier_mean","call_rate_mean"]].to_string(index=False),flush=True)


def run(out):
    protocol=check(out)
    if (out/"completion.json").exists():
        print("Already complete",flush=True)
        return
    started=time.perf_counter()
    pending=[seed for seed in range(protocol["seed_start"],protocol["seed_end_inclusive"]+1)
             if not (out/"trials"/f"seed_{seed:04d}.json").exists()]
    write(out/"run_receipt.json",dict(status="running",started_utc=now(),pid=os.getpid(),
        worker_processes=protocol["workers"],remaining_seed_jobs=len(pending),monitoring=False))
    print(f"START pid={os.getpid()}, remaining={len(pending)}, workers={protocol['workers']}",flush=True)
    result=execute_seeds(out,pending,protocol["workers"])
    if result["errors"]:
        write(out/"run_receipt.json",dict(status="failed",finished_utc=now(),errors=result["errors"],
            elapsed_seconds=time.perf_counter()-started,restart_command="run resumes missing seed files"))
        raise RuntimeError("Some seeds failed; existing results retained")
    finish(out,protocol)
    write(out/"run_receipt.json",dict(status="complete",finished_utc=now(),pid=os.getpid(),
        elapsed_seconds=time.perf_counter()-started,seed_jobs=1001,split_evaluations=6006,monitoring=False))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=["init","pilot","run"])
    parser.add_argument("--out",type=Path,default=DEFAULT_OUT)
    parser.add_argument("--workers",type=int,default=6)
    args=parser.parse_args()
    if not 1<=args.workers<=16:
        raise ValueError("Worker count must be between 1 and 16")
    if args.stage=="init": init(args.out.resolve(),args.workers)
    else: globals()[args.stage](args.out.resolve())


if __name__=="__main__":
    multiprocessing.freeze_support()
    main()

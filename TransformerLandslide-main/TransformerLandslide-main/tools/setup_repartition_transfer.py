"""Lock both events and all split seeds before any new model is trained."""
from pathlib import Path
import sys
import json
import ast

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from src.cross_event import write_json, utc_now
from src.dataset_bundle import sha256_file
from representative_spatial_split import main as split_event

OUT = ROOT / "results/repartition_transfer_20260922/run01"
EVENTS = ("noto", "Kaikōura")
SEEDS = (42, 43, 44)


def read(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    source = ROOT.parents[1] / "outputs/target_local_ln_20260920/run_target_local.py"
    copied = ROOT / "tools/repartition_target_expert.py"
    old_ast, new_ast = [ast.parse(p.read_text(encoding="utf-8")) for p in (source, copied)]
    old_functions = {n.name:n for n in old_ast.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
    new_functions = {n.name:n for n in new_ast.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
    for name in ("CachedFrozenWaveform", "cache_and_verify", "predict"):
        assert ast.dump(old_functions[name]) == ast.dump(new_functions[name])
    # The run function differs only by removing the obsolete source-model comparison.
    old_functions["run"].body = [node for node in old_functions["run"].body
        if not (isinstance(node, ast.With) and "repaired_probabilities" in ast.unparse(node))]
    assert ast.dump(old_functions["run"]) == ast.dump(new_functions["run"])
    design = dict(created_utc=utc_now(), status="locking_geography", events=list(EVENTS), split_seeds=list(SEEDS),
        base_training_seed=420, profiling_seeds=list(SEEDS), block_m=10000, buffer_m=1000,
        source_encoder_frozen=True, source_nepal_training_resumed=False,
        inverse_epochs=100, expert_epochs=20, student_epochs=20,
        changed_factor="whole-block role assignment only; original within-adaptation random selection retained",
        minimum_brier_gain=.01, threshold=.5, harm_router=False, structured_router=False,
        iterative_acquisition=False, final_scores_only_after_all_six_predictions_frozen=True,
        inference_and_selection_hyperparameters="same as original final_holdout_gain_20260921 config",
        cost_policy="historical development-only calibration; unknown groups use historical event median; actual times remeasured",
        interpretation="Exploratory repeated spatial holdouts following previous holdout diagnosis; not untouched confirmatory tests",
        split_selection_labels_or_model_scores_used=False,
        training_code_verification="AST identical optimization/inference functions; only input-label lookup and obsolete comparator changed")
    write_json(OUT / "design.json", design)
    for event in EVENTS:
        split_event(event, OUT / "coverage" / event)
    baseline_template = read(ROOT / "params/full_transfer_mean_20260921.json")
    final_template = read(ROOT / "params/final_holdout_gain_20260921.json")
    locks = {}
    for seed in SEEDS:
        dest = OUT / f"split_{seed}"
        geography = dest / "geography"
        (geography / "splits").mkdir(parents=True)
        events = {}
        for event in EVENTS:
            ds = ROOT.parents[1] / "Dataset" / event
            idx = pd.read_csv(ds / "sample_index.csv", usecols=["array_row_index", "unit_id", "spatial_block_id", "longitude", "latitude"])
            proposed = pd.read_csv(OUT / "coverage" / event / f"candidate_seed_{seed}.csv")
            np.testing.assert_array_equal(idx.array_row_index, proposed.array_row_index)
            np.testing.assert_array_equal(idx.spatial_block_id, proposed.spatial_block_id)
            if event == "noto":
                earlier = pd.read_csv(ROOT / f"results/noto_repartition_feasibility_20260922/run01/candidate_seed_{seed}.csv")
                pd.testing.assert_frame_equal(proposed, earlier)
            idx["event"], idx["sample_id"] = event, event + ":" + idx.unit_id.astype(str)
            idx["partition"] = proposed.proposed_partition
            idx["original_partition"] = np.where(idx.partition.eq("final_holdout"), "final_holdout",
                np.where(idx.partition.eq("buffer"), "buffer", "development"))
            path = geography / "splits" / f"{event}.csv"
            idx.drop(columns="unit_id").to_csv(path, index=False, encoding="utf-8-sig")
            meta = read(ds.parent / "metadata.json")
            # This records actual optimization geometry before labels are interpreted.
            pool = idx.loc[idx.partition.eq("adaptation_pool"), "array_row_index"].to_numpy()
            fit, selection = train_test_split(pool, test_size=.3, random_state=420, shuffle=True)
            g = np.load(ds / "waveform_index.npy").reshape(-1)
            test = idx.loc[idx.partition.eq("final_holdout"), "array_row_index"].to_numpy()
            events[event] = dict(manifest_sha256=sha256_file(path),
                counts={str(k):int(v) for k,v in idx.partition.value_counts().items()},
                internal_spatial_summary=dict(native_crs=meta["datasets"][event]["original_grid_crs"]),
                optimization_rows=len(fit), selection_rows=len(selection),
                optimization_waveform_counts={str(k):int((g[fit]==k).sum()) for k in np.unique(g)},
                final_unseen_by_optimization_fraction=float((~np.isin(g[test],np.unique(g[fit]))).mean()))
        write_json(geography / "protocol_lock.json", dict(created_utc=utc_now(), events=events, split_seed=seed,
            rule="representative_spatial_split.py; coverage parameters fixed before any training",
            target_labels_used_for_partition=False, target_predictions_used_for_partition=False))
        baseline = dict(baseline_template)
        baseline.update(output_dir=str(dest/"mean_router"), student_runs=str(dest/"base_student/runs"),
            expert_runs=str(dest/"base_expert/runs"), spatial_reference=str(geography))
        write_json(dest / "baseline_config.json", baseline)
        final = dict(final_template)
        final.update(output_dir=str(dest/"final"), retrained_run=str(dest), baseline_config=str(dest/"baseline_config.json"),
            expected_test_rows={e:events[e]["counts"]["final_holdout"] for e in EVENTS},
            split_seed=seed, final_holdout_authorization="User authorized new region partitions and complete target retraining: 按照你说的做",
            feature_context="new gain-pool map for training; new final map for deployment; scalers fit only to new optimization rows")
        write_json(dest / "final_config.json", final)
        locks[str(seed)] = dict(events=events, geography_sha256=sha256_file(geography/"protocol_lock.json"),
            baseline_config_sha256=sha256_file(dest/"baseline_config.json"), final_config_sha256=sha256_file(dest/"final_config.json"))
    protected = [copied, source, ROOT / "tools/representative_spatial_split.py", Path(__file__),
        ROOT.parents[1] / "outputs/target_parameter_only_ln_20260920/run_parameter_only.py",
        ROOT / "tools/run_final_holdout_gain.py", ROOT / "tools/verify_final_holdout_gain.py",
        ROOT / "results/ln_repair_interim_20260920T163203/assisted_best_snapshot.pt",
        ROOT / "checkpoints/nepal_ln_repair_20260920/system_config.json",
        ROOT / "checkpoints/nepal_ln_repair_20260920/assisted_config.json"]
    protected += list((ROOT / "src").glob("*.py"))
    for event in EVENTS:
        ds=ROOT.parents[1]/"Dataset"/event
        protected += [ds/name for name in ("sample_index.csv", "covars_extended.npy", "waveform_index.npy", "waveform_bank.npy", "labels.npy")]
    design.update(status="locked_before_training", splits=locks,
        protected_sha256={str(p.resolve()):sha256_file(p) for p in protected})
    write_json(OUT / "protocol_lock.json", design)
    print("All six partitions locked before label-dependent fitting", flush=True)


if __name__ == "__main__":
    main()

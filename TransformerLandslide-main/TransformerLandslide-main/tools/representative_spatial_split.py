"""Label-free geometry/coverage feasibility check, without training or scoring.

Candidate assignments are examples for a new exploratory evaluation protocol.
They do not replace the existing split or constitute an untouched final test.
"""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import re

import numpy as np
import pandas as pd
from pyproj import Transformer
from scipy.spatial import cKDTree
from scipy.stats import ks_2samp
from threadpoolctl import threadpool_limits


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT.parents[1] / "Dataset/noto"
OLD = ROOT / "results/target_adaptation_aligned_20260915/splits/noto.csv"
OUT = ROOT / "results/noto_repartition_feasibility_20260922/run01"
SEEDS = (42, 43, 44)
ROLES = ("adaptation_pool", "internal_validation", "final_holdout")
TARGET = np.array([0.6, 0.2, 0.2])
TRIALS = 20000
SHORTLIST = 96
BUFFER_M = 1000.0
BLOCK_M = 10000.0


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save(name, value):
    (OUT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def main(event, output):
    global DATA, OLD, OUT
    DATA = ROOT.parents[1] / "Dataset" / event
    OLD = ROOT / "results/target_adaptation_aligned_20260915/splits" / (event+".csv")
    OUT = Path(output).resolve()
    crs = json.loads((DATA.parent / "metadata.json").read_text(encoding="utf-8"))["datasets"][event]["original_grid_crs"]
    assert not OUT.exists(), "Preserve earlier feasibility outputs."
    OUT.mkdir(parents=True)
    paths = (OLD, DATA / "sample_index.csv", DATA / "covars_extended.npy", DATA / "waveform_index.npy")
    hashes = {str(p): sha(p) for p in paths}
    protocol = dict(created_utc=datetime.now(timezone.utc).isoformat(),
        purpose="Coverage feasibility only; no training, predictions, or labels accessed",
        seeds=list(SEEDS), raw_block_role_target=TARGET.tolist(), trials_per_seed=TRIALS,
        exact_buffer_shortlist=SHORTLIST, block_m=BLOCK_M, buffer_m=BUFFER_M,
        candidate_inputs=["projected coordinates", "waveform assignment", "12 raw static covariates"],
        input_sha256=hashes, script_sha256=sha(__file__),
        balance_families=["row count", "major waveform groups", "northing tertiles", "static-feature tertiles"],
        family_weights=[1, 3, 1, 1], buffer_fraction_penalty=1,
        major_group_definition="At least 3 distinct source blocks and at least 1 percent of all rows",
        raw_role_fraction_intervals=[[.45,.70],[.15,.30],[.15,.27]],
        buffered_minimum_rows_per_major_group_per_role="max(50, 0.02 * original group row count)",
        assignment_rule="Seeded complete-block assignments; coverage-only shortlist; exact 1 km rectangular buffers; minimize coverage objective",
        evaluation_status="Post hoc, exploratory protocol redesign after old final holdout was examined",
        existing_split_modified=False, model_fit_calls=0, score_calls=0)
    save("protocol.json", protocol)

    # Explicit usecols prevents loading strict_label or other label-bearing CSV columns.
    idx = pd.read_csv(DATA / "sample_index.csv", usecols=[
        "array_row_index", "spatial_block_id", "longitude", "latitude"])
    old = pd.read_csv(OLD, usecols=["array_row_index", "spatial_block_id", "partition"])
    x = np.load(DATA / "covars_extended.npy", allow_pickle=False)
    groups = np.load(DATA / "waveform_index.npy", allow_pickle=False).reshape(-1)
    n = len(idx)
    np.testing.assert_array_equal(idx.array_row_index, np.arange(n))
    np.testing.assert_array_equal(old.array_row_index, idx.array_row_index)
    np.testing.assert_array_equal(old.spatial_block_id, idx.spatial_block_id)
    assert x.shape == (n, 12) and len(groups) == n and np.isfinite(x).all()
    names, block = np.unique(idx.spatial_block_id, return_inverse=True)
    group_names, gi = np.unique(groups, return_inverse=True)
    nb, ng = len(names), len(group_names)
    xy = np.column_stack(Transformer.from_crs("EPSG:4326", crs, always_xy=True).transform(
        idx.longitude.to_numpy(), idx.latitude.to_numpy()))
    group_counts = np.bincount(gi)
    block_groups = np.array([np.bincount(gi[block == b], minlength=ng) for b in range(nb)])
    major = ((block_groups > 0).sum(axis=0) >= 3) & (group_counts >= .01 * n)
    minimum = np.maximum(50, .02 * group_counts[major])

    spatial_bin = np.searchsorted(np.quantile(xy[:, 1], [1/3, 2/3]), xy[:, 1], side="right")
    descriptors = [np.ones((n, 1)), np.eye(ng)[gi][:, major], np.eye(3)[spatial_bin]]
    for j in range(x.shape[1]):
        bins = np.searchsorted(np.quantile(x[:, j], [1/3, 2/3]), x[:, j], side="right")
        descriptors.append(np.eye(3)[bins])
    desc = np.column_stack(descriptors)
    block_desc = np.array([desc[block == b].sum(axis=0) for b in range(nb)])
    k = int(major.sum())
    families = (slice(0, 1), slice(1, 1+k), slice(1+k, 4+k), slice(4+k, None))

    def loss(totals):
        den = totals.sum(axis=-2, keepdims=True)
        allocation = totals / np.maximum(den, 1)
        errors = ((allocation - TARGET[:, None]) / TARGET[:, None]) ** 2
        return sum(w * errors[..., sl].mean(axis=(-2, -1)) for w, sl in zip((1, 3, 1, 1), families))

    close = np.zeros((nb, n), dtype=bool)
    for b, name in enumerate(names):
        bx, by = map(int, re.fullmatch(r".+_b10km_(-?\d+)_(-?\d+)", name).groups())
        dx = np.maximum(np.maximum(bx * BLOCK_M - xy[:, 0], xy[:, 0] - (bx+1) * BLOCK_M), 0)
        dy = np.maximum(np.maximum(by * BLOCK_M - xy[:, 1], xy[:, 1] - (by+1) * BLOCK_M), 0)
        close[b] = np.hypot(dx, dy) <= BUFFER_M
        assert (dx[block == b] < .1).all() and (dy[block == b] < .1).all()

    def buffered(a):
        r = a[block].copy()
        near_test = close[a == 2].any(axis=0)
        near_gain = close[a == 1].any(axis=0)
        r[(r != 2) & near_test] = 3
        r[(r == 0) & near_gain] = 4
        return r

    def metrics(label, r):
        train, gain, test = (r == i for i in range(3))
        seen = np.unique(groups[train])
        # These distances refer to eligible adaptation rows, before model optimization/selection.
        d = cKDTree(xy[train]).query(xy[test])[0]
        dg = cKDTree(xy[gain]).query(xy[test])[0]
        di = cKDTree(xy[train]).query(xy[gain])[0]
        unseen = ~np.isin(groups[test], seen)
        v = x[train, 5]
        record = dict(scheme=label, adaptation_rows=int(train.sum()), gain_rows=int(gain.sum()),
            final_rows=int(test.sum()), excluded_rows=int((r >= 3).sum()),
            excluded_fraction=float((r >= 3).mean()),
            final_unseen_waveform_fraction=float(unseen.mean()),
            final_precipitation_outside_adaptation_minmax_fraction=float(((x[test, 5]<v.min())|(x[test, 5]>v.max())).mean()),
            precipitation_ks=float(ks_2samp(v, x[test, 5]).statistic),
            final_nearest_adaptation_min_km=float(d.min()/1000),
            final_nearest_adaptation_median_km=float(np.median(d)/1000),
            final_gain_min_km=float(dg.min()/1000), gain_adaptation_min_km=float(di.min()/1000),
            blocks={role: sorted(np.unique(names[block[r == i]]).tolist()) for i, role in enumerate(ROLES)},
            waveform_rows={role: {str(g): int(((groups == g)&(r == i)).sum()) for g in group_names}
                           for i, role in enumerate(ROLES)})
        assert min(d.min(), dg.min(), di.min()) > BUFFER_M
        return record

    old_r = old.partition.map(dict(zip(ROLES, range(3))) | {"buffer":3, "internal_buffer":4}).to_numpy()
    assert np.isfinite(old_r).all()
    records = [metrics("original_north_holdout", old_r)]
    selected = []
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        trial = rng.choice(3, size=(TRIALS, nb), p=TARGET).astype(np.int8)
        with threadpool_limits(1):
            totals = np.stack([(trial == role).astype(float) @ block_desc for role in range(3)], axis=1)
        proportions = totals[:, :, 0] / n
        valid = ((proportions >= np.array([.45, .15, .15])) & (proportions <= np.array([.70, .30, .27]))).all(axis=1)
        valid &= (totals[:, :, 1:1+k] >= minimum).all(axis=(1, 2))
        objective = loss(totals)
        objective[~valid] = np.inf
        shortlist = np.argsort(objective, kind="stable")[:SHORTLIST]
        best = None
        feasible = 0
        for candidate in shortlist:
            if not np.isfinite(objective[candidate]):
                continue
            r = buffered(trial[candidate])
            t = np.array([desc[r == i].sum(axis=0) for i in range(3)])
            if not (t[:, 1:1+k] >= minimum).all():
                continue
            feasible += 1
            score = float(loss(t) + (r >= 3).mean())
            if best is None or score < best[0]:
                best = score, int(candidate), r.copy()
        assert best is not None, f"No admissible geometry for seed {seed}"
        score, candidate, r = best
        rec = metrics(f"coverage_seed_{seed}", r)
        rec.update(seed=seed, objective=score, raw_candidate_number=candidate,
                   raw_admissible_candidates=int(valid.sum()), buffered_admissible_shortlist=feasible)
        records.append(rec)
        roles = np.array([*ROLES, "buffer", "internal_buffer"])
        pd.DataFrame(dict(array_row_index=idx.array_row_index, spatial_block_id=idx.spatial_block_id,
                          proposed_partition=roles[r])).to_csv(OUT / f"candidate_seed_{seed}.csv", index=False)
        selected.append(dict(seed=seed, block_roles={str(b):ROLES[int(role)] for b, role in zip(names, trial[candidate])}))
    save("coverage_comparison.json", records)
    save("candidate_block_roles.json", selected)
    pd.DataFrame([{k:v for k,v in r.items() if not isinstance(v, dict)} for r in records]).to_csv(
        OUT / "coverage_comparison.csv", index=False)
    save("full_domain_group_support.json", [dict(group=int(g), rows=int(group_counts[j]),
        blocks=int((block_groups[:,j]>0).sum()), major_group=bool(major[j])) for j,g in enumerate(group_names)])
    assert all(sha(path) == digest for path, digest in hashes.items())
    save("verification.json", dict(original_files_unchanged=True, row_identity_verified=True,
        label_columns_loaded=False, model_fit_calls=0, prediction_calls=0, score_calls=0,
        all_three_role_pairs_exceed_1km=True, all_seeds_reported=True,
        candidate_assignments_not_installed=True))
    print(json.dumps([{k:v for k,v in r.items() if not isinstance(v,dict)} for r in records], indent=2))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--event", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    main(args.event, args.output)

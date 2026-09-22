"""Read-only scientific diagnosis of Noto's existing spatial holdout failure.

No estimator is fitted, no predictions or splits are changed. All scored
probabilities are the existing frozen archives; new files are diagnostics only.
"""
from collections import Counter
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
import joblib
import numpy as np
import pandas as pd
from pyproj import Transformer
from scipy.spatial import cKDTree
from scipy.stats import ks_2samp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Patch
from matplotlib.colors import Normalize, TwoSlopeNorm

from src.cross_event import spatial_partition, write_json, write_csv, utc_now
from src.dataset_bundle import STATIC_FEATURES, sha256_file
from run_final_holdout_gain import archive, read, quality, identity, unchanged

BASE = ROOT / "results/full_transfer_oneshot_20260921/run01"
FINAL = ROOT / "results/final_holdout_gain_20260921/run01"
OUT = ROOT / "results/noto_partition_diagnosis_20260921/run01"
DATA = ROOT.parents[1] / "Dataset/noto"
SPLIT = ROOT / "results/target_adaptation_aligned_20260915/splits/noto.csv"
PARTS = ("adaptation_pool", "internal_validation", "final_holdout")


def dump(name, records):
    write_json(OUT / (name+".json"), records)
    if isinstance(records, list) and records:
        write_csv(OUT / (name+".csv"), records)


def main():
    assert not OUT.exists(), "Preserve existing diagnostic output"
    OUT.mkdir(parents=True)
    unchanged(read(FINAL / "protocol_lock.json")["input_sha256"])
    unchanged(read(FINAL / "prediction_freeze.json")["files_sha256"])
    original_paths = [SPLIT, DATA / "labels.npy", DATA / "sample_index.csv", DATA / "covars_extended.npy",
        DATA / "waveform_index.npy", DATA / "waveform_bank.npy", BASE / "mean_router/noto/oof_predictions.npz",
        FINAL / "noto/final_cheap_inputs.npz", FINAL / "noto/full_expert_output.npz"]
    for arm in ("student", "expert"):
        original_paths += list((BASE / f"base_{arm}/runs/noto").rglob("*.pt"))
        original_paths += list((BASE / f"base_{arm}/runs/noto").glob("*_predictions.npz"))
    digests = identity(original_paths)
    write_json(OUT / "diagnostic_protocol.json", dict(created_utc=utc_now(), script_sha256=sha256_file(__file__),
        input_sha256=digests, model_fit_calls=0, new_model_prediction_calls=0, changed_splits=False,
        scope="Post hoc diagnosis of an already evaluated final holdout; no new test performance claims"))
    split = pd.read_csv(SPLIT, keep_default_na=False)
    index = pd.read_csv(DATA / "sample_index.csv", keep_default_na=False)
    y = np.load(DATA / "labels.npy").reshape(-1).astype(int)
    x = np.asarray(np.load(DATA / "covars_extended.npy"), dtype=float)
    groups = np.load(DATA / "waveform_index.npy")
    np.testing.assert_array_equal(split.array_row_index, np.arange(len(y)))
    np.testing.assert_array_equal(index.array_row_index, np.arange(len(y)))
    np.testing.assert_array_equal(split.sample_id, "noto:"+index.unit_id.astype(str))
    np.testing.assert_array_equal(split.spatial_block_id, index.spatial_block_id)
    np.testing.assert_array_equal(index.strict_label.astype(int), y)
    assert not index.constructed_negative.astype(int).any()
    for group in np.unique(groups):
        assert index.loc[groups == group, "waveform_record_id"].nunique() == 1
    assert index.groupby("waveform_record_id").ngroups == len(np.unique(groups))
    assert np.isfinite(x).all()
    xy = np.column_stack(Transformer.from_crs("EPSG:4326", "EPSG:6675", always_xy=True).transform(
        split.longitude.to_numpy(), split.latitude.to_numpy()))
    # Reproduce both historic coordinate-only selections with existing code.
    parent_lock = read(ROOT / "results/cross_event_aligned_20260915/spatial_split_lock.json")
    parent_records, parent_summary = spatial_partition(index.to_dict("records"), "noto", "EPSG:6675",
        **parent_lock["identity"]["settings"])
    parent = np.array([r["partition"] for r in parent_records])
    np.testing.assert_array_equal(parent, split.original_partition)
    old_dev = np.flatnonzero(parent == "development")
    internal_lock = read(ROOT / "results/target_adaptation_aligned_20260915/protocol_lock.json")
    inner_records, inner_summary = spatial_partition(index.iloc[old_dev].to_dict("records"), "noto", "EPSG:6675",
        **internal_lock["config"]["internal_split"])
    translate = {"development":"adaptation_pool", "final_holdout":"internal_validation", "buffer":"internal_buffer"}
    reproduced = parent.astype("<U32").copy()
    reproduced[old_dev] = [translate[r["partition"]] for r in inner_records]
    np.testing.assert_array_equal(reproduced, split.partition)
    dump("split_reproduction", dict(parent_exact=True, inner_exact=True, coordinate_crs="EPSG:6675",
        index_and_strict_labels_exact=True, constructed_negatives=0, parent=parent_summary, inner=inner_summary))

    ps, pe, routed, physical, predicted_gain = np.full(len(y), np.nan), np.full(len(y), np.nan), np.full(len(y), np.nan), np.full((len(y), 2), np.nan), np.full(len(y), np.nan)
    called = np.zeros(len(y), bool)
    base_roles = np.full(len(y), "excluded", dtype="<U32")
    for name in ("classifier_optimization", "classifier_selection", "spatial_evaluation"):
        a, b = [archive(BASE / f"base_{arm}/runs/noto/{name}_predictions.npz") for arm in ("student", "expert")]
        for key in ("row_indices", "sample_ids", "labels", "parameters"):
            np.testing.assert_array_equal(a[key], b[key])
        rows = a["row_indices"]
        np.testing.assert_array_equal(a["labels"], y[rows])
        np.testing.assert_array_equal(a["sample_ids"], split.sample_id.iloc[rows])
        ps[rows], pe[rows], physical[rows], base_roles[rows] = a["probabilities"], b["probabilities"], a["parameters"], name
    cheap = archive(FINAL / "noto/final_cheap_inputs.npz")
    final_rows = cheap["row_indices"]
    np.testing.assert_array_equal(final_rows, np.flatnonzero(split.partition.eq("final_holdout")))
    np.testing.assert_array_equal(archive(FINAL / "noto/final_labels_for_scoring.npz")["labels"], y[final_rows])
    ps[final_rows], physical[final_rows] = cheap["student"], cheap["physical_parameters"]
    pe[final_rows] = archive(FINAL / "noto/full_expert_output.npz")["probabilities"]
    full_path = FINAL / "noto/trials/full/b100/s420"
    final_output, final_plan = archive(full_path / "output.npz"), archive(full_path / "pre_call_plan.npz")
    routed[final_rows], called[final_rows], predicted_gain[final_rows] = final_output["final"], final_output["called"], final_plan["gains"]
    oof = archive(BASE / "mean_router/noto/oof_predictions.npz")
    dev_rows = oof["row_indices"]
    np.testing.assert_array_equal(dev_rows, np.flatnonzero(split.partition.eq("internal_validation")))
    routed[dev_rows], called[dev_rows], predicted_gain[dev_rows] = oof["routed"], oof["called"], oof["gain_mean"]
    raw_gain = (y-ps)**2-(y-pe)**2
    route_error = (y-routed)**2-(y-ps)**2
    fit = base_roles == "classifier_optimization"
    fit_groups = set(map(int, np.unique(groups[fit])))
    development_mask = split.original_partition.eq("development").to_numpy()

    partitions, group_rows, block_rows, performance = [], [], [], []
    for part in (*PARTS, "internal_buffer", "buffer"):
        mask = split.partition.eq(part).to_numpy()
        partitions.append(dict(partition=part, rows=int(mask.sum()), blocks=int(split.loc[mask].spatial_block_id.nunique()),
            positives=int(y[mask].sum()), prevalence=float(y[mask].mean()), north_min_km=float(xy[mask,1].min()/1000),
            north_max_km=float(xy[mask,1].max()/1000), waveform_groups=sorted(map(int, np.unique(groups[mask]))),
            unseen_by_base_expert_fraction=float(np.mean([int(g) not in fit_groups for g in groups[mask]]))))
        for g in np.unique(groups[mask]):
            gm = mask & (groups == g)
            valid = np.isfinite(ps[gm]).all()
            route_valid = np.isfinite(routed[gm]).all()
            group_rows.append(dict(partition=part, group=int(g), waveform_id=str(index.waveform_record_id.iloc[np.flatnonzero(gm)[0]]),
                rows=int(gm.sum()), blocks=int(split.loc[gm].spatial_block_id.nunique()), prevalence=float(y[gm].mean()),
                within_partition_fraction=float(gm.sum()/mask.sum()), base_expert_seen=int(g) in fit_groups,
                student_mean_p=float(ps[gm].mean()) if valid else None, expert_mean_p=float(pe[gm].mean()) if valid else None,
                student_brier=float(np.mean((y[gm]-ps[gm])**2)) if valid else None,
                expert_brier=float(np.mean((y[gm]-pe[gm])**2)) if valid else None,
                observed_gain=float(raw_gain[gm].mean()) if valid else None,
                predicted_gain=float(predicted_gain[gm].mean()) if route_valid else None,
                route_brier=float(np.mean((y[gm]-routed[gm])**2)) if route_valid else None,
                route_call_fraction=float(called[gm].mean()) if route_valid else None,
                mean_gain_on_called=float(raw_gain[gm & called].mean()) if route_valid and (gm & called).any() else None,
                final_brier_increase_contribution=float(np.sum(route_error[gm])/len(final_rows)) if part == "final_holdout" else None))
    for part in PARTS:
        pm = split.partition.eq(part).to_numpy()
        for method, p in (("student", ps), ("expert", pe), ("mean_router", routed)):
            if np.isfinite(p[pm]).all():
                score = quality(y[pm], p[pm])
                performance.append(dict(partition=part, method=method, mean_probability=float(p[pm].mean()),
                    positive_class_mean_probability=float(p[pm & (y==1)].mean()),
                    negative_class_mean_probability=float(p[pm & (y==0)].mean()), **score))
        for block in np.unique(split.loc[pm].spatial_block_id):
            m = pm & split.spatial_block_id.eq(block).to_numpy()
            br = dict(partition=part, block=block, rows=int(m.sum()), positive_rate=float(y[m].mean()),
                waveform_groups=sorted(map(int, np.unique(groups[m]))))
            for method, p in (("student", ps), ("expert", pe), ("mean_router", routed)):
                score = quality(y[m], p[m]) if np.isfinite(p[m]).all() else {}
                for metric in ("auc", "brier", "f1", "recall", "predicted_positive_fraction"):
                    br[method+"_"+metric] = score.get(metric)
            br.update(mean_actual_gain=float(raw_gain[m].mean()),
                mean_predicted_gain=float(predicted_gain[m].mean()) if np.isfinite(predicted_gain[m]).all() else None,
                call_rate=float(called[m].mean()) if part != "adaptation_pool" else None,
                final_brier_increase_contribution=float(np.sum(route_error[m])/len(final_rows)) if part == "final_holdout" else None)
            block_rows.append(br)
    dump("partitions", partitions)
    dump("waveform_groups", group_rows)
    dump("blocks", block_rows)
    dump("model_performance", performance)

    # Conditional loss standardization separates a prevalence-composition term
    # from changes of errors within each class; it is not a causal estimate.
    composition = []
    for method, p in (("student", ps), ("expert", pe)):
        dev_m = split.partition.eq("internal_validation").to_numpy()
        test_m = split.partition.eq("final_holdout").to_numpy()
        dev_loss = [float(np.mean((y[dev_m & (y==v)]-p[dev_m & (y==v)])**2)) for v in (0, 1)]
        final_loss = [float(np.mean((y[test_m & (y==v)]-p[test_m & (y==v)])**2)) for v in (0, 1)]
        p_dev, p_final = float(y[dev_m].mean()), float(y[test_m].mean())
        dev_brier, final_brier = float(np.mean((y[dev_m]-p[dev_m])**2)), float(np.mean((y[test_m]-p[test_m])**2))
        class_mix_only = (1-p_final)*dev_loss[0]+p_final*dev_loss[1]
        composition.append(dict(method=method, dev_brier=dev_brier, final_brier=final_brier,
            dev_negative_loss=dev_loss[0], dev_positive_loss=dev_loss[1],
            final_negative_loss=final_loss[0], final_positive_loss=final_loss[1],
            brier_if_only_prevalence_changed=class_mix_only,
            prevalence_composition_term=class_mix_only-dev_brier, within_class_change_term=final_brier-class_mix_only,
            observed_total_change=final_brier-dev_brier))
    dump("class_composition_decomposition", composition)

    features = []
    values = np.column_stack((x, physical))
    for j, name in enumerate((*STATIC_FEATURES, "phi_rad", "c_over_t")):
        reference = values[fit, j]
        q01, q99 = np.quantile(reference, [.01, .99])
        std = max(float(reference.std()), 1e-12)
        for part in PARTS:
            v = values[split.partition.eq(part).to_numpy(), j]
            features.append(dict(feature=name, partition=part, mean=float(v.mean()), std=float(v.std()),
                q01=float(np.quantile(v,.01)), median=float(np.median(v)), q99=float(np.quantile(v,.99)),
                min=float(v.min()), max=float(v.max()), standardized_mean_difference=float((v.mean()-reference.mean())/std),
                outside_fit_minmax_fraction=float(np.mean((v<reference.min())|(v>reference.max()))),
                outside_fit_01_99_fraction=float(np.mean((v<q01)|(v>q99))),
                ks_statistic=float(ks_2samp(reference, v).statistic)))
    dump("feature_distribution", features)
    model = joblib.load(BASE / "mean_router/noto/gain_mean_final_for_future_inference.joblib")
    names = cheap["feature_names"].tolist()
    root_counts = Counter(int(t.tree_.feature[0]) for t in model.estimators_)
    importance = [dict(feature=name, impurity_importance=float(value), root_trees=root_counts[j],
        trees_using_feature=sum(bool(np.any(t.tree_.feature==j)) for t in model.estimators_))
        for j, (name, value) in enumerate(zip(names, model.feature_importances_))]
    importance.sort(key=lambda r:-r["impurity_importance"])
    dump("gain_feature_importance", importance)
    context = []
    pool = archive(FINAL / "noto/gain_pool.npz")
    for g in np.unique(groups[final_rows]):
        previous = pool["groups"]==g
        current = cheap["groups"]==g
        context.append(dict(group=int(g), gain_pool_fraction=float(previous.mean()), final_map_fraction=float(current.mean()),
            global_fixed_unlabelled_fraction=float((groups==g).mean()),
            available_development_rows=int(np.sum(development_mask & (groups==g))),
            available_development_blocks=int(split.loc[development_mask & (groups==g)].spatial_block_id.nunique())))
    dump("context_feature_shift", context)
    distance = cKDTree(xy[fit]).query(xy[final_rows])[0]/1000
    total_increase = float(route_error[final_rows].mean())
    g2_increase = float(np.sum(route_error[(groups==2)&split.partition.eq("final_holdout").to_numpy()])/len(final_rows))
    key = dict(final_gain_training_spatial_blocks=len(np.unique(pool["blocks"])), final_test_spatial_blocks=len(np.unique(cheap["blocks"])),
        base_fit_groups=sorted(fit_groups), unseen_by_base_expert_fraction=float(np.mean([int(g) not in fit_groups for g in groups[final_rows]])),
        route_increase_over_student=total_increase, group2_contribution=g2_increase, group2_fraction_of_route_increase=g2_increase/total_increase,
        final_calls_to_unseen_groups=int(sum(int(g) not in fit_groups for g in groups[final_rows][called[final_rows]])),
        final_calls=int(called[final_rows].sum()), nearest_base_fit_km=dict(min=float(distance.min()), median=float(np.median(distance)), max=float(distance.max())),
        final_group_ids=sorted(map(int,np.unique(groups[final_rows]))))
    dump("key_findings", key)

    # Four-panel local-coordinate map. Data points are shown at their true
    # locations; rectangles are the actual 10 km grid cells, not a coastline.
    fig, axes = plt.subplots(2, 2, figsize=(13, 11), layout="constrained")
    colors = {"adaptation_pool":"#4387b7", "internal_validation":"#e6a236", "final_holdout":"#c6383f",
              "internal_buffer":"#aaa6a3", "buffer":"#535353"}
    all_blocks = np.unique(split.spatial_block_id)
    final_blocks = set(split.loc[split.partition.eq("final_holdout"), "spatial_block_id"])
    for part, color in colors.items():
        m = split.partition.eq(part).to_numpy()
        axes[0,0].scatter(xy[m,0]/1000,xy[m,1]/1000,s=1.5,c=color,rasterized=True,linewidths=0)
    axes[0,0].legend(handles=[Patch(color=c,label=p.replace("_"," ")) for p,c in colors.items()], fontsize=8, loc="lower left")
    axes[0,0].set_title("A. Two nested north-first splits")
    cmap = plt.get_cmap("tab10")
    for g in np.unique(groups):
        m = groups==g
        axes[0,1].scatter(xy[m,0]/1000,xy[m,1]/1000,s=1.5,color=cmap(int(g)),rasterized=True,linewidths=0)
    axes[0,1].legend(handles=[Patch(color=cmap(int(g)),label=f"Group {g}"+(" (unseen in base fit)" if int(g) not in fit_groups else "")) for g in np.unique(groups)],fontsize=8,loc="lower left")
    axes[0,1].set_title("B. Shared waveform groups and final boundary")
    norm_p = Normalize(0,1)
    for block in all_blocks:
        m = split.spatial_block_id.eq(block).to_numpy()
        bx,by = map(int, block.split("_")[-2:])
        prevalence = float(y[m].mean())
        axes[1,0].add_patch(Rectangle((bx*10,by*10),10,10,facecolor=plt.cm.viridis(norm_p(prevalence)),edgecolor="white",linewidth=.7))
        axes[1,0].text(bx*10+5,by*10+5,f"{prevalence:.0%}",ha="center",va="center",fontsize=8,color="white" if prevalence<.5 else "black")
    axes[1,0].set_title("C. Observed positive-label fraction per 10 km block")
    fig.colorbar(plt.cm.ScalarMappable(norm=norm_p,cmap="viridis"),ax=axes[1,0],label="Positive fraction",shrink=.7)
    axes[1,1].scatter(xy[:,0]/1000,xy[:,1]/1000,s=.8,c="#dddddd",rasterized=True,linewidths=0)
    norm_g = TwoSlopeNorm(vmin=-.16,vcenter=0,vmax=.16)
    for block in final_blocks:
        m = split.spatial_block_id.eq(block).to_numpy()
        bx,by = map(int,block.split("_")[-2:])
        delta = float(route_error[m].mean())
        axes[1,1].add_patch(Rectangle((bx*10,by*10),10,10,facecolor=plt.cm.RdBu_r(norm_g(delta)),edgecolor="black",linewidth=.8))
        axes[1,1].text(bx*10+5,by*10+5,f"({bx},{by})\nn={m.sum()}\n{delta:+.3f}",ha="center",va="center",fontsize=8)
    axes[1,1].set_title("D. Final Full-router Brier minus Student (red = worse)")
    fig.colorbar(plt.cm.ScalarMappable(norm=norm_g,cmap="RdBu_r"),ax=axes[1,1],label="Brier increase",shrink=.7)
    for ax in axes.flat:
        for block in final_blocks:
            bx,by = map(int,block.split("_")[-2:])
            ax.add_patch(Rectangle((bx*10,by*10),10,10,fill=False,edgecolor="black",linewidth=1.))
        ax.set(xlim=(np.floor(xy[:,0].min()/10000)*10-2,np.ceil(xy[:,0].max()/10000)*10+2),
            ylim=(np.floor(xy[:,1].min()/10000)*10-2,np.ceil(xy[:,1].max()/10000)*10+2),
            xlabel="Native-grid easting (km)",ylabel="Native-grid northing (km)",aspect="equal")
        ax.grid(alpha=.12)
    fig.suptitle("Noto partition diagnosis | EPSG:6675 | existing predictions only")
    fig.savefig(OUT / "noto_partition_diagnosis.png",dpi=220)
    fig.savefig(OUT / "noto_partition_diagnosis.svg")
    plt.close(fig)
    unchanged(digests)
    unchanged(read(FINAL / "prediction_freeze.json")["files_sha256"])
    write_json(OUT / "verification.json", dict(completed_utc=utc_now(), source_files_unchanged=True,
        saved_final_predictions_unchanged=True, exact_two_stage_split_reproduction=True, no_training_or_split_updates=True,
        key_findings=key))
    print("Diagnostics complete:", OUT, flush=True)
    print(key, flush=True)


if __name__ == "__main__":
    main()

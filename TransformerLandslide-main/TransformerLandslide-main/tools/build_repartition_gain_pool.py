"""Audit fresh base training and build the held-out gain supervision pool."""
from pathlib import Path
import argparse
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits
from src.cross_event import write_json, utc_now
from src.dataset_bundle import sha256_file
from src.computation_gain import observed_gain
from src.parameter_gain import PARAMETER_GAIN_FEATURE_NAMES
from setup_repartition_transfer import OUT, read, EVENTS
from repartition_final_gain import Runtime, archive, projected, check_separation


def audit(dest):
    global_lock = read(OUT / "protocol_lock.json")
    for p, digest in global_lock["protected_sha256"].items():
        assert sha256_file(p) == digest, p
    donor = torch.load(ROOT / "results/ln_repair_interim_20260920T163203/assisted_best_snapshot.pt",
                       map_location="cpu", weights_only=True)["model_state_dict"]
    audits = {}
    for event in EVENTS:
        split = pd.read_csv(dest / "geography/splits" / f"{event}.csv").set_index("array_row_index",drop=False)
        pool = split.loc[split.partition.eq("adaptation_pool"), "array_row_index"].to_numpy()
        expected_opt, expected_sel = train_test_split(pool, test_size=.3,random_state=420,shuffle=True)
        expected_fit, expected_isel = train_test_split(expected_opt,test_size=.2,random_state=420,shuffle=True)
        expected = dict(classifier_optimization=expected_opt,classifier_selection=expected_sel,
            inverse_fit=expected_fit,inverse_selection=expected_isel,
            spatial_evaluation=split.loc[split.partition.eq("internal_validation"),"array_row_index"].to_numpy())
        e, s = (dest / f"base_{arm}/runs" / event for arm in ("expert", "student"))
        receipt=read(dest / "base_retraining" / event / "receipt.json")
        assert receipt["status"]=="complete" and receipt["target_inverse_retrained"]
        assert receipt["target_expert_adaptation_retrained"] and receipt["target_student_retrained"]
        assert not receipt["final_holdout_access"]
        ep, sp = read(e / "protocol.json"), read(s / "protocol.json")
        assert ep["seed"] == sp["seed"] == 420
        assert sha256_file(dest / "geography/splits" / f"{event}.csv") == ep["spatial_split_sha256"]
        assert read(e/"inverse_summary.json")["epochs_completed"]==100
        for folder, checkpoint in ((e,e/"assisted/best.pt"),(s,s/"best.pt")):
            history=read(folder/"history.json")
            assert len(history["loss"])==len(history["val_loss"])==20
            payload=torch.load(checkpoint,map_location="cpu",weights_only=True)
            assert payload["epoch"]==int(np.argmin(history["val_loss"]))
            assert abs(payload["best_loss"]-min(history["val_loss"]))<1e-12
            for name, rows in archive(folder/"split_rows.npz").items():
                np.testing.assert_array_equal(rows,expected[name])
                assert not split.loc[rows].partition.isin(["final_holdout","buffer","internal_buffer"]).any()
            for p,digest in read(folder/"input_identity.json").items():
                assert sha256_file(p)==digest,p
        current=torch.load(e/"assisted/best.pt",map_location="cpu",weights_only=True)["model_state_dict"]
        for name in donor:
            if name.startswith("encoders."):
                torch.testing.assert_close(current[name],donor[name],atol=0,rtol=0)
        for name in ("classifier_optimization","classifier_selection","spatial_evaluation"):
            a,b = (archive(f/f"{name}_predictions.npz") for f in (s,e))
            for key in ("row_indices","sample_ids","labels","parameters"):
                np.testing.assert_array_equal(a[key],b[key])
            np.testing.assert_array_equal(a["row_indices"],expected[name])
        crs=read(dest/"geography/protocol_lock.json")["events"][event]["internal_spatial_summary"]["native_crs"]
        train=split.loc[split.partition.isin(["adaptation_pool","internal_validation"])]
        final=split.loc[split.partition.eq("final_holdout")]
        separation=check_separation(projected(train,crs),projected(final,crs))
        check_separation(projected(split.loc[expected_opt],crs),projected(split.loc[expected["spatial_evaluation"]],crs))
        audits[event]=dict(status="verified",inverse_epochs=100,expert_epochs=20,student_epochs=20,
            seed=420,new_split_exact=True,source_encoder_exact=True,checkpoints_use_own_selection_only=True,
            final_rows_excluded_from_all_training=True,minimum_training_final_rectangle_distance_m=separation,
            gain_rows=len(expected["spatial_evaluation"]),training_receipt=receipt)
    write_json(dest/"base_retraining_verification.json",dict(passed=True,checked_utc=utc_now(),events=audits,
        new_spatial_partitions=True,source_weights_unchanged=True,final_holdout_labels_not_interpreted=True))


def build(dest):
    audit(dest)
    config, baseline=read(dest/"final_config.json"),read(dest/"baseline_config.json")
    folder=dest/"mean_router"
    folder.mkdir(exist_ok=False)
    for event in EVENTS:
        output=folder/event
        output.mkdir()
        split=pd.read_csv(dest/"geography/splits"/f"{event}.csv").set_index("array_row_index",drop=False)
        s,e=(archive(dest/f"base_{arm}/runs"/event/"spatial_evaluation_predictions.npz") for arm in ("student","expert"))
        rows=s["row_indices"]
        assert split.loc[rows].partition.eq("internal_validation").all()
        crs=read(dest/"geography/protocol_lock.json")["events"][event]["internal_spatial_summary"]["native_crs"]
        xy=projected(split.loc[rows],crs)
        runtime=Runtime(config,baseline,event,rows)
        physical,student,features,times=runtime.common(xy)
        np.testing.assert_array_equal(runtime.ids,s["sample_ids"])
        np.testing.assert_allclose(physical,s["parameters"],atol=3e-6,rtol=2e-5)
        np.testing.assert_allclose(student,s["probabilities"],atol=3e-6,rtol=2e-5)
        assert features.shape==(len(rows),25)
        np.savez_compressed(output/"cheap_features.npz",row_indices=rows,sample_ids=runtime.ids,
            features=features,feature_names=np.asarray(PARAMETER_GAIN_FEATURE_NAMES),
            physical_parameters=physical,xy=xy,groups=runtime.groups,
            blocks=split.loc[rows].spatial_block_id.to_numpy(dtype=str))
        profile=read(ROOT/"results/original_student_gain_20260921"/event/"cost_profile.json")
        old_setup=dict(profile["setup_ms"])
        median=float(np.median(list(old_setup.values())))
        # Same predeclared missing-group cost rule as the earlier final experiment.
        for group in range(len(runtime.waves)):
            profile["setup_ms"].setdefault(str(group),median)
        write_json(output/"cost_profile.json",profile)
        write_json(output/"cost_provenance.json",dict(old_setup_ms=old_setup,unknown_group_setup_ms=median,
            calibration_source=str(ROOT/"results/original_student_gain_20260921"/event/"cost_profile.json"),
            rule="historical event median; no test labels or expert predictions"))
        target=observed_gain(s["labels"],s["probabilities"],e["probabilities"])
        start=time.perf_counter()
        model=ExtraTreesRegressor(**baseline["gain_model"]).fit(features,target)
        fit_ms=(time.perf_counter()-start)*1000
        joblib.dump(model,output/"gain_mean_final_for_future_inference.joblib")
        runtime.verify()
        write_json(output/"preparation.json",dict(created_utc=utc_now(),rows=len(rows),feature_dimensions=25,
            full_gain_fit_ms=fit_ms,common_inference_ms=times,cheap_features_contain_no_labels_or_expert_output=True,
            fresh_cpu_base_probabilities_match_training_archive=True,final_holdout_access=False))
        print(f"[{event}] new gain pool {len(rows)} rows and full mean reference fitted; final labels untouched",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--seed",type=int,required=True)
    args=parser.parse_args()
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    with threadpool_limits(2):
        build(OUT/f"split_{args.seed}")

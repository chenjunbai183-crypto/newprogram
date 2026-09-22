"""Import the verified QGIS release into an indexed waveform dataset by unit_id.

Default is read-only validation. --apply backs up every existing file it changes.
Waveform banks, waveform indices, labels, sample indices, and Nepal data are never
rewritten. New experiment profiles have separate checkpoint destinations.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
TRANSFORMER = PROJECT / "TransformerLandslide-main/TransformerLandslide-main"
SOURCE = Path("D:/code/new-real/Dataset/qgis_nepal_alignment/output/20260915T101710710098Z_compute")
FEATURES = ["Est_m", "Nrt_m", "HC_m", "VC_m", "Slp_m", "Prc_m", "NDVI_m",
            "PGA_Usgs", "Sand_m", "Silt_m", "Clay_m", "Bdod_m"]
CHANGED = [0, 1, 4, 5, 8, 9, 10]
RETAINED = [2, 3, 6, 7, 11]
RELEASE = "qgis-static-aligned-20260915"
REGIONS = {"noto": "noto", "Kaikōura": "kaikoura"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        return reader.fieldnames, list(reader)


def verify_checksums(root):
    actual = {}
    for line in (root / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
        expected, relative = line.split("  ", 1)
        path = (root / relative).resolve()
        require(path.is_relative_to(root.resolve()), f"Unsafe checksum path: {relative}")
        actual[relative] = digest(path)
        require(actual[relative] == expected, f"Checksum mismatch: {relative}")
        print(f"SHA256 verified: {relative}", flush=True)
    return actual


def verify_bank(root, region, index_rows, metadata):
    folder = root / region
    bank = np.load(folder / "waveform_bank.npy", mmap_mode="r", allow_pickle=False)
    indices = np.load(folder / "waveform_index.npy", mmap_mode="r", allow_pickle=False)
    storage = metadata["datasets"][region]["waveform_storage"]
    require(list(bank.shape) == storage["stored_shape"], f"{region}: bank shape")
    require(indices.shape == (len(index_rows),) and indices.dtype == np.uint8, f"{region}: index contract")
    require(int(indices.max()) < len(bank), f"{region}: out of range waveform index")
    require(np.isfinite(bank).all(), f"{region}: nonfinite waveform")
    counts = np.bincount(indices, minlength=len(bank))
    record_ids = np.array([row["waveform_record_id"] for row in index_rows])
    for entry in storage["waveform_bank_records"]:
        k = entry["waveform_index"]
        require(hashlib.sha256(bank[k].tobytes()).hexdigest() == entry["row_bytes_sha256"], f"{region}: bank bytes {k}")
        require(int(counts[k]) == entry["assigned_samples"], f"{region}: bank counts {k}")
        require(set(record_ids[indices == k]) == set(entry["waveform_record_ids"]), f"{region}: station mapping {k}")
    return {"shape": list(bank.shape), "index_shape": list(indices.shape), "index_dtype": str(indices.dtype),
            "bank_assignment_counts": counts.tolist(), "all_samples_match_waveform_record_ids": True,
            "all_bank_row_hashes_verified": True, "waveforms_expanded": False}


def preflight(root, source):
    metadata = read_json(root / "metadata.json")
    require([x["name"] for x in metadata["static_feature_columns"]] == FEATURES, "Column contract mismatch")
    independent = read_json(source / "independent_verification.json")
    plans, report = {}, {"release": RELEASE, "source_run": str(source), "target": str(root), "regions": {}}
    report["before_sha256"] = verify_checksums(root)
    for region, source_name in REGIONS.items():
        src = source / source_name
        manifest = read_json(src / "manifest.json")
        require(independent[source_name]["passed"] and not manifest["failures"], f"{region}: source verification")
        require(manifest["columns"] == FEATURES, f"{region}: source columns")
        outputs = {Path(item["path"]).name: item["sha256"] for item in manifest["outputs"]}
        for name in ("sample_candidates.csv", "covars_nepal_candidate.npy"):
            require(digest(src / name) == outputs[name], f"{region}: source hash {name}")
        fields, target_rows = read_rows(root / region / "sample_index.csv")
        _, candidate_rows = read_rows(src / "sample_candidates.csv")
        n = len(target_rows)
        require(n == manifest["rows"] == len(candidate_rows), f"{region}: sample count")
        for rows in (target_rows, candidate_rows):
            require(all(int(row["array_row_index"]) == i for i, row in enumerate(rows)), f"{region}: row sequence")
            require(len({row["unit_id"] for row in rows}) == n, f"{region}: duplicate unit_id")
        source_lookup = {row["unit_id"]: i for i, row in enumerate(candidate_rows)}
        require(set(source_lookup) == {row["unit_id"] for row in target_rows}, f"{region}: unmatched unit_id")
        mapping = np.array([source_lookup[row["unit_id"]] for row in target_rows], dtype=np.int64)
        for i, row in enumerate(target_rows):
            source_row = candidate_rows[int(mapping[i])]
            for field in fields:
                if field != "array_row_index":
                    require(row[field] == source_row[field], f"{region}: identity mismatch {i}/{field}")
        old = np.load(root / region / "covars_extended.npy", allow_pickle=False)
        candidate_source = np.load(src / "covars_nepal_candidate.npy", allow_pickle=False)
        new = candidate_source[mapping].copy()
        require(old.shape == new.shape == (n, 12) and old.dtype == new.dtype == np.float32, f"{region}: static contract")
        require(np.isfinite(old).all() and np.isfinite(new).all(), f"{region}: nonfinite static input")
        csv_values = np.array([[row[f"candidate_{column}"] for column in FEATURES] for row in candidate_rows], dtype=np.float32)
        require(np.array_equal(csv_values.view(np.uint32), candidate_source.view(np.uint32)), f"{region}: candidate CSV/NPY mismatch")
        require(np.array_equal(old[:, RETAINED].view(np.uint32), new[:, RETAINED].view(np.uint32)), f"{region}: retained columns differ")
        original = source.parents[2] / region
        for name in ("covars_extended.npy", "labels.npy", "sample_index.csv"):
            require(digest(original / name) == manifest["input_file_sha256"][name], f"{region}: original source changed {name}")
        source_labels = np.load(original / "labels.npy", allow_pickle=False)
        labels = np.load(root / region / "labels.npy", allow_pickle=False)
        require(np.array_equal(source_labels[mapping], labels), f"{region}: labels differ by ID")
        # Require current target to be the original version or this exact release.
        original_static = np.load(original / "covars_extended.npy", allow_pickle=False)[mapping]
        require(np.array_equal(old.view(np.uint32), original_static.view(np.uint32)) or
                np.array_equal(old.view(np.uint32), new.view(np.uint32)), f"{region}: unrelated static edits need review")
        interface = TRANSFORMER / "data_interfaces" / region
        columns, table = read_rows(interface / "pinn_features.csv")
        expected_ids = np.array([f"{region}:{row['unit_id']}" for row in target_rows])
        require(np.array_equal(np.load(interface / "sample_ids.npy", allow_pickle=False), expected_ids), f"{region}: interface IDs")
        require(len(table) == n and len({row['sample_id'] for row in table}) == n, f"{region}: interface rows")
        table_lookup = {row["sample_id"]: row for row in table}
        require(set(table_lookup) == set(expected_ids), f"{region}: interface unmatched IDs")
        ordered_table = [table_lookup[sample_id] for sample_id in expected_ids]
        require(all(int(row["Landslide"]) == int(labels[i]) for i, row in enumerate(ordered_table)), f"{region}: interface labels")
        current_table = np.array([[row[col] for col in FEATURES] for row in ordered_table], dtype=np.float32)
        require(np.array_equal(current_table.view(np.uint32), old.view(np.uint32)), f"{region}: interface differs before update")
        stats = {}
        for j, name in enumerate(FEATURES):
            stats[name] = {"changed_rows": int(np.count_nonzero(old[:, j].view(np.uint32) != new[:, j].view(np.uint32))),
                           "old_mean": float(np.mean(old[:, j], dtype=np.float64)), "new_mean": float(np.mean(new[:, j], dtype=np.float64)),
                           "min": float(new[:, j].min()), "max": float(new[:, j].max()), "missing": 0}
        report["regions"][region] = {"rows": n, "identity_join": "unit_id", "reordered_rows": int(np.count_nonzero(mapping != np.arange(n))),
            "all_identity_fields_match": True, "labels_match_source_by_id": True, "static_shape": list(new.shape), "static_dtype": str(new.dtype),
            "candidate_sha256": outputs["covars_nepal_candidate.npy"], "source_manifest_sha256": digest(src / "manifest.json"),
            "source_candidate_csv_sha256": outputs["sample_candidates.csv"], "changed_columns": [FEATURES[j] for j in CHANGED],
            "retained_columns": [FEATURES[j] for j in RETAINED], "features": stats,
            "waveforms": verify_bank(root, region, target_rows, metadata), "precipitation_boundaries": manifest["precipitation_boundaries"]}
        plans[region] = {"new": new, "manifest": manifest, "mapping": mapping, "table_columns": columns, "table": ordered_table,
                         "source": src, "ids": expected_ids}
        print(f"Preflight passed: {region}; {n:,} matched sample IDs; {len(CHANGED)} updated columns", flush=True)
    return metadata, plans, report


def updated_readme(text):
    replacements = {
        "版本：2026-09-14（无损波形索引版）": "版本：2026-09-15（QGIS 静态特征同步＋无损波形索引版）",
        "此次只改变两地的波形存储方式，样本顺序、波形精度、静态特征、标签和 CSV 原有字段值均保持不变。":
            "2026-09-15 按 unit_id 导入已验证的 QGIS 静态特征结果：更新 Est_m、Nrt_m、Slp_m、Prc_m、Sand_m、Silt_m、Clay_m。样本顺序、共享波形库、波形索引、标签、样本 CSV 及另外五列保持不变。",
        "静态特征和标签文件仍为原文件。": "两地静态特征已同步本次 QGIS 结果，标签文件仍为原文件。",
        "| 5 | Prc_m | 震前 30 个日历日累计降水 | mm，CHIRPS v2.0 Final；必须 30 天均有效 |":
            "| 5 | Prc_m | 从 UTC 主震日向前回溯三个日历月的累计降水 | mm，CHIRPS v2.0 Final；本次两地均为 92 个完整日，逐像元必须全部有效 |",
        "g/kg，0–30 cm 深度加权": "g/kg，0–200 cm 六层厚度加权",
        "土壤三个深度 0–5、5–15、15–30 cm 的权重分别为 5、10、15，再除以 30。":
            "砂、粉、黏粒采用 0–5、5–15、15–30、30–60、60–100、100–200 cm 六层，厚度权重为 5、10、15、30、40、100，再除以 200；原生像元六层均有效后才计算。Bdod_m 单独保留 0–30 cm 的三层权重 5、10、15，再除以 30。",
        "上述土壤、曲率、降水和 NDVI 向格网赋值均采用相交面积加权及至少 95% 有效覆盖要求。":
            "本次 Est_m、Nrt_m、Slp_m 沿用原中心差分导数，改用原生像元与 100 m 格网的相交面积均值；土壤纹理与累计降水也采用相交面积加权，至少 95% 有效覆盖。HC_m、VC_m、NDVI_m、PGA_Usgs、Bdod_m 保留原数值与处理定义。",
        "noto **2023-12-02—2023-12-31**；Kaikōura **2016-10-14—2016-11-12**":
            "noto **2023-10-01—2023-12-31**；Kaikōura **2016-08-13—2016-11-12**（均为 UTC 日期、含首尾，不含主震日）",
        "两地已有有效数值未因补缺再次改写。": "两地已有有效 NDVI 数值在本次同步中未改写。",
    }
    for old, new in replacements.items():
        require(old in text, f"README context absent: {old[:45]}")
        text = text.replace(old, new)
    text += ("\n\n## 9. 2026-09-15 静态特征同步记录\n\n"
             "当前版本为 `qgis-static-aligned-20260915`。来源为 QGIS 输出 `20260915T101710710098Z_compute`；"
             "源文件 SHA-256、逐样本匹配与各列更新记录保存在 `metadata.json` 的 `static_alignment` 及各地区 `static_update`。"
             "本次未重新筛选样本；样本资格筛选来自历史版本，Slp_m 更新后不重新施加旧的坡度筛选阈值。"
             "采用用户确认的现有 Nepal 数值和可获得的补齐结果进行实验，原始 Nepal 未知定义不再作为准备实验的阻塞项。\n\n"
             "MLP-PINN 的当前特征表也已同步。项目根目录 `data_alignment` 保存备份、同步脚本和检查报告；"
             "新实验配置位于 Transformer 工程 `params/datasets_aligned_20260915`。数据变更后应重新拟合标准化与参数反演，"
             "使用新配置的独立输出路径保存新结果。历史 `waveform_compaction.json` 仍描述 2026-09-14 的波形压缩验证，"
             "其中历史静态文件哈希不代表本次静态数据。\n")
    return text


def apply_update(root, source, metadata, plans, report):
    now = datetime.now(timezone.utc)
    run = PROJECT / "data_alignment" / now.strftime("%Y%m%dT%H%M%S%fZ")
    stage, backup = run / "staged", run / "backup"
    stage.mkdir(parents=True)
    write_json(run / "preflight.json", report)
    shutil.copy2(Path(__file__), run / "sync_qgis_static.py")
    replacements = {}

    def staged(path):
        path = path.resolve()
        require(path.is_relative_to(PROJECT), "Target outside project")
        temp = stage / path.relative_to(PROJECT)
        temp.parent.mkdir(parents=True, exist_ok=True)
        replacements[path] = temp
        return temp

    metadata["static_updated_utc"] = now.isoformat()
    metadata["static_release"] = RELEASE
    metadata["all_sample_values_bitwise_unchanged"] = False
    metadata["waveform_and_label_values_bitwise_unchanged"] = True
    metadata["static_alignment"] = {
        "source_run": str(source), "join_key": "region + unit_id", "target_order": "existing array_row_index",
        "updated_columns": [FEATURES[j] for j in CHANGED], "retained_columns": [FEATURES[j] for j in RETAINED],
        "nepal_values_preserved": True, "shared_waveform_storage_preserved": True,
        "reference_policy": "Use current Nepal data and verified available QGIS candidates as requested by the user.",
        "complete_original_nepal_semantic_equivalence_verified": False, "experiment_ready_under_accepted_definitions": True,
        "source_independent_verification_sha256": digest(source / "independent_verification.json"), "sync_report": str(run / "alignment_report.json")}
    metadata["static_feature_columns"][5]["meaning_zh"] = "从 UTC 主震日向前回溯三个日历月的完整日累计降水"
    for j in (8, 9, 10):
        metadata["static_feature_columns"][j]["noto_kaikoura_depth_cm"] = [0, 200]
    metadata["static_feature_columns"][11]["noto_kaikoura_depth_cm"] = [0, 30]
    for region, plan in plans.items():
        folder = root / region
        new, manifest = plan["new"], plan["manifest"]
        np.save(staged(folder / "covars_extended.npy"), new, allow_pickle=False)
        ds = metadata["datasets"][region]
        ds["preceding_static_release"] = ds.get("static_release", ds["preceding_static_release"])
        ds["static_release"] = RELEASE
        ds["feature_extrema"] = {"min": new.min(0).tolist(), "max": new.max(0).tolist()}
        dates = manifest["precipitation_boundaries"]
        ds["precipitation"] = {"product": "CHIRPS v2.0 Final", "unit": "mm", "policy": manifest["precipitation_policy"],
            "statistic": "sum of all complete daily fields from UTC event date minus three calendar months through previous day",
            "dates": [dates["start_inclusive"], dates["end_inclusive"]], "number_of_days": dates["number_of_days"],
            "date_basis": "UTC", "native_pixel_requires_all_days": True, "empirical_rescaling": False}
        ds["soil"] = {"product": "SoilGrids mean", "texture": {
            "columns": ["Sand_m", "Silt_m", "Clay_m"], "depth_cm": [0, 200], "unit": "g/kg",
            "depth_intervals_cm": [[0, 5], [5, 15], [15, 30], [30, 60], [60, 100], [100, 200]],
            "depth_weights": [5, 10, 15, 30, 40, 100], "weight_divisor": 200, "native_pixel_requires_all_depths": True},
            "bulk_density": {"column": "Bdod_m", "depth_cm": [0, 30], "unit": "cg/cm3",
            "depth_intervals_cm": [[0, 5], [5, 15], [15, 30]], "depth_weights": [5, 10, 15], "weight_divisor": 30,
            "action": "preserved original values"}}
        ds["terrain_update"] = {"columns": ["Est_m", "Nrt_m", "Slp_m"],
            "derivatives": "original central-difference formulation retained",
            "aggregation": "native 30m pixel intersection area mean over original 100m cells", "minimum_valid_area_fraction": 0.95}
        ds["selection_revision_note"] = "Original sample membership retained; revised features do not trigger sample reselection."
        ds["static_update"] = {"source_candidate": str(plan["source"] / "covars_nepal_candidate.npy"),
            "source_candidate_sha256": report["regions"][region]["candidate_sha256"],
            "source_manifest_sha256": report["regions"][region]["source_manifest_sha256"],
            "column_status": manifest["column_status"], "source_inputs_sha256": manifest["input_file_sha256"],
            "all_12_values_finite": True, "matching_rows": len(new), "retained_columns_bitwise_verified": True}
        output = staged(TRANSFORMER / "data_interfaces" / region / "pinn_features.csv")
        with output.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=plan["table_columns"])
            writer.writeheader()
            for i, original_row in enumerate(plan["table"]):
                row = original_row.copy()
                for j, name in enumerate(FEATURES):
                    row[name] = str(float(new[i, j]))
                writer.writerow(row)
        # Keep compact provenance next to the backups, outside the minimal dataset.
        for name in ("manifest.json", "soil_sources.json", "precipitation_sources.json", "terrain_source.json"):
            destination = run / "source_provenance" / region / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(plan["source"] / name, destination)
    write_json(staged(root / "metadata.json"), metadata)
    staged(root / "README.md").write_text(updated_readme((root / "README.md").read_text(encoding="utf-8")), encoding="utf-8")

    profile_dir = TRANSFORMER / "params/datasets_aligned_20260915"
    report["experiment_profiles"] = {}
    for region in metadata["folders"]:
        output = TRANSFORMER / "checkpoints/dataset_system_aligned_20260915" / region
        baseline = read_json(TRANSFORMER / "params/datasets" / f"{region}_baseline.json")
        assisted = read_json(TRANSFORMER / "params/datasets" / f"{region}_assisted.json")
        for mode, config in (("baseline", baseline), ("assisted", assisted)):
            config["trainparam"]["ckpt"] = str(output / mode / "best.pt")
            if mode == "assisted":
                config["dataprepinargs"]["geotechnical"] = str(output / "physical_parameters.npz")
            write_json(staged(profile_dir / f"{region}_{mode}.json"), config)
        system = read_json(TRANSFORMER / "params/datasets" / f"{region}_system.json")
        system["baseline_params"] = str(profile_dir / f"{region}_baseline.json")
        system["output_dir"] = str(output)
        system.setdefault("inverse", {}).setdefault("preprocessing", {})["include_lithology"] = False
        write_json(staged(profile_dir / f"{region}_system.json"), system)
        report["experiment_profiles"][region] = {"baseline": str(profile_dir / f"{region}_baseline.json"),
            "system": str(profile_dir / f"{region}_system.json"), "output": str(output),
            "include_lithology": False, "reason": "Current three-region inputs contain the documented 12 numeric features and no GLG."}

    # Stage checksums using the existing fully verified manifest for unchanged files.
    final_hashes = report["before_sha256"].copy()
    for path, temp in replacements.items():
        if path.is_relative_to(root):
            final_hashes[path.relative_to(root).as_posix()] = digest(temp)
    staged(root / "SHA256SUMS.txt").write_text("".join(f"{h}  {name}\n" for name, h in sorted(final_hashes.items())), encoding="utf-8")

    # Reserve interface metadata for the live loader signatures after commit.
    for name in ("dataset_binding.json", "dataset_hash_validation.json"):
        staged(TRANSFORMER / "data_interfaces" / name)
    report["backup_root"] = str(backup)
    report["modified_files"] = [str(x) for x in replacements]
    existed = {}
    for path in replacements:
        existed[path] = path.exists()
        if path.exists():
            dst = backup / path.relative_to(PROJECT)
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, dst)
    write_json(run / "replacement_plan.json", {"project_root": str(PROJECT), "targets": [
        {"path": str(p), "existed": existed[p], "backup": str(backup / p.relative_to(PROJECT)) if existed[p] else None}
        for p in replacements]})
    committed = []
    try:
        for path, temp in replacements.items():
            if not temp.exists():
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            os.replace(temp, path)
            committed.append(path)
        sys.path.insert(0, str(TRANSFORMER))
        from src.dataset_bundle import EarthquakeBundle
        binding_path = TRANSFORMER / "data_interfaces/dataset_binding.json"
        binding = read_json(binding_path)
        binding["static_release"] = RELEASE
        binding["updated_utc"] = now.isoformat()
        binding["alignment_report"] = str(run / "alignment_report.json")
        for entry in binding["regions"]:
            bundle = EarthquakeBundle(root, entry["region"])
            entry.update(bundle.report())
            entry["source_signature"] = bundle.signature()
            entry["aligned_experiment_profiles"] = report["experiment_profiles"][entry["region"]]
            entry["inverse_ready_numeric_only"] = True
        write_json(replacements[binding_path], binding)
        os.replace(replacements[binding_path], binding_path)
        committed.append(binding_path)
        actual = verify_checksums(root)
        protected = [name for name in report["before_sha256"] if name not in
                     ("README.md", "metadata.json", "noto/covars_extended.npy", "Kaikōura/covars_extended.npy")]
        require(all(actual[name] == report["before_sha256"][name] for name in protected), "Protected dataset file changed")
        report["after_sha256"] = actual
        report["protected_dataset_files_bitwise_unchanged"] = protected
        report["verified_utc"] = datetime.now(timezone.utc).isoformat()
        report["passed"] = True
        validation_path = TRANSFORMER / "data_interfaces/dataset_hash_validation.json"
        write_json(replacements[validation_path], {"dataset_root": str(root), "static_release": RELEASE,
            "all_listed_files_match": True, "verified_file_count": len(actual), "files": list(actual), "sha256": actual,
            "verified_utc": report["verified_utc"], "scope": "Full file reads before and after update, including Nepal waveform file."})
        os.replace(replacements[validation_path], validation_path)
        committed.append(validation_path)
        write_json(run / "alignment_report.json", report)
        write_json(PROJECT / "data_alignment/latest.json", {"run_directory": str(run), "report": str(run / "alignment_report.json"), "release": RELEASE})
        print(f"UPDATE PASSED: {run}", flush=True)
        return run
    except BaseException:
        for path in reversed(committed):
            if existed[path]:
                shutil.copy2(backup / path.relative_to(PROJECT), path)
            else:
                path.unlink(missing_ok=True)
        write_json(run / "failure.json", {"status": "rolled_back", "committed_files_restored": [str(p) for p in committed]})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    root, source = (PROJECT / "Dataset").resolve(), args.source.resolve()
    metadata, plans, report = preflight(root, source)
    if args.apply:
        require(metadata.get("static_release") != RELEASE, "This exact release is already installed; run its verification script instead.")
        apply_update(root, source, metadata, plans, report)
    else:
        print(json.dumps({"preflight_passed": True, "regions": list(plans), "writes": False}))


if __name__ == "__main__":
    main()

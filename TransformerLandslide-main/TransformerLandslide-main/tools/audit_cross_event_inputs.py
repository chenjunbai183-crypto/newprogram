"""Read-only input provenance audit; target labels are restricted to locked development rows."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys
import unicodedata
import xml.etree.ElementTree as ET
import zipfile

import geopandas as gpd
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.cross_event import write_csv, write_json
from src.dataset_bundle import STATIC_FEATURES, sha256_file


def audit_nepal(data_root, legacy_root, output):
    """Reconstruct the documented spatial join in memory, never overwrite source data."""
    points_path = legacy_root / "InputData/stations.shp"
    polygons_path = legacy_root / "NepalEqUSGSGallen.gpkg"
    points = gpd.read_file(points_path)
    polygons = gpd.read_file(polygons_path)
    if points.crs != polygons.crs:
        points = points.to_crs(polygons.crs)
    joined = gpd.sjoin(points, polygons[["geometry", *STATIC_FEATURES]], how="left", predicate="within")
    if len(joined) != len(points) or not np.array_equal(joined.index, points.index):
        raise AssertionError("Spatial join is not one row per original sample in original order.")
    raw = joined[list(STATIC_FEATURES)].to_numpy(dtype=np.float32)
    medians = np.nanmedian(raw, axis=0)
    reconstructed = np.where(np.isnan(raw), medians, raw)
    delivered = np.load(data_root / "Nepal/covars_extended.npy", allow_pickle=False)
    np.testing.assert_array_equal(reconstructed, delivered)
    index = pd.read_csv(data_root / "Nepal/sample_index.csv")
    np.testing.assert_array_equal(index.original_row_index, np.arange(len(points)))
    np.testing.assert_array_equal(index.unit_id, points.stcode)
    missing = np.isnan(raw).any(axis=1)
    labels = np.load(data_root / "Nepal/labels.npy", allow_pickle=False).reshape(-1)
    missing_rows = pd.DataFrame({"array_row_index": np.flatnonzero(missing),
                                "sample_id": "Nepal:" + index.loc[missing, "unit_id"],
                                "label": labels[missing]})
    missing_rows.to_csv(output / "nepal_static_imputed_rows.csv", index=False, encoding="utf-8-sig")
    # This is an upstream data fact, not a new fitted transformation.
    record = {"source_points": str(points_path), "source_polygons": str(polygons_path),
              "source_polygon_count": len(polygons), "samples": len(points),
              "join": "point within slope-unit polygon; same original row order",
              "reconstructed_float32_array_exactly_matches_delivered": True,
              "maximum_absolute_difference": float(np.max(np.abs(reconstructed - delivered))),
              "upstream_missing_fill": "per-column median over all matched original source rows",
              "imputed_rows": int(missing.sum()), "imputed_fraction": float(missing.mean()),
              "imputed_label_counts": {str(y): int(np.sum(missing & (labels == y))) for y in (0, 1)},
              "missing_count_by_column": dict(zip(STATIC_FEATURES, np.isnan(raw).sum(0).tolist())),
              "imputation_medians": dict(zip(STATIC_FEATURES, medians.tolist())),
              "feature_definition_evidence": "local PINN paper pages 9-10 documents three-month precipitation and top-2m soil texture; original extraction rasters/scripts are still needed to establish exact units, dates, product and whether stored Prc_m follows that definition",
              "new_preprocessing_fit_calls": 0, "reconstruction_is_audit_only": True}
    write_json(output / "nepal_static_provenance.json", record)
    return record, [points_path, points_path.with_suffix(".dbf"), points_path.with_suffix(".prj"), polygons_path,
                    legacy_root / "landslide prediction.pdf"]


def archive_time_audit(output):
    path = ROOT / "migration/original_sources.zip"
    with zipfile.ZipFile(path) as archive:
        notebook = json.loads(archive.read("PlotExplanations.ipynb"))
        sources = ["".join(cell.get("source", [])) for cell in notebook["cells"]]
        dt_cells = [{"cell_index": i, "source": cell} for i, cell in enumerate(sources)
                    if re.search(r"\bdt\s*=", cell)]
        declared_dt = float(re.search(r"\bdt\s*=\s*([0-9.]+)", dt_cells[0]["source"]).group(1))
        configuration = json.loads(archive.read("params/paramsFilter.json"))
        filter_code = archive.read("src/preparedata.py").decode("utf-8")
        relevant = [{"line": i, "text": line} for i, line in enumerate(filter_code.splitlines(), 1)
                    if any(s in line for s in ("max_freq =", "signal.butter", 'dataparam["dt"]'))]
        original_filter_dt = configuration["dataprepinargs"]["dt"]
        entries = {name: hashlib.sha256(archive.read(name)).hexdigest()
                   for name in ("PlotExplanations.ipynb", "params/paramsFilter.json", "src/preparedata.py")}
    record = {"archive": str(path), "entry_sha256": entries, "notebook_dt_s": declared_dt,
              "notebook_implied_sample_rate_hz": 1 / declared_dt,
              "notebook_implied_6513_first_to_last_s": 6512 * declared_dt,
              "delivered_metadata_dt_s": .01, "target_6513_first_to_last_s": 65.12,
              "duration_ratio": declared_dt / .01, "original_filter_config_dt_s": original_filter_dt,
              "twenty_times_filter_config_dt_matches_notebook": bool(np.isclose(20 * original_filter_dt, declared_dt)),
              "notebook_evidence": dt_cells, "filter_code_evidence": relevant,
              "assessment": "documented source time-axis conflict; actual tensor dt not conclusively established without original time vector/generation chain",
              "caution": "The factor 20 in a normalized Butterworth cutoff is evidence of an old time/filter convention, not proof of a particular decimation factor.",
              "source_or_target_waveforms_modified": False}
    write_json(output / "source_time_axis_conflict.json", record)
    return record, [path]


def audit_waves(data_root, construction_root, source_output, output):
    meta = json.loads((data_root / "metadata.json").read_text(encoding="utf-8"))
    records, provenance, paths = [], {}, []
    expected = {"noto": "JP_20240101_NOTO", "Kaikōura": "NZ_20161113_KAIKOURA"}
    for event, folder in (("noto", "noto"), ("Kaikōura", "kaikoura")):
        development = pd.read_csv(source_output / "predictions" / f"{event}_development.csv")
        index_path = construction_root / f"processed/waveform_pairing_20260912/{folder}/Data/InputData/waveform_bank_index.csv"
        bank = pd.read_csv(index_path).query("profile == 'common_lowband'").set_index("record_id")
        paths.append(index_path)
        for record_id in sorted(development.waveform_record_id.unique()):
            station = meta["datasets"][event]["waveform_records"][record_id]
            row = bank.loc[record_id]
            if row.event_id != expected[event] or row.station_id != station["station_id"]:
                raise AssertionError("Event/station provenance mismatch.")
            npz_path = Path(row.arrays_path)
            digest = sha256_file(npz_path)
            if digest != row.npz_sha256 or digest != station["source_npz_sha256"]:
                raise AssertionError("Paired station source differs from delivered waveform provenance.")
            with np.load(npz_path, allow_pickle=False) as archive:
                raw_meta = json.loads(str(archive["metadata_json"].item()))
                time_s = archive["time_s"]
                source_dt = float(time_s[1] - time_s[0])
            paths.append(npz_path)
            group = development.loc[development.waveform_record_id == record_id]
            provenance[record_id] = {"event": event, "source_arrays": str(npz_path), "source_metadata": raw_meta,
                                     "delivered_station": station}
            records.append({"event": event, "event_id": row.event_id, "station_id": row.station_id,
                            "record_id": record_id, "development_samples": len(group),
                            "original_quantity": raw_meta.get("quantity"), "original_units": raw_meta.get("original_units", raw_meta.get("units")),
                            "axes": raw_meta.get("axes"), "output_quantity": "velocity", "output_units": "m/s",
                            "filter_band_hz": json.dumps(raw_meta.get("filter_band_hz")),
                            "processing": raw_meta.get("processing"), "velocity_origin": raw_meta.get("velocity_origin"),
                            "source_product_dt_s": source_dt, "source_product_hz": 1 / source_dt,
                            "delivered_dt_s": 1 / station["sample_rate_hz"], "samples": station["samples"],
                            "first_to_last_s": (station["samples"] - 1) / station["sample_rate_hz"],
                            "window_start_utc": station["window_start_utc"],
                            "window_start_offset_in_300s_product": station["window_start_offset_in_source_s"],
                            "source_npz_sha256_verified": True, "valid_fraction": station["valid_fraction"],
                            "retained_acceleration_energy_fraction": station["retained_acceleration_energy_fraction"],
                            "station_distance_p50_km": float(group.station_distance_km.median()),
                            "station_distance_p95_km": float(group.station_distance_km.quantile(.95)),
                            "station_distance_max_km": float(group.station_distance_km.max()),
                            "local_waveform_simulation": False, "distance_amplitude_correction": False,
                            "assignment": "nearest qualifying station within 100 km"})
    write_csv(output / "waveform_audit.csv", records)
    write_json(output / "waveform_provenance.json", provenance)
    return records, paths


def audit_labels(construction_root, source_output, output):
    paths = [construction_root / "scripts/label_spatial_dataset.py",
             construction_root / "scripts/supplement_soils_and_negatives.py"]
    noto = construction_root / "raw/noto/20240101noto_landslidepolygon.gpkg"
    inventory = gpd.read_file(noto, layer="landslidepolygon", columns=["code"], ignore_geometry=True)
    january_evidence = []
    for path in sorted((construction_root / "raw/noto/imagery").rglob("2024*.txt")):
        try:
            content = path.read_text(encoding="utf-8-sig")
        except UnicodeDecodeError:
            content = path.read_text(encoding="cp932")
        if "令和6年能登半島地震" not in unicodedata.normalize("NFKC", content):
            raise AssertionError(f"Unexpected January label source: {path}")
        january_evidence.append({"path": str(path), "first_lines": content.splitlines()[:7]})
        paths.append(path)
    if len(january_evidence) != 5:
        raise AssertionError("Expected the five documented January aerial-interpretation releases.")
    paths += sorted((construction_root / "raw/noto/imagery").rglob("*.geojson"))
    paths.append(noto)
    v3 = construction_root / "raw/kaikoura/inventory/selected_v3"
    sources = []
    for name in ("GNS_2016KaikouraEQ_LandslideSourceArea_Version3", "GNS_2016KaikouraEQ_LandslideDebrisTrails_Version3"):
        shp = v3 / (name + ".shp")
        layer = gpd.read_file(shp, ignore_geometry=True)
        xml_path = v3 / (name + ".shp.xml")
        tree = ET.parse(xml_path)
        selected = [{"tag": element.tag, "text": element.text} for element in tree.iter()
                    if element.text and any(s in element.text.lower() for s in ("14 november 2016", "2016 kaik", "wx2x", "aftershock"))]
        sources.append({"path": str(shp), "polygons": len(layer), "metadata": selected})
        paths.extend([shp, shp.with_suffix(".dbf"), shp.with_suffix(".prj"), xml_path])
    sampling_path = construction_root / "processed/dataset_soil_negatives_20260911/kaikoura/negative_sampling.json"
    sampling = json.loads(sampling_path.read_text(encoding="utf-8"))
    paths.append(sampling_path)
    cohorts = {}
    for event in ("noto", "Kaikōura"):
        table = pd.read_csv(source_output / "predictions" / f"{event}_development.csv")
        if not table.partition.eq("development").all():
            raise AssertionError("Only development label cohorts may be audited.")
        cohorts[event] = {"samples": len(table), "positive": int(table.label.eq(1).sum()), "negative": int(table.label.eq(0).sum()),
                          "strict_by_label": table.groupby(["label", "strict_label", "constructed_negative"]).size().reset_index(name="samples").to_dict("records")}
    record = {"noto": {"event_date_local": "2024-01-01", "trigger": "earthquake", "version": "GSI landslidepolygon v1.0 (2025-09-10 publication) plus five January 2024 aerial interpretations",
                        "raw_gpkg": str(noto), "raw_code_counts": {str(k): int(v) for k, v in inventory.code.value_counts().sort_index().items()},
                        "included_positive_codes": [1, 2, 3, 4, 7, 8, 9, 10], "codes_excluded_from_positive_but_used_to_exclude_negatives": [5, 6],
                        "positive_semantics": "union of headscarps, bodies, release/transport and deposits plus January hokai polygons; affected area >=100 m2 in a 100m cell",
                        "negative_semantics": "zero affected area, >100m from all inventory types, fully inside cloud-masked clear coverage with 10m inset, valid land",
                        "january_imagery_evidence": january_evidence, "september_rainfall_inventory_used_by_this_pipeline": False,
                        "official_source": "https://gisstar.gsi.go.jp/2024notolandslide/"},
              "Kaikōura": {"event_date_local": "2016-11-14", "waveform_origin_utc": "2016-11-13T11:02:56Z", "trigger": "earthquake and associated aftershocks",
                            "version": "GNS Version 3.0", "sources": sources, "official_doi": "https://doi.org/10.21420/WX2X-H603",
                            "positive_semantics": "union of GNS source areas AND debris trails; affected area >=100 m2 in a 100m cell",
                            "weak_negative_scope": "Tanyas mapping extent intersect existing unverified imagery rectangles, inset100m; whole cell inside; >100m from GNS and Tanyas inventories",
                            "negative_sampling": sampling, "visibility_verified": False, "fully_surveyed": False,
                            "strict_negative_samples_available_in_development": 0,
                            "interpretation": "inventory presence versus constructed absence, not independently verified stable slopes"},
              "development_cohorts": cohorts, "final_holdout_labels_audited": False,
              "source_target_label_equivalence": "Not established: Nepal paper describes crown-point labels, targets use 100m affected-area cells; Kaikoura negatives are weak."}
    write_json(output / "event_label_provenance.json", record)
    return record, paths


def feature_dictionary(data_root, output):
    meta = json.loads((data_root / "metadata.json").read_text(encoding="utf-8"))
    source_definitions = [
        ("坡单元东向性均值；原始算法待核", "无量纲", "需核对方位角约定及空间聚合"),
        ("坡单元北向性均值；原始算法待核", "无量纲", "需核对方位角约定及空间聚合"),
        ("坡单元水平曲率均值", "原始单位/符号/算法未独立证实", "目标3x3二次曲面、凸正；不能仅凭列名判等价"),
        ("坡单元垂直曲率均值", "原始单位/符号/算法未独立证实", "目标3x3二次曲面、凸正；不能仅凭列名判等价"),
        ("坡单元坡度均值", "度（文档与使用方式）", "30m DEM到100m格网与源坡单元聚合不同"),
        ("源论文：主震前三个月总降水；当前原始栅格/提取脚本缺失", "存储单位/产品/精确日期仍待核", "文献三个月 vs 目标30天，定义可比性未成立；禁止经验倍数修正"),
        ("坡单元NDVI均值", "无量纲；产品/日期/QA待核", "目标MOD13Q1.061，已缩放，事件前合格合成；源日期未证实"),
        ("USGS PGA空间关联值", "g（源代码使用方式）；产品版本待核", "事件产品均不同，需保留版本；当前不改比例"),
        ("源论文：顶部2m土壤砂含量均值", "原始单位需栅格元数据确认", "源文献0-2m vs 目标0-30cm，深度不一致"),
        ("源论文：顶部2m土壤粉砂含量均值", "原始单位需栅格元数据确认", "源文献0-2m vs 目标0-30cm，深度不一致"),
        ("源论文：顶部2m土壤黏土含量均值", "原始单位需栅格元数据确认", "源文献0-2m vs 目标0-30cm，深度不一致"),
        ("坡单元干土体积密度；源论文同土壤属性段，未单独给出深度", "原始单位/深度未独立证实", "目标0-30cm cg/cm3；不能将纹理2m定义无条件推广到体积密度")]
    target_definitions = ["100m格网东向性面积均值", "100m格网北向性面积均值", "30m DEM 3x3二次曲面水平曲率的100m均值", "30m DEM 3x3二次曲面垂直曲率的100m均值",
                          "30m DEM坡度的100m面积均值", "CHIRPS v2 Final震前30完整日累计", "MOD13Q1.061事件前合格合成，原QA、已缩放", "USGS ShakeMap PGA，XML百分比g除100",
                          "SoilGrids砂0-30cm，5/10/15cm厚度加权", "SoilGrids粉砂0-30cm，5/10/15cm厚度加权", "SoilGrids黏土0-30cm，5/10/15cm厚度加权", "SoilGrids bdod0-30cm，5/10/15cm厚度加权"]
    records = [{"index": i, "name": feature, "source_definition": source_definitions[i][0], "source_unit_status": source_definitions[i][1],
                "target_definition": target_definitions[i], "target_unit": meta["static_feature_columns"][i]["noto_kaikoura_unit"],
                "comparison": source_definitions[i][2], "source_spatial_support": "within-joined slope-unit aggregate, missing rows filled by source medians upstream",
                "target_spatial_support": "100m grid cell area aggregate", "transformer_transform": "raw float32 identity", "pinn_transform": "saved Nepal fitted preprocessor.transform only"}
               for i, feature in enumerate(STATIC_FEATURES)]
    write_csv(output / "feature_dictionary.csv", records)
    write_json(output / "target_feature_definitions.json", {event: {key: meta["datasets"][event][key] for key in ("precipitation", "ndvi", "soil", "curvature", "pga")}
                                                         for event in ("noto", "Kaikōura")})
    return records


def audit_target_precipitation(construction_root, output):
    # Reuse the reviewed read-only raster validator, not the dataset-writing entry point.
    sys.path.insert(0, str(construction_root / "scripts"))
    from complete_static_features import audit_precip
    records, paths = {}, []
    for event in ("noto", "kaikoura"):
        _, _, _, records[event] = audit_precip(event, "pre30")
        paths += [Path(p) for p in records[event]["source_paths"]]
    write_json(output / "target_precipitation_raster_audit.json", records)
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=ROOT.parents[1] / "Dataset")
    parser.add_argument("--construction-root", type=Path, default=Path("D:/code/new-1"))
    parser.add_argument("--legacy-root", type=Path, default=Path("D:/code/PIKAN-PIDN/PIKAN/Data"))
    parser.add_argument("--source-output", type=Path, default=ROOT / "results/cross_event_frozen_20260915")
    parser.add_argument("--output", type=Path, default=ROOT / "results/cross_event_diagnostics_20260915")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    print("Auditing actual Nepal static array against slope-unit spatial join...", flush=True)
    source, paths = audit_nepal(args.dataset_root, args.legacy_root, args.output)
    time, more = archive_time_audit(args.output); paths += more
    print("Auditing development station source NPZ hashes, events and physical metadata...", flush=True)
    waves, more = audit_waves(args.dataset_root, args.construction_root, args.source_output, args.output); paths += more
    labels, more = audit_labels(args.construction_root, args.source_output, args.output); paths += more
    feature_dictionary(args.dataset_root, args.output)
    paths += audit_target_precipitation(args.construction_root, args.output)
    paths += [args.dataset_root / "metadata.json", args.legacy_root.parent / "scripts/data/create_extended_features.py"]
    paths += [args.construction_root / "scripts" / name for name in ("align_waveforms_to_nepal_20260913.py", "waveform_pipeline.py", "build_paired_waveform_dataset_20260912.py", "review_kaikoura_waveforms_20260912.py", "complete_static_features.py")]
    write_json(args.output / "input_audit_sources_sha256.json", {str(p.resolve()): sha256_file(p) for p in sorted(set(paths))})
    write_json(args.output / "input_audit_status.json", {"status": "complete", "source_array_reconstructed_exactly": True,
                                                      "nepal_imputed_rows": source["imputed_rows"], "development_station_records_verified": len(waves),
                                                      "label_waveform_events_match": True, "source_time_axis_conflict": True,
                                                      "all_physical_definitions_verified_equivalent": False, "target_holdout_predicted_or_scored": False})
    print(json.dumps({"source_imputed_rows": source["imputed_rows"], "archived_dt": time["notebook_dt_s"], "stations": len(waves)}, indent=2))


if __name__ == "__main__":
    main()

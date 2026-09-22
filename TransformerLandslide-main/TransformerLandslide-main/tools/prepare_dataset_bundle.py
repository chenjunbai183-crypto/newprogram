"""Bind the supplied dataset to explicit profiles, without copying or expanding waves."""
import argparse
from copy import deepcopy
import csv
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from src.dataset_bundle import EarthquakeBundle, STATIC_FEATURES, sha256_file


def prepare(dataset_root, output, config_dir, *, original_params=None, glg_table=None):
    dataset_root, output, config_dir = Path(dataset_root).resolve(), Path(output).resolve(), Path(config_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    config_dir.mkdir(parents=True, exist_ok=True)
    original_params = Path(original_params or ROOT / "params/paramsCombined.json")
    baseline_template = json.loads(original_params.read_text(encoding="utf-8"))
    system_template = json.loads((ROOT / "params/paramsParameterSystem.json").read_text(encoding="utf-8"))
    lithology = {}
    if glg_table:
        with Path(glg_table).open(encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream):
                key = row["sample_id"]
                if key in lithology or not row["GLG"].strip():
                    raise ValueError("Lithology table requires unique sample_id and nonempty GLG.")
                lithology[key] = row["GLG"]
    report = {"dataset_root": str(dataset_root), "waveforms_expanded": False, "regions": [],
              "fusion": "waveform -> Transformer features; static+phi+c/t -> parameter MLP; concatenate -> final MLP+sigmoid"}
    metadata = json.loads((dataset_root / "metadata.json").read_text(encoding="utf-8"))
    for region in metadata["folders"]:
        bundle = EarthquakeBundle(dataset_root, region)
        folder = output / region
        folder.mkdir(parents=True, exist_ok=True)
        ids_file, table_file = folder / "sample_ids.npy", folder / "pinn_features.csv"
        np.save(ids_file, bundle.sample_ids, allow_pickle=False)
        complete = all(value in lithology for value in bundle.sample_ids)
        columns = ["sample_id", *STATIC_FEATURES, "Landslide", *(["GLG"] if complete else [])]
        with table_file.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(columns)
            for i, value in enumerate(bundle.sample_ids):
                row = [value, *bundle.covariates[i].tolist(), int(bundle.labels[i])]
                if complete:
                    row.append(lithology[value])
                writer.writerow(row)
        baseline = deepcopy(baseline_template)
        baseline["modelparam"].update(infeatures=12, timewindow=bundle.timewindow)
        baseline["dataprepinargs"].update(
            bundle_root=str(dataset_root), bundle_region=region, covar=str(bundle.folder / "covars_extended.npy"),
            response=str(bundle.folder / "labels.npy"), sample_ids=str(ids_file),
            time=str(bundle.folder / ("v_TP_flt.npy" if bundle.storage == "dense" else "waveform_bank.npy")))
        checkpoint_dir = ROOT / "checkpoints/dataset_system" / region
        baseline["trainparam"]["ckpt"] = str(checkpoint_dir / "baseline/best.pt")
        assisted = deepcopy(baseline)
        assisted["model_type"] = "parameter_transformer"
        assisted["modelparam"]["infeatures"] = 14
        assisted["trainparam"]["ckpt"] = str(checkpoint_dir / "assisted/best.pt")
        assisted["dataprepinargs"]["geotechnical"] = str(checkpoint_dir / "physical_parameters.npz")
        baseline_file = config_dir / f"{region}_baseline.json"
        assisted_file = config_dir / f"{region}_assisted.json"
        for path, config in ((baseline_file, baseline), (assisted_file, assisted)):
            path.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
        system = deepcopy(system_template)
        system.update(baseline_params=str(baseline_file), pinn_features=str(table_file), sample_ids=str(ids_file),
                      output_dir=str(checkpoint_dir))
        system_file = config_dir / f"{region}_system.json"
        system_file.write_text(json.dumps(system, ensure_ascii=False, indent=2), encoding="utf-8")
        region_report = {**bundle.report(), "baseline_config": str(baseline_file),
                         "assisted_config": str(assisted_file), "system_config": str(system_file),
                         "static_branch_dimensions": {"baseline": 12, "assisted": 14},
                         "pinn_features": str(table_file), "sample_ids": str(ids_file),
                         "pinn_GLG_complete": complete,
                         "inverse_ready": complete,
                         "missing_for_original_inverse": [] if complete else ["GLG"],
                         "source_signature": bundle.signature()}
        report["regions"].append(region_report)
        print(f"{region}: {len(bundle):,} samples; {bundle.storage} waveforms; GLG complete={complete}", flush=True)
    (output / "dataset_binding.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=ROOT.parents[1] / "Dataset")
    parser.add_argument("--output", type=Path, default=ROOT / "data_interfaces")
    parser.add_argument("--config-dir", type=Path, default=ROOT / "params/datasets")
    parser.add_argument("--glg-table", type=Path, help="Optional CSV with exact region-prefixed sample_id and GLG.")
    parser.add_argument("--verify-hashes", action="store_true")
    args = parser.parse_args()
    report = prepare(args.dataset_root, args.output, args.config_dir, glg_table=args.glg_table)
    if args.verify_hashes:
        checked = []
        manifest = args.dataset_root / "SHA256SUMS.txt"
        for line in manifest.read_text(encoding="utf-8").splitlines():
            expected, relative = line.split("  ", 1)
            path = (args.dataset_root / relative).resolve()
            if not path.is_relative_to(args.dataset_root.resolve()):
                raise ValueError("Checksum path leaves the dataset root.")
            actual = sha256_file(path)
            if expected != actual:
                raise ValueError(f"Checksum mismatch: {relative}")
            checked.append(relative)
            print("SHA256 passed:", relative, flush=True)
        record = {"dataset_root": str(args.dataset_root.resolve()), "all_listed_files_match": True,
                  "verified_file_count": len(checked), "files": checked,
                  "scope": "Full file reads against supplied SHA256SUMS.txt; not an independent scientific provenance audit."}
        (args.output / "dataset_hash_validation.json").write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

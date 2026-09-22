"""Scientific-contract tests: fixed thresholds, held-out geography, frozen inference."""
from copy import deepcopy
import csv
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from pyproj import Transformer
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parents[1] / "MLP-PINN"))
from mlp_pinn.data import TabularPreprocessor
from mlp_pinn.model import ParameterInverter
from mlp_pinn.inversion import export_parameters
from src.cross_event import (audit_training_scope, cached_logits, encode_waveforms, frozen,
                             lock_splits, metric_record, predict_rows, spatial_partition, state_digest)
from src.dataset_bundle import STATIC_FEATURES
from src.parameter_features import ParameterAugmentedTransformer
from src.transformermodel import TransformerLandslide


def tiny_params(**changes):
    p = json.loads((ROOT / "params/paramsCombined.json").read_text())["modelparam"]
    p.update(timewindow=19, infeatures=12, depth=1, constdepth=2, constwidth=8, outfeatures=5,
             mlpunits=[8], attention_chunk_size=7, trdropoutratio=.3, mlpdroupoutratio=.2)
    p.update(changes)
    return p


def spatial_rows():
    # Five north/south bands; includes points near the boundary to test exclusion.
    coordinates = [(5000., by * 10000. + offset) for by in range(5) for offset in (500., 5000., 9500.)]
    lon, lat = Transformer.from_crs(3857, 4326, always_xy=True).transform(*np.array(coordinates).T)
    return [{"unit_id": str(i), "spatial_block_id": f"test_b10km_0_{i // 3}",
             "longitude": str(lon[i]), "latitude": str(lat[i]), "label": i % 2} for i in range(len(lon))]


class CrossEventTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(12)

    def test_threshold_equality_is_negative_and_confusion_counts_reconcile(self):
        result = metric_record([0, 1, 0, 1], [.5, .5, .9, .8])
        self.assertEqual([result[k] for k in ("tn", "fp", "fn", "tp")], [1, 1, 1, 1])
        self.assertEqual(result["fpr"], .5)
        self.assertEqual(result["f1"], .5)
        self.assertAlmostEqual(result["binary_io_u"], 1 / 3)

    def test_ap_and_single_class_metrics_are_well_defined(self):
        result = metric_record([1, 0, 1, 0], [.9, .8, .7, .1])
        self.assertAlmostEqual(result["ap"], (1 + 2 / 3) / 2)
        positive = metric_record([1, 1], [.9, .1])
        negative = metric_record([0, 0], [.1, .2])
        self.assertIsNone(positive["fpr"])
        self.assertIsNone(positive["auc"])
        self.assertIsNone(negative["ap"])

    def test_spatial_holdout_ignores_labels_and_has_real_buffer(self):
        rows = spatial_rows()
        left, summary = spatial_partition(rows, "test", "EPSG:3857")
        for row in rows:
            row["label"] = 1 - row["label"]
        right, _ = spatial_partition(rows, "test", "EPSG:3857")
        self.assertEqual(left, right)
        self.assertGreater(summary["minimum_development_final_sample_distance_m"], 1000)
        self.assertIn("buffer", summary["counts"])
        final = {r["spatial_block_id"] for r in left if r["partition"] == "final_holdout"}
        dev = {r["spatial_block_id"] for r in left if r["partition"] == "development"}
        self.assertFalse(final & dev)
        self.assertFalse(any("label" in row for row in left))

    def test_locked_split_rejects_reselection_and_tampering(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory); (base / "test").mkdir()
            rows = spatial_rows()
            with (base / "test/sample_index.csv").open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
            (base / "metadata.json").write_text(json.dumps({"datasets": {"test": {"original_grid_crs": "EPSG:3857"}}}))
            settings = {"final_fraction": .2, "buffer_m": 1000., "block_size_m": 10000.}
            one = lock_splits(base, base / "out", ["test"], settings)
            self.assertEqual(one, lock_splits(base, base / "out", ["test"], settings))
            with self.assertRaises(ValueError):
                lock_splits(base, base / "out", ["test"], {**settings, "final_fraction": .3})
            with (base / "out/splits/test.csv").open("a") as f:
                f.write("tampered")
            with self.assertRaises(ValueError):
                lock_splits(base, base / "out", ["test"], settings)

    def test_cached_inference_matches_original_models_and_preserves_buffers(self):
        bank = torch.randn(3, 19, 3)
        mapping = np.array([2, 0, 2, 1, 0, 1, 2])
        static = np.random.default_rng(3).normal(size=(7, 12)).astype(np.float32)
        class Bundle:
            waveforms = bank.numpy().transpose(0, 2, 1)
            waveform_index = mapping
            covariates = static
            def __len__(self): return 7
            def waveform(self, row): return bank[int(mapping[row])].numpy().copy()
        rows = np.array([6, 0, 3, 2, 1])
        physical = np.tile(np.array([[.5, 4.]], dtype=np.float32), (len(rows), 1))
        for cls in (TransformerLandslide, ParameterAugmentedTransformer):
            p = tiny_params(infeatures=14 if cls is ParameterAugmentedTransformer else 12)
            if cls is ParameterAugmentedTransformer:
                p.update(geotechnical_mean=[.4, 2.], geotechnical_scale=[.1, 3.])
            model = frozen(cls(p)); before = state_digest(model)
            params = physical if cls is ParameterAugmentedTransformer else None
            cached, probability, check = predict_rows(model, Bundle(), rows, params, batch_size=3)
            direct, _, _ = predict_rows(model, Bundle(), rows, params, batch_size=2, cache_bank=False)
            np.testing.assert_allclose(cached, direct, rtol=2e-5, atol=2e-5)
            np.testing.assert_allclose(probability, torch.from_numpy(cached).sigmoid().numpy())
            self.assertEqual(before, state_digest(model))
            self.assertEqual(check["unique_waveforms_encoded"], 3)

    def test_cache_rejects_unfrozen_model_or_missing_proxies(self):
        model = ParameterAugmentedTransformer(tiny_params(infeatures=14))
        with self.assertRaises(ValueError):
            encode_waveforms(model, torch.randn(2, 19, 3))
        frozen(model)
        with self.assertRaises(ValueError):
            cached_logits(model, torch.randn(2, 19), torch.randn(2, 12))

    def test_pinn_target_inference_never_needs_labels_or_refitting(self):
        source = pd.DataFrame(np.random.default_rng(7).normal(size=(20, 12)), columns=STATIC_FEATURES)
        prep = TabularPreprocessor(include_lithology=False).fit(source)
        state = deepcopy(prep.state_dict())
        model = ParameterInverter(12, depth=1, hidden_units=8).freeze()
        target = source.iloc[:3].copy(); target.insert(0, "sample_id", ["target:2", "target:0", "target:1"])
        with tempfile.TemporaryDirectory() as directory, patch.object(TabularPreprocessor, "fit", side_effect=AssertionError("target fit forbidden")):
            path = export_parameters(model, prep, {"scope": "test"}, target, Path(directory) / "parameters.npz")
            with np.load(path) as archive:
                np.testing.assert_array_equal(archive["sample_ids"], target["sample_id"])
                self.assertEqual(archive["parameters"].shape, (3, 2))
        self.assertEqual(state, prep.state_dict())

    def test_inverse_label_leakage_is_rejected(self):
        source = SimpleNamespace(sample_ids=np.array([f"Nepal:{i}" for i in range(10)]))
        # audit_training_scope uses len(source); keep the stub independent of real arrays.
        class Source:
            sample_ids = source.sample_ids
            def __len__(self): return 10
        provenance = {"scope": "explicit_ids", "fit_sample_ids": ["Nepal:0", "Nepal:1"], "selection_sample_ids": ["Nepal:2"]}
        meta = {"train_indices": list(range(8)), "test_indices": [8, 9], "trainparam": {"valsplit": .25}}
        payloads = {"baseline": {"metadata": deepcopy(meta)}, "assisted": {"metadata": {**deepcopy(meta), "geotechnical": {"provenance": provenance}}}}
        splits = {"transformer_optimization_ids": Source.sample_ids[:6].tolist(), "transformer_validation_ids": Source.sample_ids[6:8].tolist(),
                  "test_ids": Source.sample_ids[8:].tolist(), "inverse_fit_ids": provenance["fit_sample_ids"], "inverse_selection_ids": provenance["selection_sample_ids"]}
        audit = audit_training_scope(payloads, provenance, splits, Source())
        self.assertEqual(audit["inverse_overlap_with_transformer_test"], 0)
        bad = deepcopy(provenance); bad["fit_sample_ids"].append("Nepal:8")
        with self.assertRaises(ValueError):
            audit_training_scope(payloads, bad, splits, Source())


if __name__ == "__main__":
    unittest.main()

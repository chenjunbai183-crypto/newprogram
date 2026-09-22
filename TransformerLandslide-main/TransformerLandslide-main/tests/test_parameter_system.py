"""Tests for isolated parameter inversion, alignment, freezing, and fair splits."""
from copy import deepcopy
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
HELPER = ROOT.parents[1] / "MLP-PINN"
if importlib.util.find_spec("mlp_pinn") is None and (HELPER / "mlp_pinn").is_dir():
    sys.path.insert(0, str(HELPER))
if importlib.util.find_spec("mlp_pinn") is None:
    raise unittest.SkipTest("Install the optional MLP-PINN helper for parameter-system tests.")

import numpy as np
import pandas as pd
import torch

from mlp_pinn import ParameterInverter, TabularPreprocessor, align_table, fit_inverse
from mlp_pinn.inversion import export_parameters, load_inverse, save_inverse
from mlp_pinn.data import NUMERICAL_COLUMNS
from src.checkpoint import load_checkpoint
from src.experiments import predict_experiment, train_experiment
from src.explanations import explain_waveforms
from src.parameter_features import ParameterAugmentedData, ParameterAugmentedTransformer
from src.parameter_features import validate_inverse_training_scope, validate_parameter_source
from src.parameter_system import comparison_split


def model_params():
    p = json.loads((ROOT / "params/paramsWithPINN.json").read_text())["modelparam"]
    p.update(timewindow=19, constwidth=6, constdepth=1, outfeatures=4, mlpunits=[8],
             trdropoutratio=0.0, dropoutratio=0.0, mlpdroupoutratio=0.0,
             attention_chunk_size=7, lr=0.01)
    return p


def inverse_table(n=12):
    rng = np.random.default_rng(23)
    frame = pd.DataFrame(rng.normal(size=(n, 12)), columns=NUMERICAL_COLUMNS)
    frame["Slp_m"] = rng.uniform(15, 40, n)
    frame["PGA_Usgs"] = rng.uniform(0.15, 0.7, n)
    frame["GLG"] = ["A", "B", "C"] * (n // 3) + ["A"] * (n % 3)
    frame["sample_id"] = [f"cell-{index}" for index in range(n)]
    frame["Landslide"] = np.arange(n) % 2
    return frame


class InversionTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(23)
        torch.set_num_threads(2)

    def test_parameter_network_has_only_two_outputs(self):
        model = ParameterInverter(15, depth=1, hidden_units=6)
        values = model(torch.randn(4, 15))
        self.assertEqual(values.shape, (4, 2))
        self.assertTrue(((values[:, 0] >= 0.5) & (values[:, 0] <= 1)).all())
        self.assertTrue((values[:, 1] >= 0).all())
        self.assertFalse(hasattr(model, "displacement_layer"))
        self.assertFalse(hasattr(model, "classifier"))
        model.freeze()
        self.assertFalse(any(p.requires_grad for p in model.parameters()))

    def test_preprocessor_roundtrip_and_unknown_categories(self):
        table = inverse_table()
        prep = TabularPreprocessor().fit(table.iloc[:8])
        restored = TabularPreprocessor.from_state_dict(prep.state_dict())
        table.loc[10, "GLG"] = "unseen"
        expected = prep.transform(table)["encoded_features"]
        torch.testing.assert_close(expected, restored.transform(table)["encoded_features"])
        self.assertEqual(expected[10, 12], 1)
        np.testing.assert_allclose(expected[:8, :12].mean(0).numpy(), 0, atol=5e-6)

    def test_alignment_uses_ids_and_rejects_duplicates(self):
        table = inverse_table()
        aligned = align_table(table, ["cell-9", "cell-2"])
        self.assertEqual(aligned.sample_id.tolist(), ["cell-9", "cell-2"])
        with self.assertRaises(ValueError):
            align_table(pd.concat([table, table.iloc[:1]]), ["cell-2"])
        with self.assertRaises(ValueError):
            align_table(table, ["missing"])

    def test_inverse_fit_ignores_outer_labels_and_freezes(self):
        table = inverse_table()
        training = {"epochs": 2, "batch_size": 3, "seed": 5, "verbose": False}
        with tempfile.TemporaryDirectory() as tmp:
            first, prep, provenance = fit_inverse(
                table, table.sample_id[:6], table.sample_id[6:8], training=training,
                model_config={"depth": 1, "hidden_units": 6}, checkpoint_path=Path(tmp) / "one.pt", device="cpu")
            changed = table.copy()
            changed.loc[8:, "Landslide"] = 1 - changed.loc[8:, "Landslide"]
            second, _, _ = fit_inverse(
                changed, table.sample_id[:6], table.sample_id[6:8], training=training,
                model_config={"depth": 1, "hidden_units": 6}, checkpoint_path=Path(tmp) / "two.pt", device="cpu")
            for key, value in first.state_dict().items():
                torch.testing.assert_close(value, second.state_dict()[key], atol=0, rtol=0)
            self.assertFalse(any(p.requires_grad for p in first.parameters()))
            self.assertEqual(set(provenance["fit_sample_ids"]), set(table.sample_id[:6]))
            expected_mean = table.loc[:5, list(NUMERICAL_COLUMNS)].to_numpy(dtype="float32").mean(0)
            np.testing.assert_array_equal(prep.means, expected_mean)
            self.assertEqual(first(prep.transform(table)["encoded_features"]).shape, (12, 2))

    def test_frozen_export_keeps_tail_and_excludes_probability(self):
        table = inverse_table(11)
        prep = TabularPreprocessor().fit(table)
        model = ParameterInverter(prep.encoded_feature_count, depth=1, hidden_units=6).freeze()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "inverse.pt"
            save_inverse(path, model, prep, {"scope": "legacy_unknown"})
            loaded, processor, provenance = load_inverse(path, "cpu")
            exported = export_parameters(loaded, processor, provenance, table, Path(tmp) / "parameters.npz", batch_size=4)
            with np.load(exported, allow_pickle=False) as archive:
                self.assertEqual(archive["parameters"].shape, (11, 2))
                self.assertEqual(archive["feature_names"].tolist(),
                                 ["friction_angle_rad", "cohesion_per_thickness_kpa_per_m"])
                self.assertNotIn("probabilities", archive.files)
                self.assertNotIn("displacement", archive.files)
                self.assertEqual(len(json.loads(archive["metadata_json"].item())["generator_sha256"]), 64)
                expected = loaded(processor.transform(table)["encoded_features"]).detach().numpy()
                np.testing.assert_allclose(archive["parameters"], expected, atol=1e-7)

    def test_explicit_numeric_only_inverse_does_not_require_or_fabricate_lithology(self):
        table = inverse_table().drop(columns="GLG")
        with self.assertRaisesRegex(ValueError, "GLG"):
            TabularPreprocessor().fit(table)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "numeric_only.pt"
            model, prep, provenance = fit_inverse(
                table, table.sample_id[:6], table.sample_id[6:8],
                preprocessing={"include_lithology": False},
                training={"epochs": 2, "batch_size": 3, "verbose": False},
                model_config={"depth": 1, "hidden_units": 6}, checkpoint_path=path, device="cpu")
            self.assertEqual(prep.encoded_feature_count, 12)
            self.assertEqual(prep.categorical_columns, ())
            self.assertEqual(prep.state_dict()["lithology_scheme"], "none")
            self.assertEqual(provenance["input_features"], list(NUMERICAL_COLUMNS))
            restored, processor, _ = load_inverse(path, "cpu")
            torch.testing.assert_close(model(prep.transform(table)), restored(processor.transform(table)), atol=0, rtol=0)


class AssistedTransformerTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(23)
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.ids = np.array([f"cell-{index}" for index in range(31)])
        rng = np.random.default_rng(23)
        for name, values in {"time": rng.normal(size=(31, 3, 19)).astype("float32"),
                             "covar": rng.normal(size=(31, 5)).astype("float32"),
                             "response": (np.arange(31) % 2)[:, None], "ids": self.ids}.items():
            np.save(self.root / f"{name}.npy", values)
        self.config = {"model_type": "parameter_transformer", "modelparam": model_params(),
            "dataprepinargs": {"time": "time.npy", "covar": "covar.npy", "response": "response.npy",
                              "sample_ids": "ids.npy", "geotechnical": "geo.npz", "testsize": 0.2},
            "trainparam": {"nepoch": 2, "batchsize": 4, "valsplit": 0.25, "seed": 420,
                           "device": "cpu", "verbose": False, "ckpt": str(self.root / "assisted.pt")}}
        _, _, _, _, optimization, _ = comparison_split(self.config, self.ids, self.root)
        allowed = self.ids[optimization]
        self.provenance = {"scope": "explicit_ids", "fit_sample_ids": allowed[:-3].tolist(),
                           "selection_sample_ids": allowed[-3:].tolist()}
        self.values = np.column_stack((np.linspace(0.55, 0.95, 31), np.linspace(1, 12, 31))).astype("float32")
        self.write_archive()

    def tearDown(self):
        self.temp.cleanup()

    def write_archive(self, *, ids=None, values=None, provenance=None, units=None):
        np.savez(self.root / "geo.npz", sample_ids=self.ids if ids is None else ids,
                 parameters=self.values if values is None else values,
                 feature_names=np.array(["friction_angle_rad", "cohesion_per_thickness_kpa_per_m"]),
                 feature_units=np.array(units or ["rad", "kPa/m"]),
                 metadata_json=np.array(json.dumps({"format": "mlp-pinn-parameters-v1", "generator_frozen": True,
                     "generator_sha256": "a" * 64,
                     "provenance": self.provenance if provenance is None else provenance})))

    def reader(self, inference=False):
        return ParameterAugmentedData({**self.config["dataprepinargs"], "inference": inference}, self.root).preparedata()

    def test_legacy_baseline_artifacts_and_opt_in_normalization_compatibility(self):
        reference = json.loads((ROOT / "migration/parameter_system/protected_baseline_hashes.json").read_text())
        # The 2026-09-19 requested normalization experiment extends these two
        # modules. Keep the original hashes/snapshot, and require exact legacy
        # numerical behavior instead of silently updating the historical hashes.
        extended = {"src/common.py", "src/transformermodel.py"}
        for name, sha in reference.items():
            if name not in extended:
                self.assertEqual(hashlib.sha256((ROOT / name).read_bytes()).hexdigest(), sha, name)
        package = "_legacy_normalization_reference"
        modules = []
        try:
            parent = types.ModuleType(package)
            parent.__path__ = []
            sys.modules[package] = parent
            modules.append(package)
            with ZipFile(ROOT / "migration/parameter_system/pytorch_baseline_before_integration.zip") as archive:
                for name in ("common", "transformermodel"):
                    source = archive.read(f"src/{name}.py")
                    self.assertEqual(hashlib.sha256(source).hexdigest(), reference[f"src/{name}.py"])
                    module = types.ModuleType(f"{package}.{name}")
                    module.__package__ = package
                    sys.modules[module.__name__] = module
                    modules.append(module.__name__)
                    exec(compile(source, f"legacy/{name}.py", "exec"), module.__dict__)
            from src.transformermodel import TransformerLandslide
            params = deepcopy(self.config["modelparam"])
            torch.manual_seed(91)
            original = module.TransformerLandslide(params).eval()
            torch.manual_seed(91)
            current = TransformerLandslide(params).eval()
            self.assertEqual(set(original.state_dict()), set(current.state_dict()))
            for key, value in original.state_dict().items():
                torch.testing.assert_close(value, current.state_dict()[key], atol=0, rtol=0)
            wave = torch.randn(3, params["timewindow"], params["timefeature"])
            static = torch.randn(3, params["infeatures"])
            with torch.no_grad():
                torch.testing.assert_close(original(wave, static), current(wave, static), atol=0, rtol=0)
        finally:
            for key in modules:
                sys.modules.pop(key, None)

    def test_id_reordering_does_not_change_parameter_alignment(self):
        order = np.arange(30, -1, -1)
        self.write_archive(ids=self.ids[order], values=self.values[order])
        dataset = self.reader()
        np.testing.assert_array_equal(dataset.Xg_train, self.values[dataset.train_indices])
        np.testing.assert_array_equal(dataset.Xg_test, self.values[dataset.test_indices])

    def test_missing_ids_units_duplicates_and_nonfinite_rejected(self):
        self.write_archive(ids=self.ids[:-1], values=self.values[:-1])
        with self.assertRaises(ValueError):
            self.reader(True)
        self.write_archive(units=["degrees", "kPa/m"])
        with self.assertRaises(ValueError):
            self.reader(True)
        self.write_archive(ids=np.array(["duplicate"] * 31))
        with self.assertRaises(ValueError):
            self.reader(True)
        bad = self.values.copy()
        bad[0, 0] = np.nan
        self.write_archive(values=bad)
        with self.assertRaises(ValueError):
            self.reader(True)

    def test_training_scope_excludes_validation_test_and_unverified_legacy(self):
        valid = self.reader()
        validate_inverse_training_scope(valid, self.config["trainparam"])
        leaked = deepcopy(self.provenance)
        leaked["fit_sample_ids"].append(str(valid.sample_ids_test[0]))
        self.write_archive(provenance=leaked)
        with self.assertRaisesRegex(ValueError, "leakage"):
            validate_inverse_training_scope(self.reader(), self.config["trainparam"])
        self.write_archive(provenance={"scope": "legacy_unknown"})
        with self.assertRaisesRegex(ValueError, "unverified"):
            validate_inverse_training_scope(self.reader(), self.config["trainparam"])

    def test_final_loss_cannot_backpropagate_into_inverse_generator(self):
        params = model_params()
        params.update(depth=0, constdepth=0, constwidth=3, outfeatures=2, mlpunits=[])
        model = ParameterAugmentedTransformer(params).eval()
        with torch.no_grad():
            for module in model.modules():
                if isinstance(module, torch.nn.Linear):
                    module.weight.fill_(0.05)
                    module.bias.fill_(0.1)
        inverse = torch.nn.Linear(5, 2)
        covar = torch.ones(3, 5)
        latent = inverse(covar)
        physical = torch.stack((latent[:, 0].sigmoid(), torch.nn.functional.softplus(latent[:, 1])), dim=1)
        physical.retain_grad()
        wave = torch.zeros(3, 19, 3)
        original = model(wave, covar, physical)
        changed = model(wave, covar, physical.detach() + torch.tensor([0.1, 1.0]))
        self.assertGreater(float((changed - original).abs().max().detach()), 1e-5)
        original.sum().backward()
        self.assertIsNone(physical.grad)
        self.assertTrue(all(p.grad is None for p in inverse.parameters()))
        self.assertIsNotNone(model.classifier.weight.grad)

    def test_training_scaler_uses_optimization_rows_only_and_roundtrip(self):
        dataset = self.reader()
        count = validate_inverse_training_scope(dataset, self.config["trainparam"])
        model, history, _ = train_experiment(self.config, self.root, "cpu")
        np.testing.assert_allclose(model.geotechnical_mean.cpu().numpy(), dataset.Xg_train[:count].mean(0))
        restored = load_checkpoint(history.best_checkpoint, "cpu")
        self.assertIsInstance(restored, ParameterAugmentedTransformer)
        p, labels, rows, scores = predict_experiment(self.config, self.root, device="cpu")
        np.testing.assert_array_equal(rows, dataset.test_indices)
        np.testing.assert_allclose(p, restored.predict((dataset.Xt_test, dataset.Xc_test, dataset.Xg_test)), atol=1e-7)
        self.assertEqual(scores["n_samples"], len(rows))

    def test_assisted_waveform_explanation_holds_parameters_fixed(self):
        model = ParameterAugmentedTransformer(model_params()).eval()
        data = self.reader(True)
        scores = explain_waveforms(model, data.Xt[:3], data.Xc[:3], parameters=data.Xg[:3],
                                   method="integrated_gradients", steps=2, batch_size=2)
        self.assertEqual(scores.shape, (3, 19, 3))
        self.assertTrue(np.isfinite(scores).all())

    def test_held_out_evaluation_rejects_changed_sample_order(self):
        dataset = self.reader(True)
        metadata = {"geotechnical": {
            "generator_sha256": dataset.geotechnical_metadata["generator_sha256"],
            "archive_sha256": dataset.geotechnical_archive_sha256,
            "sample_ids_sha256": dataset.sample_ids_sha256}}
        validate_parameter_source(dataset, metadata, "test")
        np.save(self.root / "ids.npy", self.ids[::-1])
        with self.assertRaisesRegex(ValueError, "row order"):
            validate_parameter_source(self.reader(True), metadata, "test")

    def test_external_inference_requires_same_frozen_generator(self):
        dataset = self.reader(True)
        metadata = {"geotechnical": {
            "generator_sha256": dataset.geotechnical_metadata["generator_sha256"],
            "archive_sha256": dataset.geotechnical_archive_sha256,
            "sample_ids_sha256": dataset.sample_ids_sha256}}
        self.write_archive(ids=self.ids[::-1], values=self.values[::-1])
        changed = self.reader(True)
        validate_parameter_source(changed, metadata, "all")
        with self.assertRaisesRegex(ValueError, "archive changed"):
            validate_parameter_source(changed, metadata, "test")
        metadata["geotechnical"]["generator_sha256"] = "b" * 64
        with self.assertRaisesRegex(ValueError, "generator differs"):
            validate_parameter_source(changed, metadata, "all")


if __name__ == "__main__":
    unittest.main()

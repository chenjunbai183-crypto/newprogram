"""Scientific contracts for opt-in source scaling and hidden LayerNorm."""
from copy import deepcopy
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parents[1] / "MLP-PINN"))
import numpy as np
import torch
from mlp_pinn import ParameterInverter, TabularPreprocessor, fit_inverse
from mlp_pinn.inversion import load_inverse
from src.checkpoint import load_checkpoint, read_checkpoint, save_checkpoint
from src.cross_event import cached_logits, encode_waveforms, frozen
from src.dataset_bundle import EarthquakeBundle
from src.bundle_experiments import _split
from src.experiments import train_experiment, validate_preprocessing
from src.normalization import StaticInputScaler
from src.parameter_features import ParameterAugmentedTransformer
from src.transformermodel import TransformerLandslide
import test_dataset_bundle as fixtures
from test_parameter_system import inverse_table
from test_pytorch import small_params


class SourceNormalizationTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(21)

    def test_signed_inputs_physics_passthrough_and_cross_package_roundtrip(self):
        frame = inverse_table(30)
        frame.loc[:, "HC_m"] *= 1e-5
        frame.loc[:, "VC_m"] = 0.
        # Degenerate IQR with a nonconstant tail exercises std fallback.
        frame.loc[:18, "Clay_m"] = 0.
        x = frame.iloc[:24, :12].to_numpy(dtype=np.float32)
        prep = TabularPreprocessor(include_lithology=False, numeric_transform="robust_asinh").fit(frame.iloc[:24])
        scaler = StaticInputScaler({"mode": "robust_asinh"})
        state = scaler.fit(x)
        self.assertIn("VC_m", state["constant_columns"])
        self.assertIn("Clay_m", state["std_fallback_columns"])
        target = frame.iloc[24:].copy()
        target.loc[:, "Prc_m"] += 1e6
        before = deepcopy(prep.state_dict())
        encoded = prep.transform(target)
        tail = torch.arange(12, dtype=torch.float32).reshape(6, 2)
        inputs = torch.cat((torch.tensor(target.iloc[:, :12].to_numpy(dtype=np.float32)), tail), 1)
        torch.testing.assert_close(scaler(inputs)[:, :12], encoded["encoded_features"], rtol=2e-6, atol=2e-6)
        torch.testing.assert_close(scaler(inputs)[:, 12:], tail, rtol=0, atol=0)
        np.testing.assert_array_equal(encoded["slope"].numpy().ravel(), target.Slp_m.to_numpy(dtype=np.float32))
        np.testing.assert_array_equal(encoded["pga"].numpy().ravel(), target.PGA_Usgs.to_numpy(dtype=np.float32))
        self.assertEqual(before, prep.state_dict())
        restored = TabularPreprocessor.from_state_dict(before)
        torch.testing.assert_close(restored.transform(target)["encoded_features"], encoded["encoded_features"], rtol=0, atol=0)
        self.assertTrue(torch.isfinite(scaler(inputs)).all())
        self.assertLess(float(scaler(inputs)[:, 5].abs().max()), 25.)

    def test_layernorm_batch_independence_and_cached_inference(self):
        p = small_params(infeatures=14, static_normalization="layernorm", static_normalization_eps=1e-3,
                         static_preprocessing={"mode": "robust_asinh"})
        model = ParameterAugmentedTransformer(p)
        x = np.random.default_rng(23).normal(size=(20, 12)).astype(np.float32)
        physical = np.column_stack((np.linspace(.52, .8, 20), np.linspace(0, 4, 20))).astype(np.float32)
        model.fit_static_scaler(x[:15])
        model.fit_parameter_scaler(physical[:15])
        frozen(model)
        wave, static, params = torch.randn(5, 19, 3), torch.tensor(x[15:]), torch.tensor(physical[15:])
        with torch.no_grad():
            direct = model(wave, static, params)
            torch.testing.assert_close(direct[:1], model(wave[:1], static[:1], params[:1]), rtol=2e-5, atol=2e-5)
            torch.testing.assert_close(direct, cached_logits(model, encode_waveforms(model, wave), static, params), rtol=2e-5, atol=2e-5)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.pt"
            save_checkpoint(model, path)
            restored = load_checkpoint(path, "cpu")
            with torch.no_grad():
                torch.testing.assert_close(direct, restored(wave, static, params), rtol=0, atol=0)
        self.assertFalse(any("running_mean" in k for k in model.const_tower.state_dict()))

    def test_streaming_fit_excludes_validation_and_test_and_resumes(self):
        fixture = fixtures.DatasetBundleTests()
        fixture.setUp()
        try:
            cfg = deepcopy(fixture.config)
            cfg["modelparam"].update(static_preprocessing={"mode": "robust_asinh"}, static_normalization="layernorm")
            cfg["trainparam"].update(save_last=True)
            bundle = EarthquakeBundle(fixture.root, "indexed")
            _, test, optimization, validation = _split(bundle, cfg)
            bundle.covariates._mmap.close()
            bundle.waveforms._mmap.close()
            if bundle.waveform_index is not None:
                bundle.waveform_index._mmap.close()
            del bundle
            altered = fixture.covar.copy()
            altered[np.concatenate((test, validation)), 5] = 1e6
            np.save(fixture.root / "indexed/covars_extended.npy", altered)
            model, _, _ = train_experiment(cfg, fixture.root, "cpu")
            expected_center = np.median(altered[optimization].astype(np.float64), axis=0).astype(np.float32)
            np.testing.assert_array_equal(model.const_tower.input_scaler.center.numpy(), expected_center)
            self.assertEqual(model.modelparam["static_preprocessing"]["fit_rows"], len(optimization))
            cfg["trainparam"].update(nepoch=3, resume=True)
            resumed, history, _ = train_experiment(cfg, fixture.root, "cpu")
            self.assertEqual(len(history.epoch), 3)
            np.testing.assert_array_equal(resumed.const_tower.input_scaler.center.numpy(), expected_center)
        finally:
            fixture.tearDown()

    def test_inverse_fit_excludes_selection_and_keeps_original_parameter_head(self):
        frame = inverse_table(30)
        frame.loc[18:, "Prc_m"] = 1e6
        with tempfile.TemporaryDirectory() as tmp:
            model, prep, provenance = fit_inverse(frame, frame.sample_id.iloc[:18], frame.sample_id.iloc[18:24],
                preprocessing={"include_lithology": False, "numeric_transform": "robust_asinh"},
                model_config={"depth": 2, "hidden_units": 8, "normalization": "layernorm"},
                training={"epochs": 1, "batch_size": 6, "verbose": False},
                checkpoint_path=Path(tmp) / "inverse.pt", device="cpu")
            expected = np.median(frame.iloc[:18, :12].to_numpy(dtype=np.float32).astype(np.float64), axis=0).astype(np.float32)
            np.testing.assert_array_equal(prep.robust_center, expected)
            self.assertEqual(prep.fit_rows, 18)
            loaded, loaded_prep, _ = load_inverse(Path(tmp) / "inverse.pt", "cpu")
            v = prep.transform(frame.iloc[24:])["encoded_features"]
            torch.testing.assert_close(model(v), loaded(v), rtol=0, atol=0)
            self.assertEqual(prep.state_dict(), loaded_prep.state_dict())
            with torch.no_grad():
                loaded.geotechnical_param.weight.zero_()
                loaded.geotechnical_param.bias.fill_(-1)
            result = loaded(v)
            torch.testing.assert_close(result, torch.tensor([[.5, 0.]]).expand(len(v), 2), rtol=0, atol=0)

    def test_existing_checkpoints_keep_exact_state_and_legacy_preprocessing(self):
        source = ROOT / "checkpoints/nepal_comparison_20260914"
        if not source.is_dir():
            self.skipTest("Local reference checkpoints unavailable.")
        for branch in ("baseline", "assisted"):
            payload = read_checkpoint(source / branch / "best.pt")
            model = load_checkpoint(source / branch / "best.pt", "cpu")
            self.assertEqual(set(model.state_dict()), set(payload["model_state_dict"]))
            config = deepcopy(payload["metadata"]["config"])
            validate_preprocessing(config, payload)
            config["modelparam"]["static_preprocessing"] = {"mode": "robust_asinh"}
            with self.assertRaisesRegex(ValueError, "Static preprocessing mode"):
                validate_preprocessing(config, payload)
            for key, value in model.state_dict().items():
                torch.testing.assert_close(value, payload["model_state_dict"][key], rtol=0, atol=0)
        inverse, prep, _ = load_inverse(source / "inverse_parameters.pt", "cpu")
        payload = torch.load(source / "inverse_parameters.pt", map_location="cpu", weights_only=True)
        self.assertEqual(inverse.config(), payload["model_config"])
        self.assertEqual(prep.state_dict(), payload["preprocessor_state"])


if __name__ == "__main__":
    unittest.main()

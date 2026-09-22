"""Regression coverage for the observed seed-420 LN zero-gradient failure."""
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parents[1] / "MLP-PINN"))
import numpy as np
import torch
from mlp_pinn import ParameterInverter, TabularPreprocessor, fit_inverse
from mlp_pinn.health import DegenerateInversionError, parameter_health, require_healthy
from mlp_pinn.inversion import _calibration_logits, _inverse_loss, export_parameters, load_inverse, save_inverse
from test_parameter_system import inverse_table


class InverseHealthTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(420)

    def smooth(self, **kwargs):
        return ParameterInverter(12, depth=2, hidden_units=16, normalization="layernorm",
                                 output_parameterization="bounded_phi_softplus", **kwargs)

    def test_negative_logits_retain_both_physical_gradients(self):
        model = self.smooth()
        raw = torch.tensor([[-2., -3.], [-.1, -.2]], requires_grad=True)
        p = model.parameters_from_raw(raw)
        p.sum().backward()
        self.assertTrue((raw.grad > 0).all())
        self.assertTrue((p[:, 0] > 0).all() and (p[:, 0] < math.pi / 3).all())
        self.assertTrue((p[:, 1] > 0).all())

    def test_initial_center_order_and_units(self):
        model = self.smooth()
        p = model.parameters_from_raw(model.geotechnical_param.bias.detach()[None])
        torch.testing.assert_close(p, torch.tensor([[math.radians(35), 10.]]))
        self.assertGreater(float(model.geotechnical_param.weight.std()), 0)

    def test_stable_bce_preserves_gradient_for_extreme_wrong_predictions(self):
        logits = torch.tensor([[100.], [-100.]], requires_grad=True)
        labels = torch.tensor([[0.], [1.]])
        loss = _inverse_loss(logits, labels, loss_name="bce_logits", positive_weight=5.)
        loss.sum().backward()
        torch.testing.assert_close(logits.grad, torch.tensor([[1.], [-5.]]))
        self.assertTrue(torch.isfinite(loss).all())

    def test_pga_g_units_match_explicit_si_conversion(self):
        parameters = torch.tensor([[.6, 5.], [.7, 8.]])
        slope, pga_g = torch.tensor([30., 40.]), torch.tensor([.6, .8])
        in_g = _calibration_logits(parameters, slope, pga_g, pga_scale=9.81)
        in_si = _calibration_logits(parameters, slope, pga_g * 9.81, pga_scale=1.)
        torch.testing.assert_close(in_g, in_si, rtol=0, atol=0)

    def test_smooth_checkpoint_and_export_roundtrip(self):
        model = self.smooth().freeze()
        frame = inverse_table(30).drop(columns="GLG")
        prep = TabularPreprocessor(include_lithology=False).fit(frame)
        x = prep.transform(frame)["encoded_features"]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "inverse.pt"
            save_inverse(path, model, prep, {"scope": "test"})
            loaded, restored, provenance = load_inverse(path, "cpu")
            self.assertEqual(loaded.config(), model.config())
            torch.testing.assert_close(loaded(x), model(x), rtol=0, atol=0)
            output = export_parameters(loaded, restored, provenance, frame, Path(tmp) / "p.npz")
            with np.load(output, allow_pickle=False) as a:
                self.assertEqual(a["feature_units"].tolist(), ["rad", "kPa/m"])
                self.assertTrue(json.loads(a["metadata_json"].item())["nondegenerate_export_required"])

    def test_constant_export_is_rejected_even_when_finite_and_in_range(self):
        model = self.smooth().freeze()
        frame = inverse_table(12).drop(columns="GLG")
        prep = TabularPreprocessor(include_lithology=False).fit(frame)
        with torch.no_grad():
            model.geotechnical_param.weight.zero_()
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(DegenerateInversionError, "constant"):
                export_parameters(model, prep, {}, frame, Path(tmp) / "bad.npz")
            self.assertFalse((Path(tmp) / "bad.npz").exists())

    def test_one_constant_parameter_is_also_rejected(self):
        h = parameter_health(np.column_stack((np.full(12, .6), np.arange(12) + 1)), self.smooth())
        with self.assertRaises(DegenerateInversionError):
            require_healthy(h, "test")

    def test_training_updates_weights_and_excludes_outer_labels(self):
        frame = inverse_table(60).drop(columns="GLG")
        # Keep the synthetic physics away from high-ratio clipping at initialization.
        frame["PGA_Usgs"] = .8
        frame["Slp_m"] = np.linspace(25, 40, 60)
        configuration = {"depth": 2, "hidden_units": 16, "normalization": "layernorm",
                         "output_parameterization": "bounded_phi_softplus"}
        training = {"epochs": 2, "batch_size": 12, "seed": 420, "verbose": False}
        with tempfile.TemporaryDirectory() as tmp:
            first, _, prov = fit_inverse(frame, frame.sample_id[:36], frame.sample_id[36:48],
                preprocessing={"include_lithology": False}, training=training, model_config=configuration,
                checkpoint_path=Path(tmp) / "first.pt", device="cpu")
            self.assertGreater(prov["health"]["first_update"]["max_weight_delta"], 0)
            self.assertGreater(prov["health"]["max_weight_delta_from_initial"], 0)
            frame.loc[48:, "Landslide"] = 1 - frame.loc[48:, "Landslide"]
            second, _, _ = fit_inverse(frame, frame.sample_id[:36], frame.sample_id[36:48],
                preprocessing={"include_lithology": False}, training=training, model_config=configuration,
                checkpoint_path=Path(tmp) / "second.pt", device="cpu")
            for key, value in first.state_dict().items():
                torch.testing.assert_close(value, second.state_dict()[key], rtol=0, atol=0)

    def test_original_ln_collapse_is_rejected_before_long_training(self):
        source = ROOT / "checkpoints/nepal_normalization_20260919/robust_ln/inverse_parameters.pt"
        if not source.is_file():
            self.skipTest("Local failure checkpoint unavailable")
        model, _, _ = load_inverse(source, "cpu")
        actual = model(torch.randn(64, 12)).detach().numpy()
        self.assertTrue(np.all(actual == [.5, 0.]))
        with self.assertRaises(DegenerateInversionError):
            require_healthy(parameter_health(actual, model), "seed-420 failure")


if __name__ == "__main__":
    unittest.main()

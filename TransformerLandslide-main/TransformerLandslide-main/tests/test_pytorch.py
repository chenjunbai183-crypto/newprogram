"""Regression tests for migration contracts and complete training/prediction paths."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch
from scipy import signal
from sklearn.model_selection import train_test_split

from src.annmodel import LandslideModel, StaticLandslide
from src.checkpoint import load_checkpoint, read_checkpoint, save_checkpoint
from src.common import PopulationBatchNorm1d, seed_everything
from src.evaluation import binary_metrics, prediction_groups
from src.experiments import experiment_config, predict_experiment, train_experiment, validate_preprocessing
from src.explanations import explain_waveforms, peak_segments
from src.preparedata import LandslideDataset, readTransformerData
from src.traintransformer import binary_loss, make_optimizer, trainmodel
from src.transformermodel import MultiHeadSelfAttention, TransformerLandslide, lsmodel

ROOT = Path(__file__).resolve().parents[1]


def small_params(**overrides):
    p = json.loads((ROOT / "params/paramsCombined.json").read_text())["modelparam"]
    p.update(timewindow=19, constwidth=6, constdepth=1, outfeatures=4, mlpunits=[8],
             trdropoutratio=0.0, dropoutratio=0.0, mlpdroupoutratio=0.0,
             attention_chunk_size=7, lr=0.01)
    p.update(overrides)
    return p


class ModelTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        seed_everything(17)

    def test_arbitrary_heads_and_combined_forward_backward(self):
        model = TransformerLandslide(small_params(num_heads=4, headsize=2))
        wave = torch.randn(5, 19, 3, requires_grad=True)
        static = torch.randn(5, 5)
        logits = model(wave, static)
        self.assertEqual(logits.shape, (5, 1))
        logits.square().mean().backward()
        self.assertTrue(torch.isfinite(wave.grad).all())
        for p in model.parameters():
            self.assertIsNotNone(p.grad)
            self.assertTrue(torch.isfinite(p.grad).all())

    def test_waveform_only_ignores_unused_covariates(self):
        model = TransformerLandslide(small_params(includeconst=False)).eval()
        wave = torch.randn(3, 19, 3)
        torch.testing.assert_close(model(wave), model([wave, torch.randn(3, 5)]))

    def test_legacy_pooling_feature_axis(self):
        model = TransformerLandslide(small_params(includeconst=False, depth=0, mlpunits=[]))
        with torch.no_grad():
            model.classifier.weight.fill_(1)
            model.classifier.bias.zero_()
        wave = torch.arange(2 * 19 * 3, dtype=torch.float32).reshape(2, 19, 3)
        torch.testing.assert_close(model(wave), wave.mean(2).sum(1, keepdim=True))

    def test_opt_in_temporal_pooling_variable_length(self):
        model = TransformerLandslide(small_params(pooling="time", includeconst=False)).eval()
        self.assertEqual(model(torch.randn(2, 7, 3)).shape, (2, 1))

    def test_invalid_shapes_rejected(self):
        model = TransformerLandslide(small_params())
        with self.assertRaises(ValueError):
            model(torch.randn(2, 18, 3), torch.randn(2, 5))
        with self.assertRaises(ValueError):
            model(torch.randn(2, 19, 3), torch.randn(2, 6))
        with self.assertRaises(ValueError):
            StaticLandslide(small_params())(torch.randn(5))

    def test_chunked_attention_matches_full_outputs_and_gradients(self):
        chunked = MultiHeadSelfAttention(3, 2, 1, chunk_size=4)
        full = deepcopy(chunked)
        full.chunk_size = 0
        a, b = torch.randn(2, 13, 3, requires_grad=True), None
        b = a.detach().clone().requires_grad_(True)
        ca, fb = chunked(a), full(b)
        torch.testing.assert_close(ca, fb, atol=2e-6, rtol=2e-5)
        ca.square().sum().backward()
        fb.square().sum().backward()
        torch.testing.assert_close(a.grad, b.grad, atol=3e-6, rtol=2e-5)
        for x, y in zip(chunked.parameters(), full.parameters()):
            torch.testing.assert_close(x.grad, y.grad, atol=3e-6, rtol=2e-5)

    def test_attention_dropout_disabled_for_inference(self):
        model = TransformerLandslide(small_params(trdropoutratio=0.6, includeconst=False)).eval()
        x = torch.randn(2, 19, 3)
        torch.testing.assert_close(model(x), model(x))

    def test_population_batchnorm_update_and_singleton(self):
        bn = PopulationBatchNorm1d(2)
        x = torch.tensor([[1., 3.], [5., 7.]])
        out = bn(x)
        torch.testing.assert_close(bn.running_mean, torch.tensor([0.03, 0.05]))
        torch.testing.assert_close(bn.running_var, torch.tensor([1.03, 1.03]))
        torch.testing.assert_close(out, (x - x.mean(0)) / torch.sqrt(x.var(0, unbiased=False) + 1e-3))
        self.assertTrue(torch.isfinite(bn(torch.ones(1, 2))).all())

    def test_compatibility_builders(self):
        for builder in (lsmodel(small_params()), LandslideModel(small_params())):
            self.assertIsInstance(builder.preparemodel(), torch.nn.Module)
            self.assertIsInstance(builder.optimizer, torch.optim.Adam)

    def test_probability_inference_partial_batch_and_mode_restore(self):
        model = StaticLandslide(small_params())
        values = np.random.randn(9, 5).astype("float32")
        before = model.const_tower.blocks[0][1].running_mean.clone()
        probabilities = model.predict(values, batch_size=4, device="cpu")
        self.assertEqual(probabilities.shape, (9, 1))
        self.assertTrue(((probabilities >= 0) & (probabilities <= 1)).all())
        self.assertTrue(model.training)
        torch.testing.assert_close(before, model.const_tower.blocks[0][1].running_mean)
        model.eval()
        np.testing.assert_allclose(probabilities, model(torch.from_numpy(values)).sigmoid().detach().numpy(),
                                   atol=2e-6)

    def test_empty_prediction(self):
        model = StaticLandslide(small_params())
        self.assertEqual(model.predict(np.empty((0, 5), dtype="float32")).shape, (0, 1))


class DataTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        rng = np.random.default_rng(12)
        self.wave = rng.normal(size=(30, 3, 40)).astype("float32")
        self.covar = np.column_stack((np.arange(30), rng.normal(size=(30, 4)))).astype("float32")
        self.labels = (np.arange(30) % 2).astype("float32")
        for name, values in {"time": self.wave, "covar": self.covar, "response": self.labels[:, None],
                             "usgsmetric": np.arange(30), "ariasmetric": np.ones((30, 1))}.items():
            np.save(self.root / f"{name}.npy", values)
        self.p = {name: f"{name}.npy" for name in ("time", "covar", "response", "usgsmetric", "ariasmetric")}
        self.p.update(testsize=0.2)

    def tearDown(self):
        self.temp.cleanup()

    def read(self, **overrides):
        return readTransformerData({**self.p, **overrides}, self.root).preparedata()

    def test_layout_split_and_original_seed_alignment(self):
        data = self.read()
        train, test = train_test_split(np.arange(30), test_size=0.2, random_state=420)
        np.testing.assert_array_equal(data.train_indices, train)
        np.testing.assert_array_equal(data.test_indices, test)
        np.testing.assert_array_equal(data.Xc_train[:, 0], train)
        np.testing.assert_array_equal(data.Y_train, self.labels[train])
        np.testing.assert_allclose(data.Xt_test, self.wave[test].swapaxes(1, 2))
        self.assertEqual(data.Xt_train.dtype, np.float32)

    def test_removezeros_filters_labels_and_tracks_source_rows(self):
        data = self.read(removezeros=True, inference=True)
        expected = np.flatnonzero(self.labels)
        np.testing.assert_array_equal(data.indices, expected)
        np.testing.assert_array_equal(data.Xc[:, 0], expected)
        self.assertEqual(len(data.Xt), len(data.Y))
        self.assertTrue((data.Y == 1).all())

    def test_pgv_add_and_only(self):
        reference = np.power(self.wave.max(axis=2).astype(float).prod(axis=1), 1 / 3)
        added = self.read(addPGV=True, inference=True)
        only = self.read(onlyPGV=True, inference=True)
        self.assertEqual(added.Xc.shape, (30, 6))
        self.assertEqual(only.Xc.shape, (30, 1))
        np.testing.assert_allclose(only.Xc[:, 0], reference, rtol=1e-6)
        np.testing.assert_array_equal(added.Xc[:, -1], only.Xc[:, 0])

    def test_metric_modes_and_terrain_without_waveforms(self):
        for mode in ("USGS", "Arias"):
            data = self.read(**{mode: True}, addPGV=True, inference=True)
            self.assertEqual(data.Xc.shape, (30, 6))
            self.assertEqual(data.Xt.shape, (30, 1))
        data = self.read(terrain=True, time="missing.npy", inference=True)
        self.assertEqual(data.Xt.shape, (30, 0))
        np.testing.assert_array_equal(data.Xc, self.covar)

    def test_filter_preserves_source_cutoff(self):
        data = self.read(Filter=True, fltfreq=0.5, dt=0.01, inference=True)
        b, a = signal.butter(4, 20 * 0.5 * 0.01, btype="lowpass")
        expected = signal.filtfilt(b, a, self.wave.swapaxes(1, 2), axis=1)
        np.testing.assert_allclose(data.Xt, expected, atol=1e-6)

    def test_inference_without_labels(self):
        data = self.read(inference=True, response=None)
        self.assertIsNone(data.Y)
        self.assertEqual(len(data.Xt), 30)

    def test_nonfinite_covar_zero_and_error_policies(self):
        covar = self.covar.copy()
        covar[0, 1:4] = [np.nan, np.inf, -np.inf]
        np.save(self.root / "covar.npy", covar)
        data = self.read(inference=True)
        np.testing.assert_array_equal(data.Xc[0, 1:4], 0)
        with self.assertRaises(ValueError):
            self.read(covariate_nonfinite="error")

    def test_invalid_data_contracts(self):
        with self.assertRaises(ValueError):
            self.read(terrain=True, USGS=True)
        with self.assertRaises(ValueError):
            self.read(Filter=True, fltfreq=20, dt=1)
        with self.assertRaises(FileNotFoundError):
            self.read(time="missing.npy")
        with self.assertRaises(ValueError):
            LandslideDataset(np.ones((3, 2)), np.array([0, 2, 1]))
        with self.assertRaises(ValueError):
            LandslideDataset((np.ones((3, 2)), np.ones((4, 2))))
        np.save(self.root / "response.npy", np.ones((29, 1)))
        with self.assertRaises(ValueError):
            self.read()

    def test_normalize_flag_does_not_change_source_scale(self):
        yes, no = self.read(normalize=True), self.read(normalize=False)
        np.testing.assert_array_equal(yes.Xc_train, no.Xc_train)
        np.testing.assert_array_equal(yes.Xt_train, no.Xt_train)

    def test_experiment_checkpoint_preserves_held_out_rows(self):
        config = experiment_config("onlyTerrain", ROOT)
        config["dataprepinargs"] = {**self.p, "terrain": True}
        config["modelparam"] = small_params()
        config["trainparam"].update(nepoch=2, batchsize=7, ckpt=str(self.root / "best.pt"), verbose=False)
        model, _, _ = train_experiment(config, self.root, "cpu")
        original = self.read(terrain=True)
        config["dataprepinargs"].update(random_state=123, testsize=0.4)
        p, y, rows, scores = predict_experiment(config, self.root, split="test", device="cpu")
        np.testing.assert_array_equal(rows, original.test_indices)
        np.testing.assert_array_equal(y, original.Y_test)
        np.testing.assert_allclose(p, model.predict(original.Xc_test), atol=1e-6)
        self.assertEqual(scores["n_samples"], len(rows))


class TrainingAndExplanationTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        seed_everything(12)

    def test_staircase_schedule_counts_optimizer_steps(self):
        model = StaticLandslide(small_params(lr=0.1, decay_steps=2, decay_rate=0.5))
        opt, schedule = make_optimizer(model)
        rates = []
        for _ in range(5):
            rates.append(opt.param_groups[0]["lr"])
            opt.step()
            schedule.step()
        np.testing.assert_allclose(rates, [0.1, 0.1, 0.05, 0.05, 0.025])

    def test_weighted_bce_is_opt_in_and_numerically_stable(self):
        logits, labels = torch.tensor([[100.], [-100.], [0.]]), torch.tensor([[1.], [0.], [1.]])
        p = small_params(weight_landslide=9, weight_nolandslide=2)
        unweighted = binary_loss(logits, labels, p)
        weighted = binary_loss(logits, labels, p, True)
        self.assertTrue(torch.isfinite(weighted))
        torch.testing.assert_close(weighted, unweighted * 9)

    def test_training_reduces_loss_and_restores_best_checkpoint(self):
        values = np.linspace(-2, 2, 41, dtype=np.float32)[:, None]
        labels = (values[:, 0] > 0).astype(np.float32)
        model = StaticLandslide(small_params(infeatures=1, constdepth=0, constwidth=8, lr=0.04))
        with tempfile.TemporaryDirectory() as tmp:
            history = trainmodel(model, values, labels, {
                "nepoch": 18, "batchsize": 7, "valsplit": 0.25, "device": "cpu",
                "ckpt": str(Path(tmp) / "model"), "verbose": False,
            })
            self.assertLess(history.history["loss"][-1], history.history["loss"][0])
            self.assertEqual(history.best_epoch, int(np.argmin(history.history["val_loss"])))
            loaded, payload = load_checkpoint(history.best_checkpoint, "cpu", True)
            self.assertEqual(payload["epoch"], history.best_epoch)
            np.testing.assert_allclose(model.predict(values), loaded.predict(values), atol=1e-7)

    def test_zero_validation_and_singleton_training_batch(self):
        model = StaticLandslide(small_params())
        with tempfile.TemporaryDirectory() as tmp:
            hist = trainmodel(model, np.ones((5, 5), dtype="float32"), np.array([0, 1, 0, 1, 0]), {
                "nepoch": 1, "batchsize": 2, "valsplit": 0, "device": "cpu",
                "ckpt": str(Path(tmp) / "model.pt"), "verbose": False})
            self.assertNotIn("val_loss", hist.history)
            self.assertEqual(read_checkpoint(hist.best_checkpoint)["epoch"], 0)

    def test_native_state_dict_roundtrip(self):
        for constructor in (StaticLandslide, TransformerLandslide):
            model = constructor(small_params()).eval()
            with tempfile.TemporaryDirectory() as tmp:
                path = save_checkpoint(model, Path(tmp) / "model.pt")
                restored = load_checkpoint(path, "cpu")
                for key, value in model.state_dict().items():
                    torch.testing.assert_close(value, restored.state_dict()[key])

    def test_gradient_ratio_keeps_tail_and_matches_single_sample_batches(self):
        model = TransformerLandslide(small_params()).eval()
        waves, static = np.random.randn(5, 19, 3).astype("float32"), np.random.randn(5, 5).astype("float32")
        a = explain_waveforms(model, waves, static, batch_size=2)
        b = explain_waveforms(model, waves, static, batch_size=1)
        self.assertEqual(a.shape, waves.shape)
        np.testing.assert_allclose(a, b, rtol=2e-3, atol=2e-3)

    def test_integrated_gradients_completeness_for_linear_logits(self):
        model = TransformerLandslide(small_params(depth=0, mlpunits=[], includeconst=False)).eval()
        with torch.no_grad():
            model.classifier.weight.fill_(0.05)
            model.classifier.bias.zero_()
        wave = np.random.randn(3, 19, 3).astype("float32") * 0.1
        scores = explain_waveforms(model, wave, method="integrated_gradients", steps=24, batch_size=2)
        expected = model.predict(wave)[:, 0] - model.predict(np.zeros_like(wave))[:, 0]
        np.testing.assert_allclose(scores.sum(axis=(1, 2)), expected, atol=2e-6)

    def test_peak_segments_preserve_edges_and_partial_bins(self):
        wave = np.array([[[9.], [2.], [3.], [4.], [5.]], [[1.], [2.], [3.], [4.], [9.]]])
        result = peak_segments(wave, wave, axis=0, segment_size=2)
        np.testing.assert_allclose(result["prepeakgm"][1], [1.5, 3.5])
        self.assertTrue(np.isnan(result["prepeakgm"][0]).all())
        np.testing.assert_allclose(result["postpeakgm"][0], [5.5, 3.5, 5.])
        self.assertEqual(result["postpeakgm"][1, 0], 9.)
        np.testing.assert_array_equal(result["postpeakgm"], result["postpeakshap"])

    def test_metrics_threshold_and_single_class_contract(self):
        scores = binary_metrics([0, 1, 1, 0], [0.1, 0.5, 0.8, 0.9])
        self.assertAlmostEqual(scores["binary_accuracy"], 0.5)
        self.assertAlmostEqual(scores["f1"], 0.5)
        self.assertIsNone(binary_metrics([0, 0], [0.1, 0.9])["auc"])

    def test_prediction_groups_are_disjoint_and_require_correct_timeseries(self):
        changed, both = prediction_groups([1, 1, 1, 0], [0.1, 0.1, 0.9, 0.1], [0.8, 0.1, 0.9, 0.9])
        np.testing.assert_array_equal(changed, [True, False, False, False])
        np.testing.assert_array_equal(both, [False, False, True, False])

    def test_checkpoint_rejects_changed_preprocessing_but_allows_new_files(self):
        config = experiment_config("FilteredSignal", ROOT)
        payload = {"model_type": "transformer", "metadata": {"config": deepcopy(config)}}
        config["dataprepinargs"]["time"] = "external/waveforms.npy"
        validate_preprocessing(config, payload)
        for key, value in (("Filter", False), ("dt", 0.2), ("time_layout", "NTC")):
            changed = deepcopy(config)
            changed["dataprepinargs"][key] = value
            with self.assertRaisesRegex(ValueError, key):
                validate_preprocessing(changed, payload)

    def test_explicit_validation_data(self):
        model = StaticLandslide(small_params())
        values = np.random.randn(9, 5).astype("float32")
        labels = np.arange(9) % 2
        with tempfile.TemporaryDirectory() as tmp:
            hist = trainmodel(model, values[:6], labels[:6], {
                "nepoch": 1, "batchsize": 2, "device": "cpu", "valsplit": 0,
                "ckpt": str(Path(tmp) / "model.pt"), "verbose": False,
            }, validation_data=(values[6:], labels[6:]))
            self.assertIn("val_loss", hist.history)


if __name__ == "__main__":
    unittest.main()

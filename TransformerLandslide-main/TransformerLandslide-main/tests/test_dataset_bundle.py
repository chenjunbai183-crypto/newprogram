"""Streaming storage and post-Transformer feature-fusion regression tests."""
from copy import deepcopy
import csv
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from src.bundle_experiments import _split, explain_bundle_experiment
from src.dataset_bundle import EarthquakeBundle, STATIC_FEATURES
from src.experiments import predict_experiment, train_experiment
from src.parameter_features import ParameterAugmentedTransformer
from test_pytorch import small_params


class DatasetBundleTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.n, self.length = 24, 19
        rng = np.random.default_rng(22)
        self.bank = rng.normal(size=(4, 3, self.length))
        self.mapping = np.arange(self.n, dtype=np.uint8) % 4
        self.covar = rng.normal(size=(self.n, 12)).astype("float32")
        self.labels = (np.arange(self.n) % 2).astype("int8")
        metadata = {"folders": ["dense", "indexed"], "static_feature_columns": [{"name": name} for name in STATIC_FEATURES],
                    "waveform_contract": {"components": ["E", "N", "U"], "samples_per_record": self.length}}
        (self.root / "metadata.json").write_text(json.dumps(metadata))
        for region in metadata["folders"]:
            folder = self.root / region
            folder.mkdir()
            np.save(folder / "covars_extended.npy", self.covar)
            np.save(folder / "labels.npy", self.labels)
            with (folder / "sample_index.csv").open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(["array_row_index", "unit_id"])
                writer.writerows((i, f"sample-{i}") for i in range(self.n))
            if region == "dense":
                np.save(folder / "v_TP_flt.npy", self.bank[self.mapping])
            else:
                np.save(folder / "waveform_bank.npy", self.bank)
                np.save(folder / "waveform_index.npy", self.mapping)
        self.config = {"model_type": "transformer", "modelparam": small_params(infeatures=12),
                       "dataprepinargs": {"bundle_root": str(self.root), "bundle_region": "indexed",
                            "time": str(self.root / "dense/v_TP_flt.npy"),
                            "covar": str(self.root / "indexed/covars_extended.npy"),
                            "response": str(self.root / "indexed/labels.npy"),
                            "testsize": 0.25, "random_state": 420},
                       "trainparam": {"nepoch": 2, "batchsize": 4, "valsplit": 0.25, "seed": 420,
                                      "num_workers": 0, "verbose": False, "ckpt": str(self.root / "stream/best.pt")}}

    def tearDown(self):
        self.temp.cleanup()

    def test_dense_and_indexed_batches_match_without_expansion(self):
        dense, indexed = EarthquakeBundle(self.root, "dense"), EarthquakeBundle(self.root, "indexed")
        self.assertIsInstance(indexed.waveforms, np.memmap)
        self.assertEqual(indexed.waveforms.shape[0], 4)
        for row in (0, 7, self.n - 1):
            np.testing.assert_array_equal(dense.waveform(row), indexed.waveform(row))
            batch = indexed.dataset([row])[0]
            np.testing.assert_array_equal(batch[0].numpy(), self.bank[self.mapping[row]].T.astype("float32"))
            self.assertEqual(batch[1].shape, (12,))
        self.assertNotEqual(dense.sample_ids[0], indexed.sample_ids[0])

    def test_invalid_waveform_map_and_csv_order_are_rejected(self):
        np.save(self.root / "indexed/waveform_index.npy", np.full(self.n, 4))
        with self.assertRaisesRegex(ValueError, "indices"):
            EarthquakeBundle(self.root, "indexed")
        path = self.root / "dense/sample_index.csv"
        lines = path.read_text().splitlines()
        lines[1], lines[2] = lines[2], lines[1]
        path.write_text("\n".join(lines) + "\n")
        with self.assertRaisesRegex(ValueError, "row_index"):
            EarthquakeBundle(self.root, "dense")

    def test_streaming_training_matches_unchanged_array_training(self):
        streamed, history, scores = train_experiment(self.config, self.root, "cpu")
        reference = deepcopy(self.config)
        reference["dataprepinargs"].pop("bundle_root")
        reference["dataprepinargs"].pop("bundle_region")
        reference["trainparam"]["ckpt"] = str(self.root / "array/best.pt")
        array_model, array_history, array_scores = train_experiment(reference, self.root, "cpu")
        for key, value in streamed.state_dict().items():
            torch.testing.assert_close(value, array_model.state_dict()[key], atol=0, rtol=0)
        self.assertEqual(history.history, array_history.history)
        self.assertEqual(scores, array_scores)
        probabilities, labels, rows, _ = predict_experiment(self.config, self.root, device="cpu")
        self.assertEqual(probabilities.shape, (6, 1))
        np.testing.assert_array_equal(labels, self.labels[rows])

    def test_assisted_streaming_uses_same_fusion_checkpoint_and_scope(self):
        bundle = EarthquakeBundle(self.root, "indexed")
        _, _, optimization, _ = _split(bundle, self.config)
        values = np.column_stack((np.linspace(.55, .9, self.n), np.linspace(1, 5, self.n))).astype("float32")
        metadata = {"format": "mlp-pinn-parameters-v1", "generator_frozen": True, "generator_sha256": "a" * 64,
                    "provenance": {"scope": "explicit_ids",
                        "fit_sample_ids": bundle.sample_ids[optimization[:-2]].tolist(),
                        "selection_sample_ids": bundle.sample_ids[optimization[-2:]].tolist()}}
        path = self.root / "physical.npz"
        np.savez(path, sample_ids=bundle.sample_ids[::-1], parameters=values[::-1],
                 feature_names=np.array(["friction_angle_rad", "cohesion_per_thickness_kpa_per_m"]),
                 feature_units=np.array(["rad", "kPa/m"]), metadata_json=np.array(json.dumps(metadata)))
        config = deepcopy(self.config)
        config["model_type"] = "parameter_transformer"
        config["modelparam"]["infeatures"] = 14
        config["dataprepinargs"]["geotechnical"] = str(path)
        model, _, _ = train_experiment(config, self.root, "cpu")
        np.testing.assert_array_equal(model.geotechnical_mean.numpy(), values[optimization].mean(0))
        probabilities, _, rows, _ = predict_experiment(config, self.root, device="cpu")
        self.assertEqual(probabilities.shape, (len(rows), 1))

    def test_held_out_bundle_changes_are_rejected(self):
        train_experiment(self.config, self.root, "cpu")
        values = self.covar.copy()
        values[0, 0] += 1
        np.save(self.root / "indexed/covars_extended.npy", values)
        with self.assertRaisesRegex(ValueError, "bundle changed"):
            predict_experiment(self.config, self.root, device="cpu")

    def test_streamed_attribution_preserves_all_rows(self):
        from src.explanations import explain_waveforms
        model, history, _ = train_experiment(self.config, self.root, "cpu")
        folder = self.root / "explanations"
        shape = explain_bundle_experiment(self.config, self.root, history.best_checkpoint,
                                          folder, device="cpu", method="integrated_gradients", steps=2, batch_size=5)
        self.assertEqual(shape, (self.n, self.length, 3))
        expected = explain_waveforms(model, self.bank[self.mapping].transpose(0, 2, 1).astype("float32"),
                                     self.covar, method="integrated_gradients", steps=2, batch_size=5)
        np.testing.assert_allclose(np.load(folder / "all_scores_3d.npy"), expected, atol=1e-7)

    def test_epoch_resume_restores_dropout_and_shuffle_rng_exactly(self):
        config = deepcopy(self.config)
        config["modelparam"].update(trdropoutratio=.15, mlpdroupoutratio=.2)
        config["trainparam"].update(nepoch=4, save_last=True)
        full, full_history, full_scores = train_experiment(config, self.root, "cpu")
        interrupted = deepcopy(config)
        interrupted["trainparam"].update(nepoch=2, ckpt=str(self.root / "resumed/best.pt"))
        train_experiment(interrupted, self.root, "cpu")
        interrupted["trainparam"].update(nepoch=4, resume=True)
        resumed, history, scores = train_experiment(interrupted, self.root, "cpu")
        self.assertEqual(full_history.history, history.history)
        self.assertEqual(full_scores, scores)
        for key, value in full.state_dict().items():
            torch.testing.assert_close(value, resumed.state_dict()[key], atol=0, rtol=0)


class FusionArchitectureTests(unittest.TestCase):
    def test_parameters_never_enter_waveform_encoder_and_fuse_before_final_mlp(self):
        torch.manual_seed(17)
        torch.set_num_threads(2)
        model = ParameterAugmentedTransformer(small_params(infeatures=14)).eval()
        with torch.no_grad():
            for module in model.const_tower.modules():
                if isinstance(module, torch.nn.Linear):
                    module.weight.fill_(0.03)
                    module.bias.fill_(0.1)
            model.const_output.weight.fill_(0.03)
            model.const_output.bias.fill_(0.1)
        observed = {"encoder_input": [], "encoder_output": [], "static_input": [], "static_output": [], "fusion": []}
        handles = [
            model.encoders[0].register_forward_pre_hook(lambda _, args: observed["encoder_input"].append(args[0].detach().clone())),
            model.encoders[-1].register_forward_hook(lambda _, args, out: observed["encoder_output"].append(out.detach().clone())),
            model.const_tower.register_forward_pre_hook(lambda _, args: observed["static_input"].append(args[0].detach().clone())),
            model.const_output.register_forward_hook(lambda _, args, out: observed["static_output"].append(out.detach().clone().relu())),
            model.mlp.register_forward_pre_hook(lambda _, args: observed["fusion"].append(args[0].detach().clone())),
        ]
        wave, static = torch.randn(3, 19, 3), torch.ones(3, 12)
        physical = torch.tensor([[.6, 1.], [.7, 2.], [.8, 3.]])
        try:
            with torch.no_grad():
                model(wave, static, physical)
                model(wave, static, physical + torch.tensor([.1, 2.]))
                model(wave, static + 1, physical)
        finally:
            for handle in handles:
                handle.remove()
        for index in range(3):
            torch.testing.assert_close(observed["encoder_input"][index], wave, atol=0, rtol=0)
            torch.testing.assert_close(observed["encoder_output"][index], observed["encoder_output"][0], atol=0, rtol=0)
            expected = torch.cat((observed["encoder_output"][index].mean(2), observed["static_output"][index]), dim=1)
            torch.testing.assert_close(observed["fusion"][index], expected, atol=0, rtol=0)
        torch.testing.assert_close(observed["static_input"][0], torch.cat((static, physical), 1), atol=0, rtol=0)
        self.assertGreater(float((observed["fusion"][0][:, 19:] - observed["fusion"][1][:, 19:]).abs().max()), 0)


if __name__ == "__main__":
    unittest.main()

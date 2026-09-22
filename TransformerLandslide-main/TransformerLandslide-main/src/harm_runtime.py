"""Real frozen checkpoint execution; never loads labels or expert probabilities."""
import importlib.util
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import torch

from .checkpoint import load_checkpoint
from .cross_event import frozen
from .dataset_bundle import STATIC_FEATURES
from .gain_expert import LazyWaveformExpert
from .harm_data import equal
from .parameter_gain import parameter_gain_features


class FrozenRuntime:
    def __init__(self, root, data, event, config):
        root = Path(root)
        sys.path.insert(0, str(root.parents[1] / "MLP-PINN"))
        from mlp_pinn.inversion import load_inverse
        start = time.perf_counter()
        spec = importlib.util.spec_from_file_location("harm_original_static_loader", root / data.baseline["student_loader"])
        loader = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(loader)
        self.student = frozen(loader.load_parameter_only(data.student_folder / "best.pt", device="cpu"))
        self.expert = frozen(load_checkpoint(data.expert_folder / "assisted/best.pt", device="cpu"))
        self.inverse, self.preprocessor, _ = load_inverse(data.expert_folder / "inverse_parameters.pt", device="cpu")
        frozen(self.inverse)
        folder = root / data.baseline["dataset_root"] / event
        # Mmap and slice only the prevalidated internal-validation row IDs.
        raw = np.load(folder / "covars_extended.npy", mmap_mode="r", allow_pickle=False)
        if (data.rows >= len(raw)).any():
            raise ValueError("Static row out of bounds.")
        self.raw = np.asarray(raw[data.rows], dtype=np.float32)
        del raw
        self.waves = np.load(folder / "waveform_bank.npy", mmap_mode="r", allow_pickle=False)
        mapping = np.load(folder / "waveform_index.npy", mmap_mode="r", allow_pickle=False)
        self.groups = np.asarray(mapping[data.rows], dtype=int)
        del mapping
        equal(self.groups.astype(str), data.batch.shared_group_ids, "runtime waveform group")
        index = pd.read_csv(folder / "sample_index.csv", usecols=["array_row_index", "unit_id", "station_distance_km"])
        equal(index.array_row_index.to_numpy(), np.arange(len(index)), "raw row index")
        equal((event + ":" + index.unit_id.iloc[data.rows].astype(str)).to_numpy(), data.batch.sample_ids, "raw sample identity")
        self.distance = index.station_distance_km.iloc[data.rows].to_numpy()
        self.data, self.config = data, config
        self.load_ms = (time.perf_counter() - start) * 1000
        self.input_paths = [folder / p for p in ("covars_extended.npy", "waveform_bank.npy", "waveform_index.npy", "sample_index.csv")]

    @torch.inference_mode()
    def common(self, positions, needs_student, needs_features):
        # Routing uses original unlabelled full-map neighborhood context. Charge
        # its actual full-map common/feature work to this independent fold run.
        rows = np.arange(len(self.raw)) if needs_features else np.asarray(positions)
        batch = self.config["benchmark"]["batch_size"]
        start = time.perf_counter()
        physical = []
        for offset in range(0, len(rows), batch):
            raw = self.raw[rows[offset:offset + batch]]
            encoded = self.preprocessor.transform(pd.DataFrame(raw, columns=STATIC_FEATURES))["encoded_features"]
            physical.append(self.inverse(torch.as_tensor(encoded, dtype=torch.float32)).cpu().numpy())
        physical = np.concatenate(physical)
        inverse_ms = (time.perf_counter() - start) * 1000
        np.testing.assert_allclose(physical, self.data.physical[rows], atol=2e-5, rtol=2e-5)
        student_ms, feature_ms = 0., 0.
        if needs_student:
            start = time.perf_counter()
            output = []
            # Preserve original exported inverse inputs/pS for exact baseline
            # compatibility, while independently checking fresh CPU inversion.
            for offset in range(0, len(rows), batch):
                part = rows[offset:offset + batch]
                output.append(self.student(torch.as_tensor(self.raw[part]),
                              torch.as_tensor(self.data.physical[part])).sigmoid().flatten().cpu().numpy())
            live = np.concatenate(output)
            student_ms = (time.perf_counter() - start) * 1000
            np.testing.assert_allclose(live, self.data.batch.student[rows],
                                       atol=self.config["execution_atol"], rtol=self.config["execution_rtol"])
            equal(live > .5, self.data.batch.student[rows] > .5, "live student classifications")
        if needs_features:
            start = time.perf_counter()
            scale = self.student.modelparam["static_preprocessing"]
            features = parameter_gain_features(self.raw, self.data.physical, self.data.batch.student,
                self.data.xy, self.groups, self.distance, scale["center"], scale["scale"],
                self.student.geotechnical_mean.cpu().numpy(), self.student.geotechnical_scale.cpu().numpy(),
                self.data.baseline["neighbors"])
            feature_ms = (time.perf_counter() - start) * 1000
            equal(features, self.data.batch.features, "live pre-call features")
        return dict(common_inverse_ms=inverse_ms, student_head_ms=student_ms,
                    pre_feature_ms=feature_ms, common_rows_executed=len(rows),
                    original_frozen_student_export_reused=True,
                    max_inverse_difference=float(np.max(np.abs(physical - self.data.physical[rows]))))

    def fresh_executor(self):
        # Every method/fold/repetition starts with a separate empty bank cache.
        return LazyWaveformExpert(self.expert, self.waves, self.groups, self.raw,
            batch_size=self.config["benchmark"]["batch_size"], physical_parameters=self.data.physical)

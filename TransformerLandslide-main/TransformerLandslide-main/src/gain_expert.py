"""Lazy deployment adapter for the existing frozen waveform/PINN expert."""
import time

import numpy as np
import torch

from .cross_event import cached_logits, encode_waveforms, require_frozen


class LazyWaveformExpert:
    """No labels or precomputed expert probabilities; cache only requested banks.

    physical_provider computes the frozen inverse on selected rows. Alternatively,
    physical_parameters reuses parameters already paid for by a 12+2 student;
    their inversion cost is then common to both arms, not additional expert cost.
    Loading weights is not counted as per-query compute.
    """
    def __init__(self, model, waveforms, waveform_indices, covariates, physical_provider=None,
                 batch_size=256, *, physical_parameters=None):
        require_frozen(model)
        self.model, self.waveforms = model, waveforms
        self.mapping, self.static = np.asarray(waveform_indices), np.asarray(covariates)
        if (self.mapping.shape != (len(self.static),) or self.mapping.dtype.kind not in "iu"
                or (self.mapping < 0).any() or (self.mapping >= len(waveforms)).any() or batch_size < 1):
            raise ValueError("Invalid expert row-to-bank mapping.")
        self.physical_provider, self.batch_size = physical_provider, batch_size
        if (physical_provider is None) == (physical_parameters is None):
            raise ValueError("Provide exactly one physical provider or already available parameter array.")
        self.physical = None if physical_parameters is None else np.asarray(physical_parameters)
        if self.physical is not None and (self.physical.shape != (len(self.static), 2)
                                         or not np.isfinite(self.physical).all()):
            raise ValueError("Physical parameters must be finite, row-aligned, and have two columns.")
        self.device = next(model.parameters()).device
        self.cache, self.encoded_groups, self.predicted_rows = {}, [], []
        self.encoding_ms, self.row_ms = 0., 0.

    def _sync(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    @torch.inference_mode()
    def encode(self, group):
        wave = torch.tensor(np.asarray(self.waveforms[group]).T[None], dtype=torch.float32, device=self.device)
        return encode_waveforms(self.model, wave)[0]

    @torch.inference_mode()
    def row_probabilities(self, rows):
        outputs = []
        for start in range(0, len(rows), self.batch_size):
            part = rows[start:start + self.batch_size]
            raw = self.static[part]
            values = self.physical_provider(raw) if self.physical is None else self.physical[part]
            physical = torch.as_tensor(values, dtype=torch.float32, device=self.device)
            encoded = torch.stack([self.cache[int(g)] for g in self.mapping[part]])
            static = torch.as_tensor(raw, dtype=torch.float32, device=self.device)
            outputs.append(cached_logits(self.model, encoded, static, physical).sigmoid().flatten().cpu().numpy())
        return np.concatenate(outputs) if outputs else np.empty(0, dtype=np.float32)

    @torch.inference_mode()
    def __call__(self, rows):
        require_frozen(self.model)
        rows = np.asarray(rows)
        if (rows.ndim != 1 or rows.dtype.kind not in "iu" or len(np.unique(rows)) != len(rows)
                or (rows < 0).any() or (rows >= len(self.static)).any()):
            raise ValueError("Expected distinct selected expert rows.")
        for group in np.unique(self.mapping[rows]):
            group = int(group)
            if group not in self.cache:
                self._sync()
                start = time.perf_counter()
                self.cache[group] = self.encode(group)
                self._sync()
                self.encoding_ms += (time.perf_counter() - start) * 1000
                self.encoded_groups.append(group)
        self._sync()
        start = time.perf_counter()
        output = self.row_probabilities(rows)
        self._sync()
        self.row_ms += (time.perf_counter() - start) * 1000
        self.predicted_rows.extend(rows.tolist())
        return output

    def profile(self, rows, repeats=3):
        """Offline cold-bank and warm-batch timing; clear the cache afterwards.

        This is a profiled linear cost proxy, not an exact end-to-end latency
        guarantee. Profiling expense belongs to development, not deployment.
        """
        rows = np.asarray(rows, dtype=np.int64)
        if not len(rows) or repeats < 1:
            raise ValueError("Nonempty profiling rows and positive repeat count required.")
        setup = {}
        for group in np.unique(self.mapping):
            self.encode(int(group))  # warm up kernels, then time fresh encoding
            samples = []
            for _ in range(repeats):
                self._sync()
                start = time.perf_counter()
                value = self.encode(int(group))
                self._sync()
                samples.append((time.perf_counter() - start) * 1000)
            self.cache[int(group)] = value
            setup[str(group)] = float(np.median(samples))
        self.row_probabilities(rows)
        samples = []
        for _ in range(repeats):
            self._sync()
            start = time.perf_counter()
            self.row_probabilities(rows)
            self._sync()
            samples.append((time.perf_counter() - start) * 1000 / len(rows))
        self.cache.clear()
        return {"setup_ms": setup, "row_ms": float(np.median(samples)),
                "profile_rows": len(rows), "repeats": repeats, "batch_size": self.batch_size,
                "device": str(self.device), "units": "milliseconds", "cost_is_linear_proxy": True}

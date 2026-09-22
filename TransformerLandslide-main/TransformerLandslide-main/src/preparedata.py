"""Original NumPy input contract and aligned PyTorch datasets.

The source's normalize flag never scaled inputs. It remains metadata only.
"""
from pathlib import Path

import numpy as np
from scipy import signal
from sklearn.model_selection import train_test_split
import torch
from torch.utils.data import Dataset


def float_array(value, name="inputs"):
    array = np.asarray(value, dtype=np.float32)
    if not np.isfinite(array).all():
        raise ValueError(f"{name} contains NaN or infinity.")
    return np.ascontiguousarray(array)


def input_tensors(xdata):
    arrays = tuple(xdata) if isinstance(xdata, (tuple, list)) else (xdata,)
    if not arrays:
        raise ValueError("At least one input array is required.")
    tensors = []
    for array in arrays:
        if isinstance(array, torch.Tensor):
            tensor = array.detach().to(device="cpu", dtype=torch.float32).contiguous()
            if not torch.isfinite(tensor).all():
                raise ValueError("Inputs contain NaN or infinity.")
        else:
            tensor = torch.from_numpy(float_array(array))
        if tensor.ndim < 2:
            raise ValueError("Inputs require [N,...,F]; reshape scalar features to [N,1].")
        tensors.append(tensor)
    if len({len(tensor) for tensor in tensors}) != 1:
        raise ValueError("All inputs must have the same sample count.")
    return tuple(tensors)


def binary_labels(values):
    if isinstance(values, torch.Tensor):
        values = values.detach().cpu().numpy()
    labels = np.asarray(values, dtype=np.float32)
    if labels.ndim == 2 and labels.shape[1] == 1:
        labels = labels[:, 0]
    if labels.ndim != 1 or not np.isfinite(labels).all() or not np.isin(labels, (0, 1)).all():
        raise ValueError("Labels must be finite binary values with shape [N] or [N,1].")
    return np.ascontiguousarray(labels)


class LandslideDataset(Dataset):
    def __init__(self, xdata, ydata=None):
        self.inputs = input_tensors(xdata)
        self.labels = None if ydata is None else torch.from_numpy(binary_labels(ydata)).unsqueeze(1)
        if self.labels is not None and len(self.labels) != len(self.inputs[0]):
            raise ValueError("Inputs and labels have different sample counts.")

    def __len__(self):
        return len(self.inputs[0])

    def __getitem__(self, index):
        values = tuple(tensor[index] for tensor in self.inputs)
        return values if self.labels is None else (*values, self.labels[index])


class readTransformerData:
    """Read .npy files; relative data paths resolve against base_dir."""
    def __init__(self, dataprepinargs, base_dir=None):
        self.dataparam = dict(dataprepinargs)
        self.base_dir = Path(base_dir or Path.cwd())

    def _load(self, key):
        if not self.dataparam.get(key):
            raise ValueError(f"dataprepinargs.{key} is required for this data mode.")
        path = Path(self.dataparam[key])
        path = path if path.is_absolute() else self.base_dir / path
        if not path.is_file():
            raise FileNotFoundError(f"Missing {key} data: {path}. Supply the original project .npy files.")
        return np.load(path, allow_pickle=False)

    def _covariates(self):
        covar = self._load("covar")
        if covar.ndim != 2:
            raise ValueError("Covariates must have shape [N,F].")
        return covar

    def _responses(self):
        if self.dataparam.get("inference", False) and not self.dataparam.get("response"):
            return None
        response = self._load("response")
        if response.ndim == 2 and response.shape[1] >= 1:
            response = response[:, 0]
        return binary_labels(response)

    def _waveforms(self):
        waveform = self._load("time")
        if waveform.ndim != 3:
            raise ValueError("Waveforms require [N,C,T], or [N,T,C] with time_layout='NTC'.")
        layout = self.dataparam.get("time_layout", "NCT")
        if layout == "NCT":
            waveform = waveform.swapaxes(1, 2)
        elif layout != "NTC":
            raise ValueError("time_layout must be NCT or NTC.")
        return float_array(waveform, "waveforms")

    def _add_metric(self, metric):
        metric = np.asarray(metric)
        if metric.ndim == 1:
            metric = metric[:, None]
        if metric.ndim != 2 or len(metric) != len(self.covar):
            raise ValueError("Ground-motion metrics must be [N] or [N,F], aligned with covariates.")
        if self.dataparam.get("onlyPGV", False):
            self.covar = metric
        elif self.dataparam.get("addPGV", False):
            self.covar = np.hstack((self.covar, metric))

    def _add_waveform_pgv(self):
        if self.dataparam.get("addPGV", False) or self.dataparam.get("onlyPGV", False):
            if self.time.shape[2] != 3:
                raise ValueError("The original PGV geometric mean requires three components.")
            mode = self.dataparam.get("pgv_mode", "legacy")
            if mode not in {"legacy", "absolute"}:
                raise ValueError("pgv_mode must be legacy or absolute.")
            values = np.abs(self.time) if mode == "absolute" else self.time
            peaks = np.max(values, axis=1).astype(np.float64)
            with np.errstate(invalid="ignore"):
                metric = np.power(peaks.prod(axis=1), 1.0 / 3.0)
            self._add_metric(metric)

    def readfiles(self):
        self.time, self.covar = self._waveforms(), self._covariates()
        self._add_waveform_pgv()
        self.response = self._responses()

    def readfilesFilter(self):
        self.time, self.covar = self._waveforms(), self._covariates()
        mode = self.dataparam.get("filter_mode", "legacy")
        if mode not in {"legacy", "hz"}:
            raise ValueError("filter_mode must be legacy or hz.")
        # Preserve the source's factor 20. hz opts into physical sampling dt.
        factor = 20 if mode == "legacy" else 2
        cutoff = factor * float(self.dataparam["fltfreq"]) * float(self.dataparam["dt"])
        if not 0 < cutoff < 1:
            raise ValueError("Low-pass normalized cutoff must lie strictly between 0 and 1.")
        b, a = signal.butter(4, cutoff, btype="lowpass")
        self.time = signal.filtfilt(b, a, self.time, axis=1)
        self._add_waveform_pgv()
        self.response = self._responses()

    def _read_metric(self, key):
        metric = self._load(key)
        self.covar = self._covariates()
        self._add_metric(metric)
        self.time = metric[:, None] if metric.ndim == 1 else metric
        self.response = self._responses()

    def readfilesUSGS(self):
        self._read_metric("usgsmetric")

    def readfilesArias(self):
        self._read_metric("ariasmetric")

    def readfilesTerrain(self):
        self.covar = self._covariates()
        self.response = self._responses()
        self.time = np.empty((len(self.covar), 0), dtype=np.float32)

    def preparedata(self):
        modes = [("USGS", self.readfilesUSGS), ("Arias", self.readfilesArias),
                 ("Filter", self.readfilesFilter), ("terrain", self.readfilesTerrain)]
        enabled = [reader for flag, reader in modes if self.dataparam.get(flag, False)]
        if len(enabled) > 1:
            raise ValueError("Enable only one of USGS, Arias, Filter, terrain.")
        (enabled[0] if enabled else self.readfiles)()
        n = len(self.covar)
        if len(self.time) != n or (self.response is not None and len(self.response) != n):
            raise ValueError("Waveforms, covariates, and labels must have the same sample count.")
        if not n:
            raise ValueError("The input dataset is empty.")
        self.indices = np.arange(n, dtype=np.int64)
        if self.dataparam.get("removezeros", False):
            if self.response is None:
                raise ValueError("removezeros requires response labels.")
            keep = self.response > 0
            self.time, self.covar, self.response = self.time[keep], self.covar[keep], self.response[keep]
            self.indices = self.indices[keep]
            if not len(self.indices):
                raise ValueError("removezeros removed every sample.")
        self.time = float_array(self.time, "waveforms/metrics")
        policy = self.dataparam.get("covariate_nonfinite", "zero")
        if policy == "zero":
            self.covar = np.nan_to_num(self.covar, nan=0.0, posinf=0.0, neginf=0.0)
        elif policy != "error":
            raise ValueError("covariate_nonfinite must be zero or error.")
        self.covar = float_array(self.covar, "covariates")
        if self.dataparam.get("inference", False):
            self.Xt, self.Xc, self.Y = self.time, self.covar, self.response
        else:
            if self.response is None:
                raise ValueError("Training requires response labels.")
            train, test = train_test_split(
                np.arange(len(self.indices)), test_size=self.dataparam.get("testsize", 0.1),
                random_state=int(self.dataparam.get("random_state", 420)),
                stratify=self.response if self.dataparam.get("stratify", False) else None,
            )
            self.Xt_train, self.Xt_test = self.time[train], self.time[test]
            self.Xc_train, self.Xc_test = self.covar[train], self.covar[test]
            self.Y_train, self.Y_test = self.response[train], self.response[test]
            self.train_indices, self.test_indices = self.indices[train], self.indices[test]
        self.time = self.covar = self.response = None
        return self

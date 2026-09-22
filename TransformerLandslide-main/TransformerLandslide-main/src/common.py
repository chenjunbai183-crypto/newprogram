"""Shared PyTorch layers, initialization, and notebook compatibility helpers."""
from copy import deepcopy
import math
import random

import numpy as np
import torch
from torch import nn


def seed_everything(seed=420):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device="auto"):
    if device is None or str(device) == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    result = torch.device(device)
    if result.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is unavailable; use --device cpu.")
    return result


def _initialize(tensor, name, fan_in, fan_out):
    if name == "zeros":
        nn.init.zeros_(tensor)
    elif name == "ones":
        nn.init.ones_(tensor)
    elif name in {"he_normal", "glorot_normal", "lecun_normal"}:
        variance = {"he_normal": 2 / fan_in, "glorot_normal": 2 / (fan_in + fan_out),
                    "lecun_normal": 1 / fan_in}[name]
        std = math.sqrt(variance) / 0.87962566103423978
        nn.init.trunc_normal_(tensor, std=std, a=-2 * std, b=2 * std)
    elif name in {"he_uniform", "glorot_uniform"}:
        bound = math.sqrt(6 / fan_in if name == "he_uniform" else 6 / (fan_in + fan_out))
        nn.init.uniform_(tensor, -bound, bound)
    else:
        raise ValueError(f"Unsupported initializer: {name}")


def linear(in_features, out_features, kernel="glorot_uniform", bias="zeros"):
    if min(in_features, out_features) < 1:
        raise ValueError("Dense layer dimensions must be positive.")
    layer = nn.Linear(in_features, out_features)
    _initialize(layer.weight, kernel, in_features, out_features)
    _initialize(layer.bias, bias, out_features, out_features)
    return layer


class PopulationBatchNorm1d(nn.Module):
    """Source-compatible population moving variance, eps=1e-3, momentum=0.99.

    Supports singleton batches. Built-in torch BatchNorm uses an unbiased
    running-variance estimate, which would change the source model's updates.
    """
    def __init__(self, features, eps=1e-3, momentum=0.99):
        super().__init__()
        self.eps, self.momentum = eps, momentum
        self.weight = nn.Parameter(torch.ones(features))
        self.bias = nn.Parameter(torch.zeros(features))
        self.register_buffer("running_mean", torch.zeros(features))
        self.register_buffer("running_var", torch.ones(features))

    def forward(self, x):
        if self.training:
            variance, mean = torch.var_mean(x, dim=0, unbiased=False)
            with torch.no_grad():
                self.running_mean.lerp_(mean.detach(), 1 - self.momentum)
                self.running_var.lerp_(variance.detach(), 1 - self.momentum)
        else:
            mean, variance = self.running_mean, self.running_var
        return (x - mean) * torch.rsqrt(variance + self.eps) * self.weight + self.bias


class StaticTower(nn.Module):
    def __init__(self, params):
        super().__init__()
        width, depth = int(params["constwidth"]), int(params["constdepth"])
        if depth < 0:
            raise ValueError("constdepth must be nonnegative.")
        scaling = params.get("static_preprocessing", {"mode": "none"})
        if scaling.get("mode", "none") == "none":
            self.input_scaler = nn.Identity()
        else:
            from .normalization import StaticInputScaler
            if int(params["infeatures"]) not in (12, 14):
                raise ValueError("Source static scaling requires the 12-field dataset interface.")
            self.input_scaler = StaticInputScaler(scaling)
        normalization = params.get("static_normalization", "legacy")
        if normalization not in {"legacy", "batchnorm", "layernorm"}:
            raise ValueError("static_normalization must be legacy, batchnorm, or layernorm.")
        norm_eps = float(params.get("static_normalization_eps", 1e-3))
        if not math.isfinite(norm_eps) or norm_eps <= 0:
            raise ValueError("Static normalization epsilon must be finite and positive.")
        kernel = params.get("kernel_initializer", "he_normal")
        bias = params.get("bias_initializer", "zeros")
        self.input_layer = linear(int(params["infeatures"]), width, kernel, bias)
        self.input_activation = nn.SELU()
        self.blocks = nn.ModuleList()
        for _ in range(depth):
            layers = [linear(width, width, kernel, bias)]
            if normalization == "layernorm":
                layers.append(nn.LayerNorm(width, eps=norm_eps))
            elif normalization == "batchnorm" or params.get("batchnormalization", False):
                layers.append(PopulationBatchNorm1d(width, eps=norm_eps))
            elif params.get("droupout", False):
                layers.append(nn.Dropout(float(params.get("dropoutratio", 0.0))))
            layers.append(nn.LeakyReLU(0.02))
            self.blocks.append(nn.Sequential(*layers))

    def forward(self, inputs):
        x = self.input_activation(self.input_layer(self.input_scaler(inputs)))
        for block in self.blocks:
            x = block(x)
        return x


class BinaryModel(nn.Module):
    """forward returns logits; predict and predict_proba return probabilities."""
    def __init__(self, modelparam):
        super().__init__()
        self.modelparam = deepcopy(dict(modelparam))
        if int(self.modelparam.get("n_classes", 1)) != 1:
            raise ValueError("Binary classification requires n_classes=1.")

    def predict(self, xdata, batch_size=16, device=None):
        from .inference import predict
        return predict(self, xdata, batch_size=batch_size, device=device)

    def predict_proba(self, *inputs):
        return torch.sigmoid(self(*inputs))

    def summary(self):
        print(self)
        count = sum(parameter.numel() for parameter in self.parameters())
        print(f"Trainable parameters: {count:,}")
        return count


class ModelBuilder:
    """Retains original builder calls; .model is a native torch.nn.Module."""
    def __init__(self, modelparam):
        self.modelparam = deepcopy(dict(modelparam))

    def build_model(self):
        return self.model_class(self.modelparam)

    def getclassificationModel(self):
        self.model = self.build_model()
        return self.model

    def getOptimizer(self):
        from .traintransformer import make_optimizer
        self.optimizer, self.scheduler = make_optimizer(self.model)
        return self.optimizer

    def compileModel(self, weights=None):
        if weights is not None:
            raise ValueError("Use trainparam.apply_class_weights and modelparam class weights.")
        self.model.optimizer, self.model.scheduler = self.optimizer, self.scheduler

    def preparemodel(self, weights=None):
        self.getclassificationModel()
        self.getOptimizer()
        self.compileModel(weights)
        return self.model

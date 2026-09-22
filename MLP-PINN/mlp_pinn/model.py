"""Two-parameter MLP with legacy and explicitly configured smooth outputs."""
import math
import torch
from torch import nn
from torch.nn import functional as F

FEATURE_NAMES = ("friction_angle_rad", "cohesion_per_thickness_kpa_per_m")
FEATURE_UNITS = ("rad", "kPa/m")


class PopulationBatchNorm(nn.Module):
    def __init__(self, features, eps=1e-3, momentum=0.99):
        super().__init__()
        self.eps, self.momentum = eps, momentum
        self.weight = nn.Parameter(torch.ones(features))
        self.bias = nn.Parameter(torch.zeros(features))
        self.register_buffer("running_mean", torch.zeros(features))
        self.register_buffer("running_var", torch.ones(features))

    def forward(self, inputs):
        if self.training:
            mean, variance = inputs.mean(0), inputs.var(0, unbiased=False)
            with torch.no_grad():
                self.running_mean.mul_(self.momentum).add_(mean.detach(), alpha=1 - self.momentum)
                self.running_var.mul_(self.momentum).add_(variance.detach(), alpha=1 - self.momentum)
        else:
            mean, variance = self.running_mean, self.running_var
        return (inputs - mean) * torch.rsqrt(variance + self.eps) * self.weight + self.bias


class ParameterInverter(nn.Module):
    """forward returns ONLY [phi in radians, c/t in kPa/m].

    Layer names and activation order match GallenModel.LandslideModel, so
    original MLP weights load strictly without the original repository.
    """
    def __init__(self, encoded_feature_count, depth=12, hidden_units=64,
                 normalization="batchnorm", normalization_eps=1e-3,
                 output_parameterization="legacy", phi_min_rad=0.0,
                 phi_max_rad=math.pi / 3, phi_initial_rad=math.radians(35),
                 cohesion_scale=10.0, cohesion_initial=10.0, output_weight_std=0.01):
        super().__init__()
        if encoded_feature_count < 1 or depth < 0 or hidden_units < 1:
            raise ValueError("Invalid MLP dimensions.")
        self.encoded_feature_count = int(encoded_feature_count)
        self.depth, self.hidden_units = int(depth), int(hidden_units)
        if normalization not in {"batchnorm", "layernorm"}:
            raise ValueError("Inverse normalization must be batchnorm or layernorm.")
        if not 0 < float(normalization_eps) < float("inf"):
            raise ValueError("Inverse normalization epsilon must be finite and positive.")
        self.normalization, self.normalization_eps = normalization, float(normalization_eps)
        if output_parameterization not in {"legacy", "bounded_phi_softplus"}:
            raise ValueError("Unknown geotechnical output parameterization.")
        self.output_parameterization = output_parameterization
        self.phi_min_rad, self.phi_max_rad = float(phi_min_rad), float(phi_max_rad)
        self.phi_initial_rad = float(phi_initial_rad)
        self.cohesion_scale, self.cohesion_initial = float(cohesion_scale), float(cohesion_initial)
        self.output_weight_std = float(output_weight_std)
        if output_parameterization != "legacy":
            if not (0 <= self.phi_min_rad < self.phi_initial_rad < self.phi_max_rad < math.pi / 2):
                raise ValueError("Require 0 <= phi_min < phi_initial < phi_max < pi/2 radians.")
            if not all(math.isfinite(v) and v > 0 for v in
                       (self.cohesion_scale, self.cohesion_initial, self.output_weight_std)):
                raise ValueError("Cohesion scale/initial value and output weight std must be finite and positive.")
        self.Sus_0 = nn.Linear(self.encoded_feature_count, self.hidden_units)
        self.hidden_layers, self.batch_normalizations = nn.ModuleDict(), nn.ModuleDict()
        for index in range(1, self.depth + 1):
            self.hidden_layers[f"Sus_{index}"] = nn.Linear(self.hidden_units, self.hidden_units)
            # Keep historical state-dict names so original BN checkpoints remain loadable.
            norm = (PopulationBatchNorm(self.hidden_units, eps=self.normalization_eps)
                    if normalization == "batchnorm" else nn.LayerNorm(self.hidden_units, eps=self.normalization_eps))
            self.batch_normalizations[f"BatchNorm_{index}"] = norm
        self.geotechnical_param = nn.Linear(self.hidden_units, 2)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.05)
                nn.init.normal_(module.bias, mean=0.0, std=0.05)
        if self.output_parameterization != "legacy":
            # Small nonzero weights retain variation and gradients to hidden layers.
            nn.init.normal_(self.geotechnical_param.weight, std=self.output_weight_std)
            fraction = (self.phi_initial_rad - self.phi_min_rad) / (self.phi_max_rad - self.phi_min_rad)
            scaled_q = self.cohesion_initial / self.cohesion_scale
            q_bias = scaled_q + math.log(-math.expm1(-scaled_q))
            with torch.no_grad():
                self.geotechnical_param.bias.copy_(torch.tensor(
                    [q_bias, math.log(fraction / (1 - fraction))]))

    def raw_heads(self, encoded_features):
        if isinstance(encoded_features, dict):
            encoded_features = encoded_features["encoded_features"]
        if encoded_features.ndim != 2 or encoded_features.shape[1] != self.encoded_feature_count:
            raise ValueError(f"Expected [N,{self.encoded_feature_count}] encoded features.")
        hidden = self.Sus_0(encoded_features)
        for index in range(1, self.depth + 1):
            hidden = self.hidden_layers[f"Sus_{index}"](hidden)
            hidden = F.relu(self.batch_normalizations[f"BatchNorm_{index}"](hidden))
        return self.geotechnical_param(hidden)

    def parameters_from_raw(self, raw):
        if self.output_parameterization == "legacy":
            original_heads = F.relu(raw)
            cohesion = F.relu(original_heads[:, 0])
            friction = torch.sigmoid(original_heads[:, 1])
        else:
            cohesion = self.cohesion_scale * F.softplus(raw[:, 0])
            friction = self.phi_min_rad + (self.phi_max_rad - self.phi_min_rad) * torch.sigmoid(raw[:, 1])
        return torch.stack((friction, cohesion), dim=1)

    def forward(self, encoded_features):
        return self.parameters_from_raw(self.raw_heads(encoded_features))

    def config(self):
        result = {"encoded_feature_count": self.encoded_feature_count,
                  "depth": self.depth, "hidden_units": self.hidden_units}
        # Preserve legacy generator fingerprints for the original BN configuration.
        if self.normalization != "batchnorm" or self.normalization_eps != 1e-3:
            result.update(normalization=self.normalization, normalization_eps=self.normalization_eps)
        if self.output_parameterization != "legacy":
            result.update(output_parameterization=self.output_parameterization,
                          phi_min_rad=self.phi_min_rad, phi_max_rad=self.phi_max_rad,
                          phi_initial_rad=self.phi_initial_rad, cohesion_scale=self.cohesion_scale,
                          cohesion_initial=self.cohesion_initial, output_weight_std=self.output_weight_std)
        return result

    def freeze(self):
        self.eval()
        self.requires_grad_(False)
        return self

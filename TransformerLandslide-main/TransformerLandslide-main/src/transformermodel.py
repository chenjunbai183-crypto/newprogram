"""PyTorch implementation of the original waveform/terrain transformer."""
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .common import BinaryModel, ModelBuilder, StaticTower, linear


class MultiHeadSelfAttention(nn.Module):
    """Independent key dimensions, including the original 3 features / 2 heads.

    Chunking queries retains attention to ALL keys. Activation checkpointing
    bounds saved activations when training on 6513-sample waveforms.
    """
    def __init__(self, features, heads, head_size, dropout=0.0,
                 chunk_size=256, checkpoint_attention=True):
        super().__init__()
        if min(features, heads, head_size) < 1 or chunk_size < 0:
            raise ValueError("Attention dimensions must be positive; chunk_size >= 0.")
        self.heads, self.head_size = heads, head_size
        self.dropout = float(dropout)
        if not 0 <= self.dropout < 1:
            raise ValueError("Attention dropout must be in [0,1).")
        self.chunk_size = int(chunk_size)
        self.checkpoint_attention = bool(checkpoint_attention)
        self.query = linear(features, heads * head_size)
        self.key = linear(features, heads * head_size)
        self.value = linear(features, heads * head_size)
        self.output = linear(heads * head_size, features)
        # Original attention kernels have rank-three Glorot fan dimensions.
        q_bound = (6.0 / (features * heads + features * head_size)) ** 0.5
        out_bound = (6.0 / (heads * head_size + heads * features)) ** 0.5
        with torch.no_grad():
            for projection in (self.query, self.key, self.value):
                projection.weight.uniform_(-q_bound, q_bound)
            self.output.weight.uniform_(-out_bound, out_bound)

    def _attention(self, query, key, value):
        return F.scaled_dot_product_attention(
            query, key, value, dropout_p=self.dropout if self.training else 0.0
        )

    def forward(self, inputs):
        batch, length, _ = inputs.shape

        def project(layer):
            return layer(inputs).reshape(batch, length, self.heads, self.head_size).transpose(1, 2)

        query, key, value = (project(p) for p in (self.query, self.key, self.value))
        chunk_size = self.chunk_size or length
        pieces = []
        for start in range(0, length, chunk_size):
            part = query[:, :, start:start + chunk_size]
            if self.checkpoint_attention and self.training and torch.is_grad_enabled():
                attended = checkpoint(self._attention, part, key, value, use_reentrant=False)
            else:
                attended = self._attention(part, key, value)
            pieces.append(attended)
        attended = torch.cat(pieces, dim=2).transpose(1, 2).reshape(batch, length, -1)
        return self.output(attended)


class TransformerEncoder(nn.Module):
    def __init__(self, params):
        super().__init__()
        features = int(params["timefeature"])
        dropout = float(params.get("trdropoutratio", 0.0))
        self.norm1 = nn.LayerNorm(features, eps=1e-6)
        self.attention = MultiHeadSelfAttention(
            features, int(params["num_heads"]), int(params["headsize"]), dropout,
            int(params.get("attention_chunk_size", 256)),
            params.get("checkpoint_attention", True),
        )
        self.dropout1 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(features, eps=1e-6)
        # Width-one convolutions equal Linear operations at each time step.
        self.ff1 = linear(features, int(params["ff_dim"]))
        self.dropout2 = nn.Dropout(dropout)
        self.ff2 = linear(int(params["ff_dim"]), features)

    def forward(self, inputs):
        residual = inputs + self.dropout1(self.attention(self.norm1(inputs)))
        return residual + self.ff2(self.dropout2(F.relu(self.ff1(self.norm2(residual)))))


class TransformerLandslide(BinaryModel):
    model_type = "transformer"

    def __init__(self, modelparam):
        super().__init__(modelparam)
        p = self.modelparam
        self.timewindow, self.timefeature = int(p["timewindow"]), int(p["timefeature"])
        self.includeconst = bool(p.get("includeconst", False))
        self.pooling = p.get("pooling", "legacy_features")
        if self.pooling not in {"legacy_features", "time"}:
            raise ValueError("pooling must be legacy_features or time.")
        if min(self.timewindow, self.timefeature) < 1 or int(p["depth"]) < 0:
            raise ValueError("Invalid transformer dimensions.")
        self.encoders = nn.ModuleList([TransformerEncoder(p) for _ in range(int(p["depth"]))])
        width = self.timewindow if self.pooling == "legacy_features" else self.timefeature
        if self.includeconst:
            self.const_tower = StaticTower(p)
            self.const_output = linear(int(p["constwidth"]), int(p["outfeatures"]))
            width += int(p["outfeatures"])
        mlp = []
        for units in p["mlpunits"]:
            mlp.extend([linear(width, int(units)), nn.ReLU(),
                        nn.Dropout(float(p.get("mlpdroupoutratio", 0.0)))])
            width = int(units)
        self.mlp = nn.Sequential(*mlp)
        self.classifier = linear(width, 1)

    def fit_static_scaler(self, training_covariates):
        """Persist source-only preprocessing with the model, without changing data."""
        if self.modelparam.get("static_preprocessing", {}).get("mode", "none") != "none":
            if not self.includeconst:
                raise ValueError("Static preprocessing requires the static branch.")
            self.modelparam["static_preprocessing"] = self.const_tower.input_scaler.fit(training_covariates)

    def forward(self, waveform, covariates=None):
        if isinstance(waveform, (tuple, list)):
            if len(waveform) != 2 or covariates is not None:
                raise ValueError("Use model(waveform, covariates) or model([waveform, covariates]).")
            waveform, covariates = waveform
        if waveform.ndim != 3 or waveform.shape[2] != self.timefeature:
            raise ValueError(f"Waveform must have shape [N,T,{self.timefeature}].")
        if waveform.shape[1] < 1 or (
            self.pooling == "legacy_features" and waveform.shape[1] != self.timewindow
        ):
            raise ValueError(f"Expected timewindow={self.timewindow}; got {waveform.shape[1]}.")
        x = waveform
        for encoder in self.encoders:
            x = encoder(x)
        # Source channels_first pooling received [N,T,C] and reduced C.
        x = x.mean(dim=2 if self.pooling == "legacy_features" else 1)
        if self.includeconst:
            if covariates is None or covariates.ndim != 2 or covariates.shape != (
                waveform.shape[0], int(self.modelparam["infeatures"])
            ):
                raise ValueError("Combined-model covariates must have shape [N,infeatures].")
            y = F.relu(self.const_output(self.const_tower(covariates)))
            x = torch.cat((x, y), dim=1)
        return self.classifier(self.mlp(x))


class lsmodel(ModelBuilder):
    model_class = TransformerLandslide

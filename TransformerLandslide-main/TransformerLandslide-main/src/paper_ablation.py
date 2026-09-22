"""Remove only the two proxy inputs with exactly paired remaining initialization."""
from copy import deepcopy
import torch
from torch import nn
import time
import numpy as np
from .parameter_features import ParameterAugmentedTransformer


class WithoutProxies(nn.Module):
    def __init__(self, parameters, waveform):
        super().__init__()
        self.modelparam = deepcopy(parameters)
        self.waveform = waveform
        reference = ParameterAugmentedTransformer(self.modelparam)
        self.const_tower, self.const_output = reference.const_tower, reference.const_output
        self.mlp, self.classifier = reference.mlp, reference.classifier
        original = self.const_tower.input_layer
        reduced = nn.Linear(12, original.out_features)
        with torch.no_grad():
            reduced.weight.copy_(original.weight[:, :12])
            reduced.bias.copy_(original.bias)
        self.const_tower.input_layer = reduced
        if waveform:
            self.encoders = reference.encoders
            self.encoders.requires_grad_(False).eval()
            self.pooling, self.timewindow = reference.pooling, reference.timewindow
        else:
            width = reference.timewindow if reference.pooling == "legacy_features" else reference.timefeature
            original = self.mlp[0]
            reduced = nn.Linear(int(parameters["outfeatures"]), original.out_features)
            with torch.no_grad():
                reduced.weight.copy_(original.weight[:, width:])
                reduced.bias.copy_(original.bias)
            self.mlp[0] = reduced

    def train(self, mode=True):
        super().train(mode)
        if self.waveform:
            self.encoders.eval()
        return self

    def forward(self, covariates, encoded=None):
        static = torch.relu(self.const_output(self.const_tower(covariates)))
        if self.waveform:
            static = torch.cat([encoded, static], dim=1)
        return self.classifier(self.mlp(static))


class CachedTraining(nn.Module):
    def __init__(self, base, bank):
        super().__init__()
        self.base, self.modelparam = base, base.modelparam
        self.register_buffer("bank", bank)

    def forward(self, group_ids, covariates):
        return self.base(covariates, self.bank[group_ids.long()] if self.base.waveform else None)


def load_ablation(path, device="cpu"):
    saved = torch.load(path, map_location="cpu", weights_only=False)
    model = WithoutProxies(saved["modelparam"], saved["waveform"])
    model.load_state_dict(saved["state_dict"])
    return model.to(device).eval()


@torch.inference_mode()
def encode_bank(model, waves, device):
    values = []
    for wave in waves:
        x = torch.as_tensor(wave.T[None].copy(), dtype=torch.float32, device=device)
        for encoder in model.encoders:
            x = encoder(x)
        values.append(x.mean(dim=2 if model.pooling == "legacy_features" else 1)[0])
    return torch.stack(values)


class UnassistedExpert:
    """Shared lazy waveform execution with no inverter or proxy parameter inputs."""
    def __init__(self, model, waves, groups, raw):
        self.model,self.waves,self.groups,self.raw=model,waves,np.asarray(groups,int),raw
        self.cache={};self.encoded_groups=[];self.predicted_rows=[]
        self.encoding_ms=self.row_ms=0.

    @torch.inference_mode()
    def __call__(self, rows):
        rows=np.asarray(rows,int)
        for group in np.unique(self.groups[rows]):
            if int(group) not in self.cache:
                start=time.perf_counter()
                self.cache[int(group)]=encode_bank(self.model,self.waves[int(group):int(group)+1],"cpu")[0]
                self.encoding_ms+=(time.perf_counter()-start)*1000
                self.encoded_groups.append(int(group))
        start=time.perf_counter();values=[]
        for i in range(0,len(rows),256):
            sub=rows[i:i+256]
            enc=torch.stack([self.cache[int(g)] for g in self.groups[sub]])
            values.append(self.model(torch.tensor(self.raw[sub]),enc).sigmoid().flatten().numpy())
        self.row_ms+=(time.perf_counter()-start)*1000
        self.predicted_rows.extend(rows.tolist())
        return np.concatenate(values) if values else np.empty(0)

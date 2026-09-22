"""Static terrain/ground-motion network in PyTorch."""
from .common import BinaryModel, ModelBuilder, StaticTower, linear


class StaticLandslide(BinaryModel):
    model_type = "ann"

    def __init__(self, modelparam):
        super().__init__(modelparam)
        self.const_tower = StaticTower(self.modelparam)
        self.classifier = linear(int(self.modelparam["constwidth"]), 1)

    def forward(self, covariates):
        if covariates.ndim != 2 or covariates.shape[1] != int(self.modelparam["infeatures"]):
            raise ValueError(f"Covariates must have shape [N,{self.modelparam['infeatures']}].")
        return self.classifier(self.const_tower(covariates))


class LandslideModel(ModelBuilder):
    model_class = StaticLandslide

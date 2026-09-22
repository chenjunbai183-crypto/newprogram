"""Label-free, three-module deployment runtime with shared waveform execution."""
import importlib.util
from pathlib import Path
import sys
import time
import numpy as np
import pandas as pd
from pyproj import Transformer
import torch
from .checkpoint import load_checkpoint
from .cross_event import frozen
from .dataset_bundle import STATIC_FEATURES
from .gain_expert import LazyWaveformExpert
from .parameter_gain import parameter_gain_features
from .paper_experiments import DATA, ROOT, SOURCE, read


class PaperRuntime:
    def __init__(self, split, event, rows=None):
        base=SOURCE/f"split_{split}"
        self.event,self.split=event,split
        self.config=read(base/"baseline_config.json")
        student=ROOT/self.config["student_runs"]/event/"best.pt"
        expert=ROOT/self.config["expert_runs"]/event
        spec=importlib.util.spec_from_file_location("paper_cheap_loader",ROOT/self.config["student_loader"])
        loader=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(loader)
        self.student=frozen(loader.load_parameter_only(student,"cpu"))
        self.expert=frozen(load_checkpoint(expert/"assisted/best.pt","cpu"))
        sys.path.insert(0,str(ROOT.parents[1]/"MLP-PINN"))
        from mlp_pinn.inversion import load_inverse
        self.inverse,self.prep,_=load_inverse(expert/"inverse_parameters.pt","cpu")
        frozen(self.inverse)
        self.read_inputs(rows)

    def read_inputs(self, rows=None):
        folder=DATA/self.event
        before=time.perf_counter()
        data=np.load(folder/"covars_extended.npy",mmap_mode="r")
        self.rows=np.arange(len(data)) if rows is None else np.asarray(rows,int)
        self.raw=np.asarray(data[self.rows]).copy()
        self.groups=np.asarray(np.load(folder/"waveform_index.npy",mmap_mode="r")[self.rows],int)
        self.waves=np.load(folder/"waveform_bank.npy",mmap_mode="r")
        index=pd.read_csv(folder/"sample_index.csv",usecols=["array_row_index","unit_id","longitude","latitude","station_distance_km"])
        np.testing.assert_array_equal(index.array_row_index,np.arange(len(index)))
        self.index=index.iloc[self.rows].reset_index(drop=True)
        self.crs=read(DATA/"metadata.json")["datasets"][self.event]["original_grid_crs"]
        geography=pd.read_csv(ROOT/self.config["spatial_reference"] / "splits" / f"{self.event}.csv",
                              usecols=["array_row_index","longitude","latitude"]).set_index("array_row_index").loc[self.rows]
        # Reuse the archived spatial protocol's coordinate serialization. Tiny
        # coordinate rounding changes on the regular grid can reorder tied kNNs.
        self.xy=np.column_stack(Transformer.from_crs("EPSG:4326",self.crs,always_xy=True).transform(geography.longitude,geography.latitude))
        self.input_ms=(time.perf_counter()-before)*1000

    @torch.inference_mode()
    def physical(self):
        encoded=self.prep.transform(pd.DataFrame(self.raw,columns=STATIC_FEATURES))["encoded_features"]
        return np.concatenate([self.inverse(torch.as_tensor(encoded[i:i+256],dtype=torch.float32)).numpy()
                               for i in range(0,len(encoded),256)])

    @torch.inference_mode()
    def cheap(self, physical):
        return np.concatenate([self.student(torch.tensor(self.raw[i:i+256]),torch.tensor(physical[i:i+256])).sigmoid().flatten().numpy()
                               for i in range(0,len(self.raw),256)])

    def features(self, physical, cheap):
        scale=self.student.modelparam["static_preprocessing"]
        return parameter_gain_features(self.raw,physical,cheap,self.xy,self.groups,self.index.station_distance_km.to_numpy(),
                   scale["center"],scale["scale"],self.student.geotechnical_mean.numpy(),self.student.geotechnical_scale.numpy(),16)

    def adapter(self, physical):
        return LazyWaveformExpert(self.expert,self.waves,self.groups,self.raw,batch_size=256,physical_parameters=physical)

"""Show label-free old/new block assignments and optimization coverage."""
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"tools")]
import numpy as np
import pandas as pd
from pyproj import Transformer
from scipy.stats import ks_2samp
from sklearn.model_selection import train_test_split
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch,Rectangle
from src.cross_event import write_json,write_csv
from setup_repartition_transfer import OUT,EVENTS,SEEDS,read


def main():
    assert not (OUT/"all_splits_prediction_freeze.json").exists(), "Create geometry audit before final scoring."
    colors=dict(adaptation_pool="#3b86b3",internal_validation="#efa33a",final_holdout="#aa4e6c",buffer="#a8a8a8",internal_buffer="#a8a8a8")
    titles=dict(adaptation_pool="Base adaptation",internal_validation="Gain supervision",final_holdout="Final holdout",buffer="Excluded buffers")
    fig,axes=plt.subplots(2,4,figsize=(15,9),layout="constrained")
    coverage=[]
    for row,event in enumerate(EVENTS):
        ds=ROOT.parents[1]/"Dataset"/event
        data_meta=read(ds.parent/"metadata.json")
        crs=data_meta["datasets"][event]["original_grid_crs"]
        idx=pd.read_csv(ds/"sample_index.csv",usecols=["array_row_index","longitude","latitude"])
        np.testing.assert_array_equal(idx.array_row_index,np.arange(len(idx)))
        xy=np.column_stack(Transformer.from_crs("EPSG:4326",crs,always_xy=True).transform(idx.longitude,idx.latitude))
        g=np.load(ds/"waveform_index.npy").reshape(-1)
        x=np.load(ds/"covars_extended.npy")
        files=[ROOT/"results/target_adaptation_aligned_20260915/splits"/f"{event}.csv"]+[
            OUT/f"split_{s}/geography/splits/{event}.csv" for s in SEEDS]
        for col,path in enumerate(files):
            split=pd.read_csv(path,usecols=["array_row_index","partition","spatial_block_id"])
            np.testing.assert_array_equal(split.array_row_index,idx.array_row_index)
            pool=split.loc[split.partition.eq("adaptation_pool"),"array_row_index"].to_numpy()
            fit,selection=train_test_split(pool,test_size=.3,random_state=420,shuffle=True)
            test=split.loc[split.partition.eq("final_holdout"),"array_row_index"].to_numpy()
            gain=split.loc[split.partition.eq("internal_validation"),"array_row_index"].to_numpy()
            p=x[fit,5]
            record=dict(event=event,scheme="old" if not col else str(SEEDS[col-1]),adaptation_pool_rows=len(pool),
                optimization_rows=len(fit),selection_rows=len(selection),gain_rows=len(gain),final_rows=len(test),
                final_unseen_group_fraction=float((~np.isin(g[test],np.unique(g[fit]))).mean()),
                final_precipitation_outside_fit_minmax=float(((x[test,5]<p.min())|(x[test,5]>p.max())).mean()),
                final_precipitation_outside_fit_01_99=float(((x[test,5]<np.quantile(p,.01))|(x[test,5]>np.quantile(p,.99))).mean()),
                precipitation_ks=float(ks_2samp(p,x[test,5]).statistic),
                buffered_out_fraction=float(split.partition.isin(["buffer","internal_buffer"]).mean()))
            coverage.append(record)
            ax=axes[row,col]
            for role in ("buffer","internal_buffer","adaptation_pool","internal_validation","final_holdout"):
                ids=split.loc[split.partition.eq(role),"array_row_index"].to_numpy()[::3]
                ax.scatter(xy[ids,0]/1000,xy[ids,1]/1000,s=.8,c=colors[role],edgecolors="none",rasterized=True)
            cells=np.unique(np.floor(xy/10000).astype(int),axis=0)
            for xx,yy in cells:
                ax.add_patch(Rectangle((xx*10,yy*10),10,10,facecolor="none",edgecolor="#666666",linewidth=.25,alpha=.45))
            ax.set_aspect("equal"); ax.set_xlabel("Easting (km)",fontsize=8)
            ax.set_ylabel(f"{event}\nNorthing (km)",fontsize=9)
            ax.set_title(("Old north holdout" if not col else f"New split {SEEDS[col-1]}")+f"\nUnseen waveform: {record['final_unseen_group_fraction']:.1%}",fontsize=10)
            ax.tick_params(labelsize=7)
    fig.legend(handles=[Patch(facecolor=colors[k],label=v) for k,v in titles.items()],loc="outside lower center",ncol=4,frameon=False)
    fig.suptitle("Fixed 10 km blocks and 1 km buffers | whole-block role reassignment | no labels used",fontsize=12)
    fig.savefig(OUT/"spatial_partitions.png",dpi=220);fig.savefig(OUT/"spatial_partitions.svg");plt.close(fig)
    write_json(OUT/"optimization_coverage.json",coverage);write_csv(OUT/"optimization_coverage.csv",coverage)
    print(OUT/"spatial_partitions.png")


if __name__=="__main__":main()

"""Create presentation terrain maps from DEMs and the current dataset bounds.

Run with D:/code/new-real/.venv/Scripts/python.exe. Inputs are read-only.
"""
from __future__ import annotations

import concurrent.futures
import hashlib
import json
import math
from pathlib import Path
import urllib.request

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager, patheffects
from matplotlib.colors import LightSource, LinearSegmentedColormap, Normalize
from matplotlib.cm import ScalarMappable
from matplotlib.ticker import FuncFormatter, MaxNLocator
import numpy as np
import pandas as pd
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import from_bounds
from rasterio.warp import reproject
from pyproj import Geod

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
CACHE = OUT / "source_cache"
CACHE.mkdir(exist_ok=True)
FONT = Path("C:/Windows/Fonts/msyh.ttc")
font_manager.fontManager.addfont(str(FONT))
plt.rcParams.update({
    "font.family": font_manager.FontProperties(fname=str(FONT)).get_name(),
    "axes.unicode_minus": False,
    "font.size": 11,
    "axes.edgecolor": "#b5bdbe",
    "axes.linewidth": 0.65,
    "text.color": "#1b3038",
    "xtick.color": "#566269",
    "ytick.color": "#566269",
    "savefig.facecolor": "white",
})
CMAP = LinearSegmentedColormap.from_list("quiet_terrain", [
    (0.00, "#789b70"), (0.18, "#a7b882"), (0.36, "#d1cd99"),
    (0.58, "#c3ad84"), (0.76, "#ac9784"), (0.91, "#d9d2c7"),
    (1.00, "#f6f4ed"),
])
GEOD = Geod(ellps="WGS84")
REGIONS = [
    dict(key="Nepal", stem="01_Nepal_terrain", zh="尼泊尔", en="Nepal", year=2015,
         dem=None, source="Copernicus GLO-90", ticks=[0, 2000, 4000, 6000, 8000, 9000], scale_km=50),
    dict(key="noto", stem="02_Noto_terrain", zh="日本能登", en="Noto", year=2024,
         dem="D:/code/new-1/raw/noto/dem/noto_cop30.tif", source="Copernicus GLO-30",
         ticks=[0, 150, 300, 450, 600], scale_km=10),
    dict(key="Kaikōura", stem="03_Kaikoura_terrain", zh="新西兰凯库拉", en="Kaikōura", year=2016,
         dem="D:/code/new-1/raw/kaikoura/dem/kaikoura_cop30.tif", source="Copernicus GLO-30",
         ticks=[0, 750, 1500, 2250, 3000], scale_km=25),
]


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def download_nepal(bounds):
    west, south, east, north = bounds
    tasks = []
    for lat in range(math.floor(south), math.ceil(north)):
        for lon in range(math.floor(west), math.ceil(east)):
            name = f"Copernicus_DSM_COG_30_N{lat:02d}_00_E{lon:03d}_00_DEM"
            url = f"https://copernicus-dem-90m.s3.amazonaws.com/{name}/{name}.tif"
            tasks.append((url, CACHE / f"{name}.tif"))

    def fetch(task):
        url, path = task
        if not path.exists():
            # This process uses a direct connection; a malformed system proxy is
            # not needed for the public, unauthenticated AWS elevation archive.
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            with opener.open(url, timeout=40) as response:
                content = response.read()
            path.write_bytes(content)
        with rasterio.open(path) as dem:
            assert dem.crs.to_epsg() == 4326 and dem.count == 1
        print(f"DEM available: {path.name}", flush=True)
        return dict(url=url, path=str(path), bytes=path.stat().st_size, sha256=sha256(path))

    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:
        results = list(pool.map(fetch, tasks))
    return results


def prepare(region):
    folder = ROOT / "Dataset" / region["key"]
    table = pd.read_csv(folder / "sample_index.csv")
    labels = np.load(folder / "labels.npy", mmap_mode="r")
    assert len(table) == len(labels)
    assert np.array_equal(table.array_row_index, np.arange(len(table)))
    lon, lat = table.longitude.to_numpy(), table.latitude.to_numpy()
    assert np.isfinite(lon).all() and np.isfinite(lat).all()
    sample_bounds = [float(lon.min()), float(lat.min()), float(lon.max()), float(lat.max())]
    w, s, e, n = sample_bounds
    px, py = (e - w) * .045, (n - s) * .045
    bounds = [w - px, s - py, e + px, n + py]
    w, s, e, n = bounds
    midlat = (s + n) / 2
    ratio = (e - w) * math.cos(math.radians(midlat)) / (n - s)
    width = 1600 if ratio >= 1 else max(900, round(1600 * ratio))
    height = max(900, round(width / ratio))
    transform = from_bounds(*bounds, width, height)
    z = np.full((height, width), np.nan, dtype="float32")
    if region["dem"] is None:
        source_files = download_nepal(bounds)
    else:
        p = Path(region["dem"])
        source_files = [dict(path=str(p), bytes=p.stat().st_size, sha256=sha256(p))]
    for source in source_files:
        with rasterio.open(source["path"]) as src:
            reproject(source=rasterio.band(src, 1), destination=z,
                      src_transform=src.transform, src_crs=src.crs, src_nodata=src.nodata,
                      dst_transform=transform, dst_crs="EPSG:4326", dst_nodata=np.nan,
                      resampling=Resampling.bilinear, init_dest_nodata=False, num_threads=2)
    coverage = float(np.isfinite(z).mean())
    assert coverage == 1, (region["key"], "DEM coverage incomplete", coverage)
    assert float(z.max()) <= region["ticks"][-1], (region["key"], "DEM exceeds color scale")
    norm = Normalize(region["ticks"][0], region["ticks"][-1], clip=True)
    _, _, dx = GEOD.inv(w, midlat, w + (e-w)/width, midlat)
    _, _, dy = GEOD.inv((w+e)/2, s, (w+e)/2, s + (n-s)/height)
    # True metric spacing and unit vertical exaggeration are used in hillshade.
    rgb = LightSource(azdeg=315, altdeg=45).shade(
        z, cmap=CMAP, norm=norm, vert_exag=1, dx=dx, dy=dy,
        blend_mode="soft", fraction=1)
    rgb[z <= 0, :3] = matplotlib.colors.to_rgb("#dbeaf1")
    region.update(bounds=bounds, ratio=ratio, image=rgb, norm=norm,
                  count=len(table), sample_bounds=sample_bounds,
                  provenance=dict(
                      region=region["key"], samples=len(table),
                      label_counts={str(int(v)):int((labels == v).sum()) for v in np.unique(labels)},
                      coordinates="EPSG:4326, longitude before latitude",
                      sample_bounds_wsen=sample_bounds, map_bounds_wsen=bounds,
                      sample_index_sha256=sha256(folder / "sample_index.csv"),
                      terrain_source=region["source"], source_files=source_files,
                      display_grid_shape=[height,width], display_spacing_m=[dx,dy],
                      display_resampling="bilinear", finite_dem_fraction=coverage,
                      display_elevation_minmax=[float(z.min()),float(z.max())],
                      color_scale_m=region["ticks"], vertical_exaggeration=1,
                      nonpositive_elevation_color="#dbeaf1",
                      water_display_note="Nonpositive DEM pixels styled pale blue; no independent water mask.",
                      terrain_only=True, sample_points_drawn=False))
    print(f"Ready: {region['key']}, {len(table):,} samples, DEM coverage {coverage:.1%}", flush=True)


def coordinate_label(value, position, latitude=False):
    hemisphere = ("N" if value >= 0 else "S") if latitude else ("E" if value >= 0 else "W")
    number = f"{abs(value):.2f}".rstrip("0").rstrip(".")
    return f"{number}°{hemisphere}"


def draw_map(ax, region, fontsize=10):
    w, s, e, n = region["bounds"]
    ax.imshow(region["image"], extent=(w,e,s,n), origin="upper", interpolation="antialiased")
    ax.set_xlim(w,e)
    ax.set_ylim(s,n)
    ax.set_aspect(1 / math.cos(math.radians((s+n)/2)))
    ax.xaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=3, steps=[1,2,5,10]))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=3, steps=[1,2,5,10]))
    ax.xaxis.set_major_formatter(FuncFormatter(coordinate_label))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value,pos: coordinate_label(value,pos,True)))
    ax.tick_params(labelsize=fontsize, length=3, pad=5)
    effects=[patheffects.withStroke(linewidth=3, foreground="white", alpha=.9)]
    ax.annotate("N", xy=(.925,.86), xytext=(.925,.95), xycoords="axes fraction",
                ha="center", va="center", fontsize=fontsize+1, fontweight="bold",
                arrowprops=dict(arrowstyle="<-", color="#263a3c", lw=1.3),
                path_effects=effects)
    sx, sy = w + (e-w)*.065, s + (n-s)*.075
    end, _, _ = GEOD.fwd(sx, sy, 90, region["scale_km"]*1000)
    for color, lw in [("white",5),("#253a3c",2)]:
        ax.plot([sx,end], [sy,sy], color=color, lw=lw, solid_capstyle="butt")
    ax.text((sx+end)/2, sy+(n-s)*.025, f"{region['scale_km']} km",
            ha="center", va="bottom", fontsize=fontsize, path_effects=effects)


def colorbar(fig, rect, region, fontsize=10):
    cax=fig.add_axes(rect)
    cb=fig.colorbar(ScalarMappable(norm=region["norm"],cmap=CMAP), cax=cax,
                   orientation="horizontal", ticks=region["ticks"])
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=fontsize, length=3)
    cb.set_label("高程（m）", fontsize=fontsize, labelpad=5)


def save_single(region):
    fig=plt.figure(figsize=(10,8),facecolor="white")
    fig.text(.095,.935,region["zh"], fontsize=25,weight="bold")
    fig.text(.095,.892,f"{region['en']}  ·  {region['year']} 年地震  ·  {region['count']:,} 个样本",fontsize=13,color="#56666a")
    maxw,maxh=7.95,4.95
    h=min(maxh,maxw/region["ratio"])
    w=h*region["ratio"]
    left=(10-w)/2/10
    bottom=(1.57+(maxh-h)/2)/8
    ax=fig.add_axes([left,bottom,w/10,h/8])
    draw_map(ax,region,11)
    colorbar(fig,[.30,.125,.4,.018],region,10)
    fig.text(.5,.042,f"按当前数据集样本范围制图  |  地形：{region['source']}",
             fontsize=9,color="#69777a",ha="center")
    target=OUT/f"{region['stem']}.png"
    fig.savefig(target,dpi=300)
    plt.close(fig)
    return target


def save_overview():
    fig=plt.figure(figsize=(16,9),facecolor="white")
    fig.text(.045,.925,"三个地震滑坡数据集",fontsize=28,weight="bold")
    fig.text(.045,.877,"区域地形概览",fontsize=15,color="#617076")
    ratios=np.array([r["ratio"] for r in REGIONS])
    map_height=(16-1.6-1.1)/ratios.sum()
    widths=ratios*map_height
    left=.8
    bottom=2.30
    for width,region in zip(widths,REGIONS):
        fig.text(left/16,.794,region["zh"],fontsize=18,weight="bold")
        fig.text(left/16,.750,f"{region['en']} · {region['year']} · {region['count']:,} 个样本",
                 fontsize=11,color="#56666a")
        ax=fig.add_axes([left/16,bottom/9,width/16,map_height/9])
        draw_map(ax,region,9.3)
        cbw=width*.70
        colorbar(fig,[(left+(width-cbw)/2)/16,.178,cbw/16,.013],region,9)
        left+=width+.55
    fig.text(.5,.076,"制图范围按当前样本坐标范围适度外扩；各图色标独立。",ha="center",fontsize=10,color="#617076")
    fig.text(.5,.038,"地形：Nepal — Copernicus GLO-90；Noto / Kaikōura — Copernicus GLO-30  |  数据来源与说明见同目录文件",ha="center",fontsize=8.5,color="#788387")
    path=OUT/"00_three_datasets_terrain_overview.png"
    fig.savefig(path,dpi=300)
    plt.close(fig)
    return path


def main():
    for region in REGIONS:
        prepare(region)
    files=[save_single(region) for region in REGIONS]
    files.insert(0,save_overview())
    (OUT/"map_provenance.json").write_text(json.dumps({
        "created_date":"2026-09-19", "dataset_root":str(ROOT/"Dataset"),
        "dataset_version":"qgis-static-aligned-20260915", "maps":[r["provenance"] for r in REGIONS],
        "outputs":[dict(path=str(p),bytes=p.stat().st_size,sha256=sha256(p)) for p in files],
    },ensure_ascii=False,indent=2),encoding="utf-8")
    print("Created:\n"+"\n".join(str(p) for p in files),flush=True)


if __name__ == "__main__":
    main()

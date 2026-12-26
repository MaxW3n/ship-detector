"""Save the lake part of each radar scene (VH and VV, full resolution) plus its geometry files."""
import json, os, sys, time, warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, requests, rasterio
from rasterio.windows import Window
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lakeships.geo import SceneGeo, LakeMask

warnings.filterwarnings('ignore', category=rasterio.errors.NotGeoreferencedWarning)
os.environ.update(GDAL_DISABLE_READDIR_ON_OPEN='EMPTY_DIR', GDAL_HTTP_MULTIRANGE='YES', GDAL_HTTP_MERGE_CONSECUTIVE_RANGES='YES', GDAL_HTTP_MAX_RETRY='4')
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/radar"

def main(which, meta_only):
    feats = sorted(json.load(open(ROOT/"data"/os.environ.get("SCENES", "scenes.json")))["features"], key=lambda f: f["properties"]["datetime"])
    tok = requests.get("https://planetarycomputer.microsoft.com/api/sas/v1/token/sentinel-1-grd", timeout=60).json()["token"]
    mask = LakeMask(ROOT/"data/lake_mask.npz")
    for i in which or range(len(feats)):
        f, t0 = feats[i], time.time()
        p, day = f["properties"], f["properties"]["datetime"][:10]
        d = OUT/day; d.mkdir(parents=True, exist_ok=True)
        base = f["assets"]["vh"]["href"].split("/measurement/")[0]
        for name in ("annotation/iw-vh.xml", "annotation/calibration/calibration-iw-vh.xml", "annotation/calibration/noise-iw-vh.xml"):
            q = d/Path(name).name
            if not q.exists():
                r = requests.get(f"{base}/{name}?{tok}", timeout=60); r.raise_for_status(); q.write_bytes(r.content)
        with rasterio.open(f["assets"]["vh"]["href"] + "?" + tok) as s:
            H, W = s.height, s.width
        geo = SceneGeo.from_file(d/"iw-vh.xml")
        rr, cc = np.meshgrid(np.arange(0, H, 20), np.arange(0, W, 20), indexing="ij")
        inlake = mask.shore_km(*geo.to_lonlat(rr, cc)) > 0
        r, c = np.where(inlake)
        r0, r1 = max(0, r.min()*20-20)//1024*1024, min(H, r.max()*20+40)
        c0, c1 = max(0, c.min()*20-20)//1024*1024, min(W, c.max()*20+40)
        json.dump(dict(id=f["id"], start=p["start_datetime"], end=p["end_datetime"], height=H, width=W,
                       row0=int(r0), col0=int(c0), orbit=p["sat:relative_orbit"],
                       residual_px=geo.residual_px.tolist()), open(d/"meta.json", "w"))
        if meta_only: print(day, "meta ok, inverse residual px", geo.residual_px.round(2), flush=True); continue
        for band in ("vh", "vv"):
            dest = d/f"{band}.tif"
            if dest.exists(): continue
            url = f["assets"][band]["href"] + "?" + tok
            def strip(r):  # one 1024-row strip, on its own connection
                with rasterio.open(url) as s: return s.read(1, window=Window(int(c0), int(r), int(c1-c0), int(min(1024, r1-r))))
            with ThreadPoolExecutor(8) as ex: a = np.concatenate(list(ex.map(strip, range(int(r0), int(r1), 1024))))
            keep = np.repeat(np.repeat(inlake, 20, 0), 20, 1)[r0:r1, c0:c1]
            a[~keep] = 0
            tmp = d/f"{band}.part.tif"
            with rasterio.open(tmp, "w", driver="GTiff", height=a.shape[0], width=a.shape[1], count=1, dtype="uint16",
                               compress="zstd", tiled=True, nodata=0) as o: o.write(a, 1)
            tmp.rename(dest)
        print(day, a.shape, f"{sum(x.stat().st_size for x in d.glob('*.tif'))/1e6:.0f} MB {time.time()-t0:.0f}s", flush=True)

if __name__ == "__main__":
    a = sys.argv[1:]; main([int(x) for x in a if x != "--meta"], "--meta" in a)

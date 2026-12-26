"""Find new Sentinel-1 passes over the watch area, detect objects, and save them with small pictures."""
import json, os, sys, time, warnings
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
import joblib, numpy as np, pandas as pd, rasterio, requests
from PIL import Image
from rasterio.windows import Window
from lakeships.detect import P, bright_mask, measure
from lakeships.geo import SceneGeo
from . import length
from .mask import Mask, W, S, E, N
warnings.filterwarnings("ignore", category=rasterio.errors.NotGeoreferencedWarning)
os.environ.update(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_MERGE_CONSECUTIVE_RANGES="YES", GDAL_HTTP_MULTIRANGE="YES", GDAL_HTTP_MAX_RETRY="4")
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/baltic/scenes"
API = "https://planetarycomputer.microsoft.com/api"
SEA_LEVEL_M = 17.0      # height of the Gulf of Finland above the WGS84 ellipsoid
TILE, PAD = 2048, 80

def find(days, end=None):
    """Detailed-mode (IW) scenes over the watch area, oldest first."""
    end = end or datetime.now(timezone.utc); fmt = "%Y-%m-%dT%H:%M:%SZ"
    r = requests.post(f"{API}/stac/v1/search", timeout=60, json={"collections": ["sentinel-1-grd"], "bbox": [W, S, E, N], "limit": 200,
                      "datetime": f"{(end - timedelta(days=days)).strftime(fmt)}/{end.strftime(fmt)}"}); r.raise_for_status()
    f = [x for x in r.json()["features"] if x["properties"]["sar:instrument_mode"] == "IW" and "vh" in x["assets"]]
    return sorted(f, key=lambda x: x["properties"]["start_datetime"])

def process(f, mask, threads=8):
    """Read only blocks with open water in the watch area, detect, and save. Returns the objects."""
    t0, p = time.time(), f["properties"]; d = OUT / f["id"]; d.mkdir(parents=True, exist_ok=True)
    tok = requests.get(f"{API}/sas/v1/token/sentinel-1-grd", timeout=60).json()["token"]
    url = f["assets"]["vh"]["href"] + "?" + tok
    x = requests.get(f["assets"]["vh"]["href"].split("/measurement/")[0] + "/annotation/iw-vh.xml?" + tok, timeout=60); x.raise_for_status()
    (d/"iw-vh.xml").write_bytes(x.content)
    geo = load_geo(d)
    with rasterio.open(url) as s: H, Wd = s.shape
    start, end = pd.Timestamp(p["start_datetime"]), pd.Timestamp(p["end_datetime"])

    def tile(rc):
        r, c = rc; r0, c0, r1, c1 = max(0, r-PAD), max(0, c-PAD), min(H, r+TILE+PAD), min(Wd, c+TILE+PAD)
        gr, gc = np.meshgrid(np.arange(r0, r1+4, 4), np.arange(c0, c1+4, 4), indexing="ij")
        far = mask.shore_km(*geo.to_lonlat(gr, gc)) > P["shore_km"]
        if not far.any(): return [], 0
        with rasterio.open(url) as s: vh = s.read(1, window=Window(c0, r0, c1-c0, r1-r0))
        valid = np.repeat(np.repeat(far, 4, 0), 4, 1)[:r1-r0, :c1-c0] & (vh > 0)
        if not valid.any(): return [], 0
        hit, snr, mean = bright_mask(vh, valid, P["k"], P["inner"], P["outer"], P["k_mask"]); out = []
        for o in measure(vh, vh, hit, snr, mean, P["grow"], P["min_px"]):
            i, j = round(o["row"]), round(o["col"]); o["row"] += r0; o["col"] += c0
            if r <= o["row"] < r+TILE and c <= o["col"] < c+TILE:
                o["chip"] = chip(vh, i, j); out.append(o)
        return out, int(valid[r-r0:r-r0+TILE, c-c0:c-c0+TILE].sum())
    with ThreadPoolExecutor(threads) as ex: res = list(ex.map(tile, [(r, c) for r in range(0, H, TILE) for c in range(0, Wd, TILE)]))
    objs = [o for a, _ in res for o in a]; chips = [o.pop("chip") for o in objs]; o = pd.DataFrame(objs)
    if len(o):
        o["lon"], o["lat"] = geo.to_lonlat(o.row, o.col); o["incidence"], o["slant_range_m"] = geo.incidence_and_range(o.row, o.col)
        o["shore_km"] = mask.shore_km(o.lon, o.lat); o["t"] = (start + (end - start) * (o.row / H)).map(lambda v: v.timestamp())
        xy, s = o[["row", "col"]].to_numpy() * 10, o.peak_snr.to_numpy(); dist = np.hypot(*(xy[:, None] - xy[None]).transpose(2, 0, 1))
        o["side_echo"] = ((dist < 700) & (s[None] > 10 * s[:, None])).any(1)
        o["length_m"] = np.exp(joblib.load(length.FILE).predict(length.features(o)))
        for k, v in zip(("ve_row", "vn_row", "ve_col", "vn_col"), axes(geo, o.row, o.col)): o[k] = v
        o["n"] = range(len(o)); np.savez_compressed(d/"chips.npz", chips=np.stack(chips))
    o.to_parquet(d/"objects.parquet")
    lon, lat = geo.to_lonlat(np.array([0, 0, H, H]), np.array([0, Wd, Wd, 0]))
    json.dump(dict(id=f["id"], start=p["start_datetime"], end=p["end_datetime"], platform=p["platform"], orbit=p["sat:relative_orbit"], direction=p["sat:orbit_state"],
                   outline=np.c_[lon, lat].round(4).tolist(), searched_km2=round(sum(n for _, n in res) * 1e-4), objects=len(o)), open(d/"meta.json", "w"))
    print(f["id"][:32], len(o), "objects", round(sum(n for _, n in res) * 1e-4), "km2", f"{time.time()-t0:.0f}s", flush=True)

def load_geo(d):
    from lakeships.geo import read_grid
    g = read_grid(d/"iw-vh.xml"); return SceneGeo(g, level_m=SEA_LEVEL_M, origin=(g[:, 2].mean(), g[:, 3].mean()))

def axes(geo, row, col):
    """East and north parts of the unit vectors along the satellite's track (rows) and away from it (columns)."""
    row, col = np.asarray(row, float), np.asarray(col, float); a = geo.to_lonlat(row, col); out = []
    for dr, dc in ((50, 0), (0, 50)):
        b = geo.to_lonlat(row+dr, col+dc); e, n = (b[0]-a[0]) * 111320 * np.cos(np.radians(a[1])), (b[1]-a[1]) * 111200; m = np.hypot(e, n); out += [e/m, n/m]
    return out

def chip(vh, i, j, h=32):
    a = np.zeros((2*h, 2*h), "uint16"); r0, c0 = i-h, j-h; sr, sc = slice(max(r0, 0), min(i+h, vh.shape[0])), slice(max(c0, 0), min(j+h, vh.shape[1]))
    a[sr.start-r0:sr.stop-r0, sc.start-c0:sc.stop-c0] = vh[sr, sc]; return a

def draw_chip(a, descending):
    v = a.astype(float); w = v[v > 0]; lo, hi = np.log(np.percentile(w, 10)), np.log(max(v[22:42, 22:42].max(), 2))
    g = (np.clip((np.log(np.maximum(v, 1)) - lo) / max(hi - lo, .1), 0, 1) * 255).astype("uint8"); g[v == 0] = 0
    return Image.fromarray(g[:, ::-1] if descending else g[::-1])      # north roughly up

if __name__ == "__main__":     # python -m baltic.radar 14   processes any unprocessed scenes from the last 14 days
    m = Mask(); part, of = (int(sys.argv[2]), int(sys.argv[3])) if len(sys.argv) > 3 else (0, 1)
    for f in find(float(sys.argv[1]))[part::of]:
        if not (OUT / f["id"] / "meta.json").exists(): process(f, m)

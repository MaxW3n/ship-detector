"""Replay of the Russian cruiser Moskva, April 2022: run the detector on free Sentinel-1 passes around the strike.

The search area is fixed in advance and the published position is used only to compare afterwards.
Run: .venv/bin/python -m baltic.moskva
"""
import json, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import joblib, numpy as np, pandas as pd, rasterio, requests
from PIL import Image
from rasterio.windows import Window
from lakeships.detect import P, bright_mask, measure
from lakeships.geo import SceneGeo, read_grid
from . import length
from .radar import API, ROOT, chip, draw_chip
OUT = ROOT / "data/blacksea"
BOX = (30.0, 44.9, 31.7, 45.6)                 # west, south, east, north: Snake Island and the waters east of it
ISLAND = (30.2045, 45.2550)
PUBLISHED = dict(lon=30 + 55/60 + 30.54/3600, lat=45 + 10/60 + 43.39/3600, source="H I Sutton, Naval News, April 15, 2022")
SEA_LEVEL_M = 28.9                             # Black Sea surface above the WGS84 ellipsoid (EGM96)
DAYS = sys.argv[1:] or ["2022-04-12", "2022-04-13", "2022-04-24"]
km = lambda a, b, c, d: np.hypot((np.asarray(a) - c) * 111.32 * np.cos(np.radians(45.2)), (np.asarray(b) - d) * 111.2)

def scenes(day):
    r = requests.post(f"{API}/stac/v1/search", timeout=60, json={"collections": ["sentinel-1-grd"], "bbox": BOX, "datetime": f"{day}T00:00:00Z/{day}T23:59:59Z", "limit": 20}); r.raise_for_status()
    return sorted(r.json()["features"], key=lambda f: f["properties"]["start_datetime"])

def run(f, tok):
    href = f["assets"]["vh"]["href"]; url = f"{href}?{tok}"; x = OUT / f"{f['id']}.xml"
    if not x.exists(): x.write_bytes(requests.get(href.split("/measurement/")[0] + "/annotation/iw-vh.xml?" + tok, timeout=60).content)
    g = read_grid(x); geo = SceneGeo(g, level_m=SEA_LEVEL_M, origin=(g[:, 2].mean(), g[:, 3].mean()))
    with rasterio.open(url) as s: H, W = s.shape
    lo, la = np.meshgrid(np.linspace(BOX[0], BOX[2], 20), np.linspace(BOX[1], BOX[3], 20)); r, c = geo.to_pixel(lo, la)
    R0, R1, C0, C1 = max(0, int(r.min())), min(H, int(r.max())), max(0, int(c.min())), min(W, int(c.max()))
    if R1 - R0 < 200 or C1 - C0 < 200: return None
    def strip(r):
        with rasterio.open(url) as s: return s.read(1, window=Window(C0, r, C1-C0, min(1024, R1-r)))
    npy = OUT / f"{f['id']}.npy"
    if npy.exists(): a = np.load(npy)
    else:
        with ThreadPoolExecutor(8) as ex: a = np.concatenate(list(ex.map(strip, range(R0, R1, 1024))))
        np.save(npy, a)
    def tile(rc):
        r, c = rc; p = 80; a0, b0 = max(0, r-p), max(0, c-p); v = a[a0:r+2048+p, b0:c+2048+p]
        if not v.any(): return []
        hit, snr, mean = bright_mask(v, v > 0, P["k"], P["inner"], P["outer"], P["k_mask"]); o = []
        for x in measure(v, v, hit, snr, mean, P["grow"], P["min_px"]):
            i, j = round(x["row"]), round(x["col"]); x["row"] += a0; x["col"] += b0
            if r <= x["row"] < r+2048 and c <= x["col"] < c+2048: x["chip"] = chip(v, i, j); o.append(x)
        return o
    with ThreadPoolExecutor(6) as ex: O = [x for q in ex.map(tile, [(r, c) for r in range(0, a.shape[0], 2048) for c in range(0, a.shape[1], 2048)]) for x in q]
    if not O: return None
    chips = [x.pop("chip") for x in O]; o = pd.DataFrame(O); o["row"] += R0; o["col"] += C0; o["lon"], o["lat"] = geo.to_lonlat(o.row, o.col); o["incidence"], _ = geo.incidence_and_range(o.row, o.col)
    o["length_m"] = np.exp(joblib.load(length.FILE).predict(length.features(o))); p = f["properties"]; start, end = pd.Timestamp(p["start_datetime"]), pd.Timestamp(p["end_datetime"])
    o["t"] = (start + (end - start) * (o.row / H)).map(lambda v: v.timestamp()); o["scene"] = f["id"]; o["descending"] = p["sat:orbit_state"] == "descending"; o["k"] = range(len(o))
    keep = o.lon.between(BOX[0], BOX[2]) & o.lat.between(BOX[1], BOX[3]) & (km(o.lon, o.lat, *ISLAND) > 1.5); np.savez_compressed(OUT/f"{f['id']}_chips.npz", chips=np.stack(chips))
    cover = geo.to_lonlat(np.array([0, 0, H, H]), np.array([0, W, W, 0])); return o[keep], np.c_[cover].round(4).tolist()

# ---------- files for the replay page
WEB = ROOT / "baltic/web/moskva"; VIEW = (30.10, 45.00, 31.60, 45.55); MAIN = {"2022-04-12": (30.8430, 45.1939), "2022-04-13": (30.9251, 45.1787)}   # April 12 was chosen knowing where the ship was a day later
PHOTO = dict(day="2022-04-12", time="08:55", lon=30.8302, lat=45.2358, length=170, item="S2B_MSIL2A_20220412T085549_R007_T36TUR_20220413T071904")

def raster(ids, width=2600):
    """Radar picture on a web-map grid, keeping the brightest pixel in each cell so ships survive the shrinking."""
    w, s, e, n = VIEW; my = lambda la: np.log(np.tan(np.pi/4 + np.radians(la)/2)); h = round(width * (my(n) - my(s)) / np.radians(e - w)); up = 2
    lon = w + (np.arange(width*up) + .5) * (e - w) / (width*up); y = my(n) - (np.arange(h*up) + .5) * (my(n) - my(s)) / (h*up); lat = np.degrees(2*np.arctan(np.exp(y)) - np.pi/2); out = np.zeros((h, width))
    for i in ids:
        g = read_grid(OUT/f"{i}.xml"); geo = SceneGeo(g, level_m=SEA_LEVEL_M, origin=(g[:, 2].mean(), g[:, 3].mean())); a = np.load(OUT/f"{i}.npy", mmap_mode="r"); lo, la = np.meshgrid(np.linspace(BOX[0], BOX[2], 20), np.linspace(BOX[1], BOX[3], 20)); r, c = geo.to_pixel(lo, la)
        R0, C0 = max(0, int(r.min())), max(0, int(c.min()))
        for k in range(0, h*up, 400):
            LO, LA = np.meshgrid(lon, lat[k:k+400]); r, c = geo.to_pixel(LO, LA); r, c = np.round(r).astype(int) - R0, np.round(c).astype(int) - C0; ok = (r >= 0) & (c >= 0) & (r < a.shape[0]) & (c < a.shape[1]); v = np.zeros(LO.shape); v[ok] = a[r[ok], c[ok]]
            v = v.reshape(v.shape[0]//up, up, width, up).max((1, 3)); out[k//up:k//up+v.shape[0]] = np.maximum(out[k//up:k//up+v.shape[0]], v)
    m = np.median(out[out > 0]); return Image.fromarray((np.clip((out - .55*m) / (6*m), 0, 1) ** .75 * 255).astype("uint8")), float((out > 0).mean())

def export():
    from .assess import size_text
    WEB.mkdir(parents=True, exist_ok=True); o = pd.read_parquet(OUT/"objects.parquet"); w, s, e, n = VIEW; frames = []
    for day, g in o.groupby("day"):
        ids = sorted(p.stem for p in OUT.glob(f"S1A_IW_GRDH_1SDV_{day.replace('-', '')}T*.npy") if "chips" not in p.stem); img, cover = raster(ids); img.save(WEB/f"radar-{day}.webp", quality=70); cs = []
        for x in g[g.lon.between(w, e) & g.lat.between(s, n) & (g.peak_snr > 30)].sort_values("peak_snr", ascending=False).itertuples():
            name = f"chip-{day}-{x.k}.png"; draw_chip(np.load(OUT/f"{x.scene}_chips.npz")["chips"][x.k], x.descending).save(WEB/name); main = day in MAIN and abs(x.lon - MAIN[day][0]) < 2e-3 and abs(x.lat - MAIN[day][1]) < 2e-3
            cs.append(dict(lon=round(x.lon, 5), lat=round(x.lat, 5), size=size_text(dict(extent_m=x.extent_m, length_m=x.length_m))[1], brightness=round(x.peak_snr), chip=name, main=main, fixed=bool(x.dates_here >= 3), m_published=round(1000 * x.km_published)))
        frames.append(dict(day=day, time=pd.Timestamp(g.t.iloc[0], unit="s").strftime("%H:%M"), image=f"radar-{day}.webp", cover=round(cover, 2), contacts=cs))
    Image.open(OUT/"photo_apr12.png").save(WEB/"photo.png"); json.dump(dict(view=VIEW, published=PUBLISHED, island=ISLAND, photo=PHOTO, frames=frames), open(WEB/"replay.json", "w"), indent=1)
    for f in frames: print(f["day"], f["time"], "cover", f["cover"], [(c["size"], c["main"], c["fixed"], c["m_published"]) for c in f["contacts"]])

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True); tok = requests.get(f"{API}/sas/v1/token/sentinel-1-grd", timeout=60).json()["token"]; parts, covers = [], {}
    for day in DAYS:
        for f in scenes(day):
            r = run(f, tok)
            if r is not None: parts.append(r[0].assign(day=day)); covers[f["id"]] = r[1]
    o = pd.concat(parts, ignore_index=True); o["dates_here"] = [o.day[km(o.lon, o.lat, x.lon, x.lat) < 0.2].nunique() for x in o.itertuples()]; o["km_published"] = km(o.lon, o.lat, PUBLISHED["lon"], PUBLISHED["lat"])
    o.to_parquet(OUT/"objects.parquet"); json.dump(covers, open(OUT/"covers.json", "w"))
    for d, g in o.groupby("day"): print(d, g.scene.str[17:32].unique()); print(g.sort_values("km_published")[["lon", "lat", "km_published", "length_m", "extent_m", "width_m", "peak_snr", "dates_here"]].round(4).to_string())
    export()

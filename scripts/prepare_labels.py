"""Gather everything the labelling page shows for each unexplained object. Safe to rerun: downloads are cached."""
import json, sys, warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd, rasterio, requests
from PIL import Image
from rasterio.warp import transform
from rasterio.windows import Window
from scipy import ndimage as ndi
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lakeships.dataset import build, ROOT
from lakeships.split import TUNE, EXTRA
from lakeships.ais import load_ais
warnings.filterwarnings("ignore")
OUT = ROOT/"data/labeller"; IMG = OUT/"img"; IMG.mkdir(parents=True, exist_ok=True)
KX, KY = 80.5, 111.2   # km per degree
key = lambda q: f"{q.day}_{q.lon:.5f}_{q.lat:.5f}"
def km(lon, lat, q): return np.hypot((np.asarray(lon, float) - q.lon) * KX, (np.asarray(lat, float) - q.lat) * KY)

def cached(name, f):
    p = OUT/name
    if p.exists(): return json.load(open(p))
    v = f(); json.dump(v, open(p, "w")); return v

# ---- radar pictures
def radar(q):
    d = ROOT/"data/radar"/q.day; m = json.load(open(d/"meta.json"))
    for band, half, tag in (("vh", 40, "vh"), ("vh", 20, "shape"), ("vh", 150, "wide")):
        with rasterio.open(d/f"{band}.tif") as s:
            v = s.read(1, window=Window(round(q.col) - m["col0"] - half, round(q.row) - m["row0"] - half, 2*half, 2*half), boundless=True, fill_value=0).astype(float)
        w = v[v > 0]; lo, hi = np.percentile(w, 2), np.median(w) + 9 * (np.percentile(w, 84) - np.median(w))
        if tag == "shape":  # contrast set by the object itself, in decibels, so a bright one isn't a white blob
            top = v[half-10:half+10, half-10:half+10].max(); lo, hi = np.log(max(np.median(w), 1)), np.log(max(top, 2)); v = np.log(np.maximum(v, 1))
        a = (np.clip((v - lo) / (hi - lo), 0, 1) ** 0.8 * 255).astype("uint8"); a[v == 0] = 0
        Image.fromarray(a[::-1]).save(IMG/f"{key(q)}_{tag}.png")   # rows run south to north, so flip to put north at the top

# ---- the same spot on every other pass, detected or not
def revisit(q, metas, geos, half=70, faint=8.0):
    passes, tiles = [], []
    for d, m in sorted(metas.items()):
        if d == q.day: continue
        r, c = geos[d].to_pixel(q.lon, q.lat); r, c = round(float(r)) - m["row0"], round(float(c)) - m["col0"]
        with rasterio.open(ROOT/"data/radar"/d/"vh.tif") as s:
            if not (0 <= r < s.height and 0 <= c < s.width): continue
            v = s.read(1, window=Window(c - half, r - half, 2*half, 2*half), boundless=True, fill_value=0).astype(float)
        ok = v > 0
        if ok[half-10:half+10, half-10:half+10].mean() < 0.9: continue
        x = ndi.uniform_filter(np.where(ok, v**2, 0), 3)
        yy, xx = np.indices(v.shape) - half; ring = ok & (np.maximum(abs(yy), abs(xx)) > 20)
        bg = x[ring]; bg = bg[bg < np.percentile(bg, 99)]           # leave bright neighbours out of the water level
        snr = (x[half-5:half+6, half-5:half+6].max() - bg.mean()) / bg.std()
        w = v[ok]; lo, hi = np.percentile(w, 2), np.median(w) + 7 * (np.percentile(w, 84) - np.median(w))
        t = np.clip((v[half-20:half+20, half-20:half+20] - lo) / (hi - lo), 0, 1) ** 0.8 * 255
        tiles.append(t.astype("uint8")[::-1]); passes.append(dict(day=d, back=bool(snr > faint), snr=round(float(snr), 1)))
    if tiles: Image.fromarray(np.hstack(tiles)).save(IMG/f"{key(q)}_passes.png")
    return passes

# Approximate Canada-US line through the lake: north of it, NOAA's chart has no data
LINE = np.array([(-80.0, 43.0), (-79.071, 43.26), (-79.07, 43.262), (-79.20, 43.45), (-78.69, 43.63), (-76.80, 43.63), (-76.44, 44.10), (-76.0, 44.35)])
def canada(q):
    if q.lat < 43.45 and q.lon < -79.07: return bool(q.lon < -79.07 - 0.13 * max(q.lat - 43.26, 0) / 0.19)
    return bool(q.lat > np.interp(q.lon, LINE[3:, 0], LINE[3:, 1]))

# ---- clear-day satellite photos, two different dates per object
def s2_items():
    out = []
    for lo, hi in ((-80.0, -78.7), (-78.7, -77.3), (-77.3, -76.0)):
        r = requests.post("https://planetarycomputer.microsoft.com/api/stac/v1/search", timeout=60, json={"collections": ["sentinel-2-l2a"],
            "bbox": [lo, 43.15, hi, 44.35], "datetime": "2026-06-01T00:00:00Z/2026-09-30T23:59:59Z", "query": {"eo:cloud_cover": {"lt": 8}}, "limit": 250})
        r.raise_for_status()
        out += [dict(cloud=f["properties"]["eo:cloud_cover"], day=f["properties"]["datetime"][:10], bbox=f["bbox"], href=f["assets"]["visual"]["href"]) for f in r.json()["features"]]
    return sorted({x["href"]: x for x in out}.values(), key=lambda x: x["cloud"])

def photos(q, items, tok):
    got = []
    for x in items:
        if len(got) == 2: break
        if x["day"] in [g["day"] for g in got] or not (x["bbox"][0] < q.lon < x["bbox"][2] and x["bbox"][1] < q.lat < x["bbox"][3]): continue
        name = f"{key(q)}_s2_{x['day']}.png"
        if not (IMG/name).exists():
            try:
                with rasterio.open(x["href"] + "?" + tok) as s:
                    xs, ys = transform("EPSG:4326", s.crs, [q.lon], [q.lat]); r, c = s.index(xs[0], ys[0])
                    if not (40 <= r < s.height - 40 and 40 <= c < s.width - 40): continue
                    v = s.read([1, 2, 3], window=Window(c - 40, r - 40, 80, 80)).astype(float)
            except rasterio.errors.RasterioError: continue
            if (v.max(0) == 0).mean() > 0.02: continue          # edge of the photo
            if np.median(v.min(0)) > 110: continue               # cloud over this spot
            lo = np.percentile(v, 1, axis=(1, 2), keepdims=True); a = np.clip((v - lo) / max(np.percentile(v - lo, 99.8), 40), 0, 1)
            Image.fromarray((a * 255).astype("uint8").transpose(1, 2, 0)).save(IMG/name)
        got.append(dict(day=x["day"], file=name))
    return got

# ---- charted objects
def enc_points():
    base = "https://encdirect.noaa.gov/arcgis/rest/services/encdirect/enc_{}/MapServer"
    want = ("Beacon", "Buoy", "Light_", "Landmark_point", "Obstruction_point", "Rock_point", "Wreck_point", "Platform_point", "Mooring_Warping_Facility_point", "Pile_point")
    jobs = []
    for k in ("harbour", "approach", "coastal"):
        L = requests.get(base.format(k) + "?f=json", timeout=60).json()["layers"]
        jobs += [(k, l["id"], l["name"]) for l in L if l["name"].endswith("_point") and any(w in l["name"] for w in want)]
    def one(j):
        r = requests.get(base.format(j[0]) + f"/{j[1]}/query", timeout=60, params=dict(where="1=1", geometry="-80,43.1,-76,44.4", geometryType="esriGeometryEnvelope",
            inSR=4326, outSR=4326, outFields="*", returnGeometry="true", f="json")).json()
        if "features" not in r: raise RuntimeError(f"{j}: {str(r)[:200]}")
        kind = j[2].split(".")[-1].replace("_point", "").replace("_", " ").lower()
        return [dict(kind=kind, name=str(f["attributes"].get("OBJNAM") or ""), lon=f["geometry"]["x"], lat=f["geometry"]["y"], src="NOAA chart") for f in r["features"] if f.get("geometry")]
    with ThreadPoolExecutor(6) as ex: return [p for ps in ex.map(one, jobs) for p in ps]

def osm_points():
    skip = {"harbour", "gate", "small_craft_facility", "lock_basin", "fairway", "coastguard_station", "water"}
    out = []
    for e in json.load(open(OUT/"osm.json"))["elements"]:
        t, c = e.get("tags", {}), e.get("center", e)
        kind = t.get("seamark:type") or t.get("place") or t.get("natural") or t.get("man_made") or t.get("historic")
        if kind not in skip and "lon" in c: out.append(dict(kind=kind.replace("_", " "), name=t.get("name", ""), lon=c["lon"], lat=c["lat"], src="OpenStreetMap"))
    return out

# ---- wind at the time of the pass (weather model, not a measurement)
def wind(day, qs):
    r = requests.get("https://archive-api.open-meteo.com/v1/archive", timeout=60, params=dict(latitude=",".join(f"{q.lat:.2f}" for q in qs),
        longitude=",".join(f"{q.lon:.2f}" for q in qs), start_date=day, end_date=day, hourly="wind_speed_10m", wind_speed_unit="kn"))
    r.raise_for_status(); r = r.json(); r = r if isinstance(r, list) else [r]
    return {key(q): x["hourly"]["wind_speed_10m"][23] for q, x in zip(qs, r)}

def gather(allo, o, wind_cache=True):
    """Pictures and context for each row of o."""
    qs = list(o.itertuples())
    covered = {d: json.load(open(ROOT/"data/radar"/d/"meta.json")) for d in TUNE + EXTRA}
    from lakeships.geo import SceneGeo
    geos = {d: SceneGeo.from_file(ROOT/"data/radar"/d/"iw-vh.xml") for d in covered}
    with ThreadPoolExecutor(6) as ex: list(ex.map(radar, qs))
    with ThreadPoolExecutor(6) as ex: rev = list(ex.map(lambda q: revisit(q, covered, geos), qs))
    taken = set(zip(allo.day, allo.mmsi))
    tok = requests.get("https://planetarycomputer.microsoft.com/api/sas/v1/token/sentinel-2-l2a", timeout=60).json()["token"]
    items = cached("s2_items.json", s2_items)
    with ThreadPoolExecutor(10) as ex: ph = list(ex.map(lambda q: photos(q, items, tok), qs))
    chart = cached("enc.json", enc_points) + osm_points()
    clon, clat = np.array([c["lon"] for c in chart]), np.array([c["lat"] for c in chart])
    get = lambda: {k: v for d in sorted(set(o.day)) for k, v in wind(d, [q for q in qs if q.day == d]).items()}
    winds = cached("wind.json", get) if wind_cache else get()
    ais = {d: load_ais(d) for d in set(o.day)}
    out = []
    for q, p, pv in zip(qs, ph, rev):
        a = ais[q.day]; a = a[(a.t - q.time).abs() <= pd.Timedelta(minutes=5)].copy()
        a["gap"] = (a.t - q.time).abs(); a = a.sort_values("gap").drop_duplicates("mmsi"); a["km"] = km(a.longitude, a.latitude, q)
        near = a[a.km < 5].sort_values("km").head(4)
        cd = km(clon, clat, q); ci = [i for i in np.argsort(cd)[:6] if cd[i] < 0.6]
        out.append(dict(key=key(q), day=q.day, lon=round(q.lon, 5), lat=round(q.lat, 5), time=q.time.strftime("%H:%M UTC"), length=round(max(q.extent_m - 20, 10)), width=round(max(q.width_m - 20, 10)),
            brightness=round(q.peak_snr), shore=round(float(q.shore_km), 1), echo=bool(q.side_echo), wind=winds.get(key(q)),
            ships=[dict(name=str(s.vessel_name) if pd.notna(s.vessel_name) else "Unnamed ship", length=None if pd.isna(s.length) else round(s.length), km=round(s.km, 1), taken=(q.day, float(s.mmsi)) in taken, knots=None if pd.isna(s.sog) else round(s.sog, 1)) for s in near.itertuples()],
            chart=[dict(kind=chart[i]["kind"], name=chart[i]["name"], m=int(round(cd[i] * 1000, -1)), src=chart[i]["src"]) for i in ci],
            passes=pv, canada=canada(q), photos=p))
    return out, chart

def main():
    allo = build(use_hand_labels=False)
    out, chart = gather(allo, allo[allo.label == "unknown"].sort_values("peak_snr", ascending=False))
    json.dump(out, open(OUT/"objects.json", "w"), indent=1)
    print(len(out), "objects;", sum(len(x["photos"]) == 2 for x in out), "with two photos;", sum(bool(x["chart"]) for x in out), "near a charted object;",
          sum(bool(x["ships"]) for x in out), "with a ship within 5 km;", len(chart), "chart points;", sum(x["wind"] is not None for x in out), "with wind;", sum(sum(p["back"] for p in x["passes"]) >= 2 for x in out), "return on 2+ other passes;", sum(sum(p["back"] for p in x["passes"]) >= 3 for x in out), "on 3+;", sum(x["canada"] for x in out), "in Canadian water")
if __name__ == "__main__": main()

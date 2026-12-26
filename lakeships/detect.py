"""Step 2: find bright objects on the water.

For every pixel, compare its brightness with the water in a ring around it. A pixel counts as bright
when it exceeds ring mean + K x ring standard deviation (a CFAR detector). Touching bright pixels
become one object.
"""
import json, warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd, rasterio
from rasterio.windows import Window
from scipy import ndimage as ndi
from .geo import SceneGeo, LakeMask

warnings.filterwarnings('ignore', category=rasterio.errors.NotGeoreferencedWarning)
ROOT = Path(__file__).resolve().parents[1]
P = dict(k=12.0, k_mask=6.0,       # how many standard deviations above the water
         inner=61,      # px: hole in the ring, wider than any ship so it doesn't hide itself (610 m)
         outer=121,     # px: outer edge of the ring (1210 m)
         grow=2,        # px: join fragments of one ship
         min_px=4,      # smallest object, counted after 3x3 averaging (one bright raw pixel becomes 9)
         shore_km=1.0)
TILE, PAD = 2048, 80

def bright_mask(vh, valid, k, inner, outer, k_mask=6.0):
    """Three passes. The first two use a lower threshold only to leave bright objects out of the ring,
    so neighbours don't hide each other. The last pass applies k."""
    x = np.where(valid, vh.astype(np.float32) ** 2, 0).astype(np.float64)
    x = ndi.uniform_filter(x, 3) / np.maximum(ndi.uniform_filter(valid.astype(np.float64), 3), 1e-6) * valid
    use = valid.copy()
    for kk in (k_mask, k_mask, k):
        u = use.astype(np.float64)
        def ring(a): return ndi.uniform_filter(a, outer, mode="constant") * outer**2 - ndi.uniform_filter(a, inner, mode="constant") * inner**2
        n = np.maximum(ring(u), 1)
        mean = ring(x * u) / n
        std = np.sqrt(np.maximum(ring(x * x * u) / n - mean**2, 1e-9))
        snr = (x - mean) / std
        hit = valid & (snr > kk) & (n > 0.2 * (outer**2 - inner**2))
        use = valid & ~ndi.binary_dilation(hit, iterations=3)
    return hit, snr, mean

def measure(vh, vv, hit, snr, mean, grow, min_px):
    """One row of measurements per object; row and col are within the array passed in.
    extent_m and width_m include about 20 m added by the 3x3 averaging."""
    lab, n = ndi.label(ndi.binary_dilation(hit, iterations=grow), structure=np.ones((3, 3)))
    out = []
    for i, sl in enumerate(ndi.find_objects(lab), 1):
        m = (lab[sl] == i) & hit[sl]
        if m.sum() < min_px: continue
        r, c = np.nonzero(m)
        r, c = r + sl[0].start, c + sl[1].start
        w = vh[r, c].astype(float) ** 2
        r0, c0 = np.average(r, weights=w), np.average(c, weights=w)
        q = np.c_[r - r.mean(), c - c.mean()]
        _, vec = np.linalg.eigh(np.cov(q.T) + 1e-6 * np.eye(2))
        ext = [np.ptp(q @ vec[:, j]) + 1 for j in (1, 0)]
        bg = mean[r, c].mean()
        out.append(dict(row=r0, col=c0, px=len(r), extent_m=ext[0] * 10, width_m=ext[1] * 10,
                        angle=np.degrees(np.arctan2(vec[1, 1], vec[0, 1])) % 180, peak_snr=float(snr[r, c].max()),
                        contrast_db=10 * np.log10(w.max() / max(bg, 1)), sum_vh=w.sum() / max(bg, 1),
                        vv_vh_db=10 * np.log10(max((vv[r, c].astype(float) ** 2).mean(), 1) / w.mean())))
    return out

def detect_scene(day, threads=4, **over):
    p = {**P, **over}
    d = ROOT / "data/radar" / day
    m = json.load(open(d / "meta.json"))
    geo, lake = SceneGeo.from_file(d / "iw-vh.xml"), LakeMask(ROOT / "data/lake_mask.npz")
    with rasterio.open(d / "vh.tif") as s: H, W = s.shape

    def tile(rc):
        r, c = rc
        r0, c0, r1, c1 = max(0, r - PAD), max(0, c - PAD), min(H, r + TILE + PAD), min(W, c + TILE + PAD)
        win = Window(c0, r0, c1 - c0, r1 - r0)
        with rasterio.open(d / "vh.tif") as s: vh = s.read(1, window=win)
        if not vh.any(): return [], 0
        with rasterio.open(d / "vv.tif") as s: vv = s.read(1, window=win)
        gr, gc = np.meshgrid(np.arange(r0, r1 + 8, 8), np.arange(c0, c1 + 8, 8), indexing="ij")
        far = lake.shore_km(*geo.to_lonlat(gr + m["row0"], gc + m["col0"])) > p["shore_km"]
        far = np.repeat(np.repeat(far, 8, 0), 8, 1)[:r1 - r0, :c1 - c0]
        valid = far & (vh > 0)
        if not valid.any(): return [], 0
        hit, snr, mean = bright_mask(vh, valid, p["k"], p["inner"], p["outer"], p["k_mask"])
        objs = []
        for o in measure(vh, vv, hit, snr, mean, p["grow"], p["min_px"]):
            o["row"] += r0; o["col"] += c0
            if r <= o["row"] < r + TILE and c <= o["col"] < c + TILE: objs.append(o)  # each object belongs to one tile
        core = valid[r - r0:r - r0 + TILE, c - c0:c - c0 + TILE]
        return objs, int(core.sum())

    with ThreadPoolExecutor(threads) as ex:
        res = list(ex.map(tile, [(r, c) for r in range(0, H, TILE) for c in range(0, W, TILE)]))
    o = pd.DataFrame([x for objs, _ in res for x in objs])
    area = sum(a for _, a in res) * 1e-4  # km2 at 10 m pixels
    if len(o):
        o["row"] += m["row0"]; o["col"] += m["col0"]
        o["lon"], o["lat"] = geo.to_lonlat(o.row, o.col)
        o["incidence"], o["slant_range_m"] = geo.incidence_and_range(o.row, o.col)
        o["shore_km"] = lake.shore_km(o.lon, o.lat)
        t0, t1 = pd.Timestamp(m["start"]), pd.Timestamp(m["end"])
        o["time"] = t0 + (t1 - t0) * (o.row / m["height"])
        # Very bright ships throw side echoes. Flag weak objects close to a 10x brighter one.
        xy = o[["row", "col"]].to_numpy() * 10
        dist = np.hypot(*(xy[:, None] - xy[None]).transpose(2, 0, 1))
        s = o.peak_snr.to_numpy()
        brighter = (dist < 700) & (s[None] > 10 * s[:, None])
        o["side_echo"] = brighter.any(1)   # possible echo, not proven: a real small ship can pass a bright one
        o.insert(0, "day", day); o.insert(1, "id", [f"{day}-{i:03d}" for i in range(len(o))])
    return o, area

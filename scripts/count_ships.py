"""Go/no-go test: how many broadcasting ships of 50 m or longer were in each radar scene?"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd, rasterio
from rasterio.windows import Window
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lakeships.ais import load_ais, ROOT
from lakeships.geo import SceneGeo, LakeMask
from lakeships.split import EXTRA
unk = []
mask, rows, ships = LakeMask(ROOT/"data/lake_mask.npz"), [], []
for mp in sorted((ROOT/"data/radar").glob("*/meta.json")):
    if mp.parent.name in EXTRA: continue
    day, m = mp.parent.name, json.load(open(mp))
    t0, t1 = pd.Timestamp(m["start"]), pd.Timestamp(m["end"]); t = t0 + (t1 - t0) / 2
    geo = SceneGeo.from_file(mp.parent/"iw-vh.xml")
    a = load_ais(day); a["dt"] = (a.t - t).dt.total_seconds()
    a["len"] = a.groupby("mmsi").length.transform("max")
    near = a[a.dt.abs() <= 1800]
    near = near.loc[near.groupby("mmsi").dt.apply(lambda s: s.abs().idxmin())].copy()
    g = a.groupby("mmsi").dt
    near["before"] = near.mmsi.map(g.apply(lambda s: -s[s <= 0].max() if (s <= 0).any() else np.inf))
    near["after"] = near.mmsi.map(g.apply(lambda s: s[s >= 0].min() if (s >= 0).any() else np.inf))
    r, c = geo.to_pixel(near.longitude, near.latitude)
    near["shore"] = mask.shore_km(near.longitude, near.latitude)
    s = near[(near.shore > 1) & (r > 0) & (r < m["height"]) & (c > 0) & (c < m["width"])].assign(day=day)
    s["r"], s["c"] = geo.to_pixel(s.longitude, s.latitude)
    if len(s) and (mp.parent/"vh.tif").exists():   # drop ships on the image's empty border
        with rasterio.open(mp.parent/"vh.tif") as src:
            def imaged(q):
                x, z = int(q.c) - m["col0"] - 20, int(q.r) - m["row0"] - 20
                if x < 0 or z < 0 or x + 40 > src.width or z + 40 > src.height: return False
                return (src.read(1, window=Window(x, z, 40, 40)) > 0).mean() > 0.5
            s = s[[imaged(q) for q in s.itertuples()]].copy()
    s["gap"] = (s.before > 300) | (s.after > 300)
    big, ok = s[s.len >= 50], s[~s.gap]
    rows.append(dict(day=day, orbit=m["orbit"], all_ais=len(s), gap=int(s.gap.sum()), ge50=len(big), ge50_ok=int((~big.gap).sum()),
                     ge50_moving=int((big[~big.gap].sog > 1).sum()), m25_50=int(ok.len.between(25, 49.9).sum()),
                     lt25=int((ok.len < 25).sum()), no_len=int(ok.len.isna().sum())))
    ships.append(big)
    u = s[s.len.isna() & s.vessel_type.between(70, 89)]; unk += list(zip(u.day, u.vessel_name))
r = pd.DataFrame(rows); print(r.to_string(index=False)); print(r.drop(columns=["day","orbit"]).sum().to_string())
b = pd.concat(ships); print("commercial ships with no length", unk); print("distinct large ships", b.mmsi.nunique())
b[["day","mmsi","vessel_name","len","sog","cog","latitude","longitude","shore","gap"]].to_csv(ROOT/"outputs/large_ships.csv", index=False)
r.to_csv(ROOT/"outputs/ship_count.csv", index=False)

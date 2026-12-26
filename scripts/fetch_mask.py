"""Build a Lake Ontario water mask from ESA WorldCover (10 m land cover, class 80 = water)."""
from pathlib import Path
import numpy as np, requests, rasterio
from rasterio.enums import Resampling
from rasterio.windows import from_bounds
from scipy import ndimage as ndi

ROOT = Path(__file__).resolve().parents[1]
W, S, E, N, STEP = -80.0, 43.1, -76.0, 44.4, 0.0005
SHORE_KM = 1.0

def main():
    api = "https://planetarycomputer.microsoft.com/api"
    items = requests.post(f"{api}/stac/v1/search", json={"collections": ["esa-worldcover"],
        "bbox": [W, S, E, N], "limit": 50}, timeout=60).json()["features"]
    items = [i for i in items if "2021" in i["id"]]
    tok = requests.get(f"{api}/sas/v1/token/esa-worldcover", timeout=60).json()["token"]
    h, w = round((N - S) / STEP), round((E - W) / STEP)
    water = np.zeros((h, w), bool)
    for it in items:
        with rasterio.open(it["assets"]["map"]["href"] + "?" + tok) as s:
            l, b, r, t = max(W, s.bounds.left), max(S, s.bounds.bottom), min(E, s.bounds.right), min(N, s.bounds.top)
            r0, r1, c0, c1 = round((N-t)/STEP), round((N-b)/STEP), round((l-W)/STEP), round((r-W)/STEP)
            a = s.read(1, window=from_bounds(l, b, r, t, s.transform), out_shape=(r1-r0, c1-c0), resampling=Resampling.nearest)
            water[r0:r1, c0:c1] = a == 80
    lab, _ = ndi.label(water)
    lake = lab == lab[round((N-43.6)/STEP), round((-78.0-W)/STEP)]
    ky, kx = STEP * 111.2, STEP * 111.2 * np.cos(np.radians(43.65))
    dist = ndi.distance_transform_edt(lake, sampling=(ky, kx)).astype("float32")
    np.savez_compressed(ROOT / "data/lake_mask.npz", lake=lake, shore_km=dist, west=W, north=N, step=STEP)
    print(len(items), "tiles; lake km2", round(lake.sum()*ky*kx), "searchable km2", round((dist > SHORE_KM).sum()*ky*kx))
main()

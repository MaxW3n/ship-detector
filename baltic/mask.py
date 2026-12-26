"""Distance to land for the watch area, from ESA WorldCover (10 m land cover, read at 20 m so small islands survive)."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, requests, rasterio
from rasterio.windows import from_bounds
from scipy import ndimage as ndi
ROOT = Path(__file__).resolve().parents[1]
W, S, E, N = 18.8, 58.8, 29.2, 60.75      # watch area: northern Baltic and Gulf of Finland
DX, DY = 0.001, 0.0005                    # about 55 m each way
FILE = ROOT / "data/baltic/mask.npz"

def build():
    api = "https://planetarycomputer.microsoft.com/api"
    items = [i for i in requests.post(f"{api}/stac/v1/search", json={"collections": ["esa-worldcover"], "bbox": [W, S, E, N], "limit": 100}, timeout=60).json()["features"] if "2021" in i["id"]]
    tok = requests.get(f"{api}/sas/v1/token/esa-worldcover", timeout=60).json()["token"]
    h, w = round((N - S) / DY), round((E - W) / DX); land = np.zeros((h, w), bool)
    def one(it):
        with rasterio.open(it["assets"]["map"]["href"] + "?" + tok) as s:
            l, b, r, t = max(W, s.bounds.left), max(S, s.bounds.bottom), min(E, s.bounds.right), min(N, s.bounds.top)
            if l >= r or b >= t: return
            r0, r1, c0, c1 = round((N-t)/DY), round((N-b)/DY), round((l-W)/DX), round((r-W)/DX)
            a = s.read(1, window=from_bounds(l, b, r, t, s.transform), out_shape=((r1-r0)*3, (c1-c0)*5))
            a = (a != 80) & (a != 0)
            land[r0:r1, c0:c1] |= a.reshape(r1-r0, 3, c1-c0, 5).any((1, 3))
    with ThreadPoolExecutor(6) as ex: list(ex.map(one, items))
    km = ndi.distance_transform_edt(~land, sampling=(DY*111.2, DX*111.2*np.cos(np.radians(59.8))))
    np.savez_compressed(FILE, km=np.minimum(km*20, 255).astype("uint8"))   # units of 50 m, capped at 12.75 km
    print(len(items), "tiles, land share", round(land.mean(), 3))

class Mask:
    def __init__(self): self.km = np.load(FILE)["km"]
    def shore_km(self, lon, lat):
        r = np.floor((N - np.asarray(lat)) / DY).astype(int); c = np.floor((np.asarray(lon) - W) / DX).astype(int)
        ok = (r >= 0) & (c >= 0) & (r < self.km.shape[0]) & (c < self.km.shape[1])
        return np.where(ok, self.km[np.clip(r, 0, self.km.shape[0]-1), np.clip(c, 0, self.km.shape[1]-1)] / 20, 0.0)
if __name__ == "__main__": build()

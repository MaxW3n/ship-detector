"""Stream NOAA's national AIS file for each scene date and keep only Lake Ontario.

The raw file (about 300 MB) is never saved: it is decompressed in memory and filtered.
"""
import io, json, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import pandas as pd, requests, zstandard

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/ais"; OUT.mkdir(parents=True, exist_ok=True)
URL = "https://noaaocm.blob.core.windows.net/ais/csv2/csv2026/ais-{}.csv.zst"
BOX = dict(south=43.1, north=44.4, west=-80.0, east=-76.0)

def fetch(day):
    dest = OUT / f"{day}.parquet"
    if dest.exists(): return f"{day} cached"
    for attempt in range(3):
        try:
            t, keep, total = time.time(), [], 0
            with requests.get(URL.format(day), stream=True, timeout=120) as r:
                r.raise_for_status()
                raw = zstandard.ZstdDecompressor().stream_reader(r.raw, read_across_frames=True)
                for c in pd.read_csv(io.TextIOWrapper(raw, "utf-8"), chunksize=1_000_000, low_memory=False):
                    c.columns = [x.lower() for x in c.columns]
                    lat = "latitude" if "latitude" in c else "lat"
                    lon = "longitude" if "longitude" in c else "lon"
                    total += len(c)
                    keep.append(c[c[lat].between(BOX["south"], BOX["north"]) & c[lon].between(BOX["west"], BOX["east"])])
            d = pd.concat(keep, ignore_index=True)
            for col in d.select_dtypes("object"): d[col] = d[col].astype("string")
            d.to_parquet(dest)
            return f"{day} rows {total} -> {len(d)} in {time.time()-t:.0f}s"
        except Exception as e:
            err = repr(e)
    return f"{day} FAILED {err}"

if __name__ == "__main__":
    days = sorted({f["properties"]["datetime"][:10] for f in json.load(open(ROOT / "data/scenes.json"))["features"]})
    with ThreadPoolExecutor(3) as ex:
        for m in ex.map(fetch, sys.argv[1:] or days): print(m, flush=True)

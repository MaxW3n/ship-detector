"""Tuning scenes only: large ships found, and pictures of ships and the brightest unexplained objects."""
import json, sys, warnings
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd, rasterio
from rasterio.windows import Window
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lakeships.dataset import build, ROOT
from lakeships.split import TUNE
warnings.filterwarnings("ignore")
o = build(TUNE); b = pd.read_csv(ROOT/"outputs/large_ships.csv"); b = b[b.day.isin(TUNE)]
hit = set(zip(o.day, o.mmsi)); found = [(d, float(m)) in hit for d, m in zip(b.day, b.mmsi)]
print(f"ships 50 m or longer found: {sum(found)} of {len(b)}"); print(b[~np.array(found)][["day", "vessel_name", "len", "sog"]].to_string())
print("unknown per scene:", o[o.label == "unknown"].groupby("day").size().to_dict())
def sheet(d, title, name, text):
    n = min(len(d), 24); fig, ax = plt.subplots(-(-n // 6), 6, figsize=(13, 2.5 * -(-n // 6)), squeeze=False)
    for a in ax.flat: a.axis("off")
    for a, q in zip(ax.flat, d.head(n).itertuples()):
        p = ROOT/"data/radar"/q.day; m = json.load(open(p/"meta.json"))
        with rasterio.open(p/"vh.tif") as s:
            v = s.read(1, window=Window(int(q.col) - m["col0"] - 40, int(q.row) - m["row0"] - 40, 80, 80), boundless=True, fill_value=0).astype(float)
        a.imshow(v[::-1], cmap="gray", vmax=np.percentile(v, 99.7), vmin=0); a.set_title(text(q), fontsize=8)
    fig.suptitle(f"{title} (each picture 800 m wide)"); fig.tight_layout(); fig.savefig(ROOT/"outputs"/name, dpi=110); plt.close(fig)
sheet(o[(o.label == "ship")].sort_values("ais_length", ascending=False), "Radar objects paired with broadcasting ships", "ships.png",
      lambda q: f"{q.day[5:]}  AIS {q.ais_length:.0f} m, radar {q.extent_m:.0f} m")
sheet(o[(o.label == "unknown")].sort_values("peak_snr", ascending=False), "Brightest unexplained objects", "unexplained.png",
      lambda q: f"{q.day[5:]}  {q.lat:.3f}, {q.lon:.3f}\nradar {q.extent_m:.0f} m, brightness {q.peak_snr:.0f}")

"""Reference sheet for labelling: real examples of each label, drawn like the page draws them."""
import json, sys
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd
from PIL import Image
import prepare_labels as P
from lakeships.split import TUNE, EXTRA

o = P.build(use_hand_labels=False)
page = {x["key"]: x for x in json.load(open(P.OUT/"objects.json"))}
P.IMG = P.OUT/"examples"; P.IMG.mkdir(exist_ok=True)
s = o[(o.label == "ship") & o.ais_length.notna() & (o.pair_km < 0.6)].copy()
ships = [s.iloc[(s.ais_length - L).abs().argsort()[:4]].sort_values("pair_km").iloc[0] for L in (226, 140, 62, 30, 16, 7)]
f = o[o.label == "not_ship"].copy(); f["spot"] = f.lon.round(2).astype(str) + f.lat.round(2).astype(str)
f["n"] = f.groupby("spot").day.transform("nunique")
fixed = list(f.sort_values("n", ascending=False).drop_duplicates("spot").head(6).itertuples())
raw = pd.concat([pd.read_parquet(P.ROOT/f"outputs/detections/{d}.parquet") for d in TUNE + EXTRA])
kept = set(o.day + o.id); e = raw[raw.side_echo & ~(raw.day + raw.id).isin(kept)].sort_values("peak_snr", ascending=False)
false = list(e.drop_duplicates("day").head(6).itertuples())
dots = [k for k, x in list(page.items())[40:] if not any(p["back"] for p in x["passes"]) and not x["ships"] and x["length"] <= 30 and not x["chart"]][:6]
unsure = [q for q in o.itertuples() if P.key(q) in dots]
rows = [("SHIP: matched to a ship that was broadcasting", ships, lambda q: f"{q.ais_length:.0f} m long\nbrightness {q.peak_snr:.0f}"),
        ("FIXED: probably, because it keeps coming back at one spot", fixed, lambda q: f"on {q.n} dates\nbrightness {q.peak_snr:.0f}"),
        ("FALSE: probably echoes of a much brighter ship close by", false, lambda q: f"{q.day[5:]}\nbrightness {q.peak_snr:.0f}"),
        ("UNSURE: a dot, one date, no ship or chart mark nearby", unsure, lambda q: f"{q.day[5:]}\nbrightness {q.peak_snr:.0f}")]
fig, ax = plt.subplots(4, 6, figsize=(12, 10.6))
for a in ax.flat: a.axis("off")
for r, (title, qs, text) in enumerate(rows):
    ax[r, 0].text(0, 1.26, title, transform=ax[r, 0].transAxes, fontsize=12.5, weight="bold")
    for a, q in zip(ax[r], qs):
        P.radar(q); a.imshow(Image.open(P.IMG/f"{P.key(q)}_vh.png"), cmap="gray", vmin=0, vmax=255); a.set_title(text(q), fontsize=9)
    print(title, "|", [(P.key(q), text(q)) for q in qs])
fig.text(0.01, 0.005, "Each picture is 800 m wide. Contains modified Copernicus Sentinel data 2026.", fontsize=9)
fig.subplots_adjust(left=0.02, right=0.98, top=0.93, bottom=0.03, wspace=0.08, hspace=0.42); fig.savefig(P.OUT/"img/examples.png", dpi=110)

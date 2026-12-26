"""Training table for version 1.5, from the tuning and extra scenes, never the test scenes."""
import numpy as np, pandas as pd
from .detect import ROOT
from .provisional import label
from .split import TUNE, EXTRA
from .handlabels import read_labels, match

def fixed_objects(o, radius_m=200, min_days=3):
    """True where an object recurs at one spot on min_days or more dates and nothing at that spot ever pairs with a ship."""
    xy = np.c_[o.lon * 80.5, o.lat * 111.2] * 1000
    d = np.hypot(*(xy[:, None] - xy[None]).transpose(2, 0, 1)) < radius_m
    days = o.day.to_numpy()
    n = np.array([len(set(days[r])) for r in d])
    paired = o.mmsi.notna().to_numpy()
    return (n >= min_days) & ~(d & paired[None]).any(1)

def build(days=TUNE + EXTRA, use_hand_labels=True):
    parts = []
    for day in days:
        f = ROOT / f"outputs/detections/{day}.parquet"
        if f.exists(): parts.append(label(pd.read_parquet(f), day)[0])
    o = pd.concat(parts, ignore_index=True)
    o["fixed"] = fixed_objects(o)
    # Three-way label. Unmatched objects stay "unknown": they are what we are looking for.
    o["label"] = np.where(o.mmsi.notna(), "ship", np.where(o.fixed, "not_ship", "unknown"))
    hand = ROOT / "data/hand_labels.csv"   # columns: day,lon,lat,label
    return apply_hand_labels(o, read_labels(hand)) if use_hand_labels and hand.exists() else o

HAND = {"ship": "ship", "fixed": "not_ship", "false": "not_ship", "unsure": "unknown"}

def apply_hand_labels(o, rows):
    """rows: list of dicts with day, lon, lat, label."""
    bad = {r["label"] for r in rows} - set(HAND)
    if bad: raise ValueError(f"unknown hand labels {bad}; use {list(HAND)}")
    o = o.copy(); m = match(rows, o[["day", "lon", "lat"]].to_dict("records"))
    for i, r in enumerate(rows):
        if i not in m: print(f"hand label found no object: {r['day']} {r['lon']} {r['lat']}"); continue
        j = o.index[m[i]]; o.loc[j, "label"] = HAND[r["label"]]
        if r["label"] != "ship": o.loc[j, ["mmsi", "ais_length", "ais_sog", "ais_type", "pair_km"]] = np.nan
    return o

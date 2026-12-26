"""Stand-in labels for training only. NOT the matcher.

Pairs an object with a broadcasting ship when each is the other's nearest neighbour a limit
that grows with ship speed, with no radar-shift correction. Possible side echoes only get ships that
no clean object explains; echoes left without a ship are dropped. Replace with matcher.py's output once Max has written it.
"""
import numpy as np, pandas as pd
from scipy.spatial import cKDTree
from .ais import load_ais

KM_LAT, KM_LON = 111.2, 80.5   # km per degree near 43.6 N

def ships_near_pass(day, t, max_gap_s=300):
    """Last report within max_gap_s of the image, one row per ship. Deliberately no interpolation."""
    a = load_ais(day)
    a["length"] = a.groupby("mmsi").length.transform("max")
    a["vessel_type"] = a.groupby("mmsi").vessel_type.transform("max")
    a["dt"] = (a.t - t).dt.total_seconds()
    a = a[a.dt.abs() <= max_gap_s]
    return a.loc[a.groupby("mmsi").dt.apply(lambda s: s.abs().idxmin())].reset_index(drop=True)

def label(objs, day):
    o = objs.reset_index(drop=True)
    for c in ("mmsi", "ais_length", "ais_sog", "ais_type", "pair_km"): o[c] = np.nan
    if not len(o): return o, None
    s = ships_near_pass(day, o.time.iloc[0])
    if not len(s): return o, s
    a, b = np.c_[o.lon * KM_LON, o.lat * KM_LAT], np.c_[s.longitude * KM_LON, s.latitude * KM_LAT]
    limit = 0.2 + 0.06 * s.sog.fillna(0).to_numpy()
    left = np.ones(len(s), bool)
    for echo in (False, True):
        oi, si = np.nonzero(o.side_echo.to_numpy() == echo)[0], np.nonzero(left)[0]
        if not len(oi) or not len(si): continue
        d, j = cKDTree(b[si]).query(a[oi]); _, i = cKDTree(a[oi]).query(b[si])
        ok = (d < limit[si[j]]) & (i[j] == np.arange(len(oi)))
        for col, src in (("mmsi", "mmsi"), ("ais_length", "length"), ("ais_sog", "sog"), ("ais_type", "vessel_type")):
            o.loc[oi[ok], col] = s[src].to_numpy(float)[si[j[ok]]]
        o.loc[oi[ok], "pair_km"] = d[ok]
        left[si[j[ok]]] = False
    return o[~(o.side_echo & o.mmsi.isna())].reset_index(drop=True), s

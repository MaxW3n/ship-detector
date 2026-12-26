"""Match radar objects to ships that were broadcasting when the radar passed, and describe what is left."""
import numpy as np
from scipy.optimize import linear_sum_assignment

SAT_SPEED = 7510.0      # m/s along the orbit
KNOT = 0.514444
MAX_GAP = 600           # s: longest wait between reports that still counts as knowing where a ship was
MAX_REBUILD = 1500      # s: how far a position may be worked back when recording started after the pass

def metres(lon, lat, lon0, lat0): return (np.asarray(lon) - lon0) * 111320 * np.cos(np.radians(lat0)), (np.asarray(lat) - lat0) * 111200

def position_at(track, t):
    """track: time-sorted rows (t, lon, lat, sog, cog). Returns dict(lon, lat, ve, vn, gap, how) or None.
    ve and vn are the ship's speed east and north in m/s."""
    a = np.asarray(track, float); i = np.searchsorted(a[:, 0], t); before, after = (a[i-1] if i else None), (a[i] if i < len(a) else None)
    if before is not None and after is not None and after[0] - before[0] <= 2 * MAX_GAP and min(t - before[0], after[0] - t) <= MAX_GAP:
        dt = max(after[0] - before[0], 1e-9); w = (t - before[0]) / dt
        lon, lat = before[1] + w * (after[1] - before[1]), before[2] + w * (after[2] - before[2])
        e, n = metres(after[1], after[2], before[1], before[2]); ve, vn = e / dt, n / dt
        if dt < 20: ve, vn = velocity(before)
        return dict(t=t, lon=lon, lat=lat, ve=ve, vn=vn, gap=min(t - before[0], after[0] - t), how="between two reports")
    near = min((r for r in (before, after) if r is not None), key=lambda r: abs(r[0] - t))
    dt = t - near[0]; ve, vn = velocity(near)
    if abs(dt) > MAX_REBUILD: return None
    return dict(t=t, lon=near[1] + ve*dt / (111320*np.cos(np.radians(near[2]))), lat=near[2] + vn*dt / 111200, ve=ve, vn=vn, gap=abs(dt), how="worked back from one report")

def velocity(r):
    if not (0 <= r[3] < 60) or not (0 <= r[4] < 360): return 0.0, 0.0
    return r[3]*KNOT*np.sin(np.radians(r[4])), r[3]*KNOT*np.cos(np.radians(r[4]))

def radar_position(s, o):
    """Where a ship at s appears in the image. A ship moving away from the satellite is drawn too far back along its track."""
    away = (s["ve"]*o["ve_col"] + s["vn"]*o["vn_col"]) * np.sin(np.radians(o["incidence"])); shift = -o["slant_range_m"] / SAT_SPEED * away
    late = o["t"] - s["t"] if "t" in o and "t" in s else 0.0        # each object was imaged at its own second
    e, n = shift*o["ve_row"] + s["ve"]*late, shift*o["vn_row"] + s["vn"]*late
    return s["lon"] + e / (111320*np.cos(np.radians(s["lat"]))), s["lat"] + n / 111200

def limit_m(s):
    """How far apart a pair may be: looser when the ship is fast and its nearest report is old."""
    v = np.hypot(s["ve"], s["vn"]); return min(350 + 0.12 * v * s["gap"] + (0.25 * v * s["gap"] if s["how"].startswith("worked") else 0), 2500)

def match(ships, objs):
    """ships: dicts from position_at with mmsi. objs: dicts with lon, lat, geometry. Returns {object index: (ship index, metres)}."""
    if not ships or not objs: return {}
    D = np.full((len(ships), len(objs)), np.inf); L = np.array([limit_m(s) for s in ships])
    olon, olat = np.array([o["lon"] for o in objs]), np.array([o["lat"] for o in objs])
    for i, s in enumerate(ships):
        e, n = metres(olon, olat, s["lon"], s["lat"])
        for j in np.nonzero(np.hypot(e, n) < 4500)[0]:
            lon, lat = radar_position(s, objs[j]); e, n = metres(olon[j], olat[j], lon, lat); D[i, j] = np.hypot(e, n)
    C = np.minimum(D / L[:, None], 1.0) - np.where(D < L[:, None], np.array([min(o["peak_snr"], 1000) for o in objs]) / 1e5, 0)
    i, j = linear_sum_assignment(C)
    return {int(b): (int(a), float(D[a, b])) for a, b in zip(i, j) if D[a, b] <= L[a]}

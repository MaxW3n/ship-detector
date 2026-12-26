"""Decide which radar objects no broadcast explains, and write what the page shows.

Listing a ship that was broadcasting is the worst mistake here, so an object is listed only if every check passes:
no ship fits it or could have been there, it isn't at that spot on other dates, at least two other passes looked there,
it isn't an echo or cut by an image edge, several ships were being heard nearby, and it looks at least 40 m long.
"""
import json, time, traceback, urllib.parse, urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime
from functools import lru_cache
from pathlib import Path
import numpy as np, pandas as pd
from matplotlib.path import Path as Outline
from .match import limit_m, match, metres, position_at, radar_position
from .radar import OUT, ROOT, draw_chip
from .recorder import connect
PUB = ROOT / "data/baltic/public"
MIN_LENGTH, MIN_SNR, MIN_SHORE_KM, KEEP_H, MIN_FRESH = 40, 30, 1.5, 72, 100
CELL = (0.2, 0.1)

def scenes():
    out = [json.load(open(p)) for p in OUT.glob("*/meta.json")]
    return sorted(out, key=lambda m: m["start"])

def pass_key(m): return f"{m['platform'][-2:].upper()} {m['start'][:13]} {m['orbit']}"
ts = lambda s: datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()

@lru_cache(None)
def lines(scene): return int(ET.parse(OUT/scene/"iw-vh.xml").getroot().find(".//numberOfLines").text)

def load_objects(ms):
    parts = []
    for m in ms:
        o = pd.read_parquet(OUT/m["id"]/"objects.parquet")
        if len(o): parts.append(o.assign(scene=m["id"], pas=pass_key(m), descending=m["direction"] == "descending", edge=(o.row < 60) | (o.row > lines(m["id"]) - 60)))
    return pd.concat(parts, ignore_index=True).sort_values("peak_snr", ascending=False).reset_index(drop=True) if parts else pd.DataFrame(columns=["scene", "pas", "lon", "lat", "edge"])

def drop_overlap(o):
    """Neighbouring scenes of one pass meet end to end, so a ship on the seam appears as two pieces. Keep the brighter one."""
    keep = np.ones(len(o), bool)
    for i in range(len(o)):
        if keep[i]:
            e, n = metres(o.lon[i+1:], o.lat[i+1:], o.lon[i], o.lat[i]); d = np.hypot(e, n); both = (o.edge[i+1:] & o.edge[i]).to_numpy()
            keep[i+1:] &= ~(((d < 120) | (both & (d < 700))) & (o.scene[i+1:] != o.scene[i]).to_numpy())
    return o[keep].reset_index(drop=True)

def listening(con, t0, t1):
    """True only if the feed was polled at least every 3 minutes around the pass and was delivering fresh reports."""
    r = con.execute("select t,fresh from heard where t between ? and ? order by t", (t0 - 480, t1 + 480)).fetchall()
    if not r or min(f for _, f in r) < MIN_FRESH: return False
    return max(np.diff([t0 - 300] + [min(max(t, t0 - 300), t1 + 300) for t, _ in r] + [t1 + 300])) <= 180

def not_a_ship(k): return k < 10_000_000 or 111_000_000 <= k < 112_000_000 or k >= 970_000_000      # shore stations, aircraft, markers and beacons

def jumps(track, t):
    """GPS jamming makes a ship seem to leap. True if two reports near the pass imply more than 60 knots."""
    a = [r for r in track if abs(r[0] - t) < 3700]
    for p, q in zip(a, a[1:]):
        e, n = metres(q[1], q[2], p[1], p[2])
        if np.hypot(e, n) > 1000 and np.hypot(e, n) / max(q[0] - p[0], 1) > 31: return True
    return False

def could_explain(x, tracks, placed, used, jumpy, t, length):
    """Name the reason if any broadcasting ship might be this object. Errs towards not listing."""
    for k, tr in tracks.items():
        small = 0 < (length.get(k) or 0) < 25
        near = [r for r in tr if abs(r[0] - t) < 3700]
        if k in jumpy:
            pts = near; e, n = metres([r[1] for r in pts], [r[2] for r in pts], x["lon"], x["lat"])
            if (np.hypot(e, n) < 3000).any(): return "jumped"
        s = placed.get(k)
        if s:
            lon, lat = radar_position(s, x); e, n = metres(x["lon"], x["lat"], lon, lat); d, v = np.hypot(e, n), np.hypot(s["ve"], s["vn"])
            if k in used:
                if d < limit_m(s) + 300: return "near_ship"
            elif d < max(800 if small else 3000, 1.5 * max(v, 5.0 if s["gap"] > 300 and v > 0.4 else 0) * s["gap"]): return "near_ship"
            continue
        before, after = [r for r in tr if r[0] <= t], [r for r in tr if r[0] > t]       # position at the pass unknown
        for r in ([before[-1]] if before else []) + ([after[0]] if after else []):
            gap = abs(r[0] - t); still = not 1 <= r[3] < 60
            if not still and gap > 3700: continue
            e, n = metres(r[1], r[2], x["lon"], x["lat"])
            if np.hypot(e, n) < (3000 if still else max(3000, 1.3 * r[3] * 0.5144 * gap)): return "stale_ship"
    return None

def size_text(x):
    """The length model learned from ships of 7 to 226 m whose radar smear was under 434 m. Say nothing precise outside that."""
    if x["extent_m"] > 434: return None, "Length unclear"
    if x["length_m"] >= 200: return 200, "200 m or more"
    n = int(round(x["length_m"], -1)); return n, f"~{n} m"

def number(con, oid):
    con.execute("create table if not exists contact(num integer primary key autoincrement, id text unique)"); con.execute("insert or ignore into contact(id) values(?)", (oid,)); con.commit()
    return con.execute("select num from contact where id=?", (oid,)).fetchone()[0]          # never reused

def reception(tracks, t):
    """Share of ships in each area that were heard within 6 minutes of the pass, out of all known to be there around then.
    At the edge of radio range a ship can sit at anchor and be heard once an hour, so silence there means nothing."""
    cells = {}
    for k, tr in tracks.items():
        near = [r for r in tr if abs(r[0] - t) < 10800]
        if not near: continue
        r = min(near, key=lambda r: abs(r[0] - t)); a, b = int(r[1] // CELL[0]), int(r[2] // CELL[1])
        for i in (-1, 0, 1):
            for j in (-1, 0, 1): cells.setdefault((a+i, b+j), []).append(abs(r[0] - t) < 360)
    return {c: (sum(v), sum(v) / len(v)) for c, v in cells.items()}

def assess(ms, all_objs, con):
    """One satellite pass, which may be several scenes. Returns None when nobody was listening."""
    t0, t1 = min(ts(m["start"]) for m in ms), max(ts(m["end"]) for m in ms); t = (t0 + t1) / 2; key = pass_key(ms[0])
    good = listening(con, t0, t1); late = con.execute("select min(t) from heard").fetchone()[0]
    if not good and not (late and 0 < late - t1 < 1200): return None
    o = drop_overlap(all_objs[all_objs.scene.isin([m["id"] for m in ms])].reset_index(drop=True)); objs = o.to_dict("records")
    tracks = {}
    for r in con.execute("select mmsi,t,lon,lat,sog,cog from pos where t between ? and ? order by mmsi,t", (t0 - 93600, t1 + 14400)):
        if not not_a_ship(r[0]): tracks.setdefault(r[0], []).append(r[1:])
    info = {r[0]: r[1] for r in con.execute("select mmsi,length from ship")}; jumpy = {k for k, tr in tracks.items() if jumps(tr, t)}
    ships = [dict(p, mmsi=k) for k, tr in tracks.items() if k not in jumpy and (p := position_at(tr, t))]
    for s in ships: s["length"] = info.get(s["mmsi"]) or 0
    clean, echo = [i for i, x in enumerate(objs) if not x["side_echo"]], [i for i, x in enumerate(objs) if x["side_echo"]]
    m = {clean[j]: v for j, v in match(ships, [objs[i] for i in clean]).items()}; left = [i for i in range(len(ships)) if i not in {a for a, _ in m.values()}]
    m |= {echo[j]: (left[a], d) for j, (a, d) in match([ships[i] for i in left], [objs[i] for i in echo]).items()}
    used = {ships[a]["mmsi"] for a, _ in m.values()}; placed = {s["mmsi"]: s for s in ships}
    cells = reception(tracks, t)
    others, history = all_objs[all_objs.pas != key], [(pass_key(q), Outline(q["outline"])) for q in scenes() if pass_key(q) != key]
    out, why = [], dict(matched=len(m), fixed=0, echo=0, edge=0, unheard=0, small=0, near_shore=0, near_ship=0, stale_ship=0, jumped=0, no_history=0, late=0); jammed = len(jumpy) >= max(5, 0.03 * len(tracks))
    for i, x in enumerate(objs):
        if i in m: continue
        e, n = metres(others.lon.astype(float), others.lat.astype(float), x["lon"], x["lat"])
        reason = ("fixed" if (np.hypot(e, n) < 150).any() else "echo" if x["side_echo"] else "edge" if x["edge"] else "small" if x["length_m"] < MIN_LENGTH or x["peak_snr"] < MIN_SNR
                  else "near_shore" if x["shore_km"] < MIN_SHORE_KM else "late" if not good else "unheard" if (h := cells.get((int(x["lon"] // CELL[0]), int(x["lat"] // CELL[1])), (0, 0)))[0] < 3 or h[1] < 0.8
                  else "no_history" if len({k for k, p in history if p.contains_point((x["lon"], x["lat"]))}) < 2 else "jumped" if jammed else could_explain(x, tracks, placed, used, jumpy, t, info))
        if reason: why[reason] += 1; continue
        near = []
        for s in ships:
            lon, lat = radar_position(s, x); e, n = metres(x["lon"], x["lat"], lon, lat); near.append(float(np.hypot(e, n)))
        oid = f"{x['scene'][:3]}_{x['scene'][17:32]}_{x['n']}"; n, text = size_text(x)
        draw_chip(np.load(OUT/x["scene"]/"chips.npz")["chips"][x["n"]], x["descending"]).save(PUB/f"chips/{oid}.png")
        out.append(dict(id=oid, num=number(con, oid), lon=round(x["lon"], 5), lat=round(x["lat"], 5), t=round(x["t"]), length=n, size=text, brightness=round(x["peak_snr"]), shore_km=round(float(x["shore_km"]), 1),
                        platform=ms[0]["platform"], cable=near_cable(x["lon"], x["lat"]), nearest_km=round(min(near) / 1000, 1) if near else None))
    return dict(key=key, t=round(t), platform=ms[0]["platform"], outlines=[q["outline"] for q in ms], searched_km2=sum(q["searched_km2"] for q in ms), objects=len(o), counts=why, rebuilt=not good, jammed=jammed,
                positions=dict(known=len(ships), jumping=len(jumpy)), unmatched=out)

def near_cable(lon, lat):
    best = None
    for f in json.load(open(PUB/"cables.json"))["features"]:
        c = np.array(f["geometry"]["coordinates"]); e, n = metres(c[:, 0], c[:, 1], lon, lat); a, d = np.c_[e, n][:-1], np.diff(np.c_[e, n], axis=0)
        w = np.clip(-(a*d).sum(1) / np.maximum((d*d).sum(1), 1e-9), 0, 1); m = np.hypot(*(a + w[:, None]*d).T).min() / 1000
        if best is None or m < best["km"]: best = dict(km=round(float(m), 1), name=f["properties"]["name"], kind=f["properties"]["kind"])
    return best

def upcoming():
    """Sentinel-1 repeats each track every 12 days, so past passes predict the next ones."""
    now, out = time.time(), {}
    from .radar import find
    for f in find(12.2):
        t = ts(f["properties"]["start_datetime"]) + 12 * 86400
        if t > now: k = (f["properties"]["platform"], round(t / 600)); out.setdefault(k, dict(t=round(t), platform=f["properties"]["platform"]))
    return sorted(out.values(), key=lambda x: x["t"])[:6]

def cables():
    p = PUB/"cables.json"
    if p.exists(): return
    q = '[out:json][timeout:55][bbox:58.5,18.5,61,29.5];(way["seamark:type"="cable_submarine"];way["communication"="line"]["submarine"="yes"];way["telecom:medium"]["location"="underwater"];way["power"="cable"]["location"~"underwater|submarine"];way["power"="cable"]["submarine"="yes"];way["man_made"="pipeline"]["location"~"underwater|submarine"];way["seamark:type"="pipeline_submarine"];);out geom tags;'
    r = urllib.request.Request("https://overpass-api.de/api/interpreter", data=urllib.parse.urlencode({"data": q}).encode(), headers={"User-Agent": "ship-detector-demo"})
    fs = []
    for w in json.load(urllib.request.urlopen(r, timeout=70))["elements"]:
        g = w.get("tags", {}); kind = "pipeline" if "pipeline" in (g.get("man_made", ""), g.get("seamark:type", "").split("_")[0]) else "power" if g.get("power") else "telecom" if g.get("communication") or g.get("telecom:medium") else "cable"
        fs.append(dict(type="Feature", properties=dict(kind=kind, name=g.get("name", "")), geometry=dict(type="LineString", coordinates=[[round(c["lon"], 4), round(c["lat"], 4)] for c in w["geometry"]])))
    def km(f): c = np.array(f["geometry"]["coordinates"]); e, n = metres(c[1:, 0], c[1:, 1], c[:-1, 0], c[:-1, 1]); return np.hypot(e, n).sum() / 1000 if len(c) > 1 else 0
    fs = [f for f in fs if km(f) >= 25 or (f["properties"]["name"] and km(f) >= 5)]      # the long ones, not harbour lines
    json.dump(dict(type="FeatureCollection", features=fs), open(p, "w")); print(len(fs), "cables and pipelines", flush=True)

def publish():
    (PUB/"chips").mkdir(parents=True, exist_ok=True); ms = scenes(); con = connect(); done = []
    if ms:
        objs, start = load_objects(ms), con.execute("select min(t) from heard").fetchone()[0]
        groups = {}
        for m in ms: groups.setdefault(pass_key(m), []).append(m)
        for g in groups.values():
            t = ts(g[0]["start"])
            if start and t > time.time() - KEEP_H*3600 and t > start - 1200:
                try: r = assess(g, objs, con)
                except Exception: traceback.print_exc(); continue          # one bad pass must not freeze the page
                if r: done.append(r)
    out = dict(updated=round(time.time()), recording_since=con.execute("select min(t) from heard").fetchone()[0], history_passes=len({pass_key(m) for m in ms}), passes=sorted(done, key=lambda r: -r["t"]), upcoming=upcoming())
    tmp = PUB/"flags.tmp"; json.dump(out, open(tmp, "w")); tmp.replace(PUB/"flags.json"); return out
if __name__ == "__main__":
    PUB.mkdir(parents=True, exist_ok=True); cables(); r = publish(); print(json.dumps({k: v for k, v in r.items() if k != "passes"})[:900]); [print({k: v for k, v in p.items() if k not in ("outlines", "unmatched")}, len(p["unmatched"]), "unmatched") for p in r["passes"]]

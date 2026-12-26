"""Record every ship position from Finland's public AIS feed (Digitraffic, by Fintraffic) into SQLite.

The radar image shows ships at one moment, and the feed only gives the latest position, so without this
record there is nothing to match a radar pass against. Run: .venv/bin/python -m baltic.recorder
"""
import gzip, json, sqlite3, time, urllib.request
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
DB = ROOT / "data/baltic/ais.sqlite"
API = "https://meri.digitraffic.fi/api/ais/v1/"

def connect():
    DB.parent.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(DB, timeout=30); c.execute("pragma journal_mode=wal")
    c.execute("create table if not exists pos(mmsi int, t int, lon real, lat real, sog real, cog real, heading int, nav int, primary key(mmsi,t)) without rowid")
    c.execute("create index if not exists pos_t on pos(t)")
    c.execute("create table if not exists ship(mmsi int primary key, name text, type int, length int, width int, draught real, destination text, callsign text, imo int, seen int)")
    c.execute("create table if not exists heard(t int primary key, fresh int)")   # each poll, and how many ships had reported in the last 3 minutes
    return c

def get(path):
    r = urllib.request.Request(API + path, headers={"Accept-Encoding": "gzip", "Digitraffic-User": "ship-detector-demo", "User-Agent": "ship-detector-demo"})
    with urllib.request.urlopen(r, timeout=40) as f:
        b = f.read(); return json.loads(gzip.decompress(b) if f.headers.get("Content-Encoding") == "gzip" else b)

def poll_positions(c):
    rows = []
    for x in get("locations")["features"]:
        p, (lon, lat) = x["properties"], x["geometry"]["coordinates"]
        rows.append((x["mmsi"], p["timestampExternal"] // 1000, lon, lat, p["sog"], p["cog"], p["heading"], p["navStat"]))
    before = c.total_changes; c.executemany("insert or ignore into pos values(?,?,?,?,?,?,?,?)", rows)
    new = c.total_changes - before; now = int(time.time()); c.execute("insert or ignore into heard values(?,?)", (now, sum(now - r[1] < 180 for r in rows))); c.commit()
    return len(rows), new

def poll_ships(c):
    rows = [(v["mmsi"], (v.get("name") or "").strip(), v.get("shipType"), v["referencePointA"] + v["referencePointB"], v["referencePointC"] + v["referencePointD"],
             (v.get("draught") or 0) / 10, (v.get("destination") or "").strip(), (v.get("callSign") or "").strip(), v.get("imo"), v["timestamp"] // 1000) for v in get("vessels")]
    c.executemany("insert or replace into ship values(?,?,?,?,?,?,?,?,?,?)", rows); c.commit()

def run():
    c, n = connect(), 0
    while True:
        t = time.time()
        try:
            got, new = poll_positions(c)
            if n % 10 == 0: poll_ships(c); print(time.strftime("%b %d %H:%M:%S", time.gmtime()), "UTC", got, "ships,", new, "new positions", flush=True)
            n += 1
        except Exception as e: print("recorder:", repr(e)[:200], flush=True)
        time.sleep(max(5, 60 - (time.time() - t)))
if __name__ == "__main__": run()

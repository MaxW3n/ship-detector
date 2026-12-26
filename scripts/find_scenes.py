"""List the radar scenes and charted objects the other scripts need. Run this first."""
import json
from pathlib import Path
import requests
ROOT = Path(__file__).resolve().parents[1]
STAC = "https://planetarycomputer.microsoft.com/api/stac/v1/search"
OSM = """[out:json][timeout:50][bbox:43.1,-80.0,44.4,-76.0];(nwr["seamark:type"];nwr["natural"~"^(reef|shoal|rock)$"];nwr["place"~"^(island|islet)$"];
nwr["man_made"~"^(offshore_platform|lighthouse|beacon|monitoring_station|water_works)$"];nwr["historic"="wreck"];);out center tags;"""

def scenes(*spans):
    out = []
    for a, b in spans:
        r = requests.post(STAC, timeout=60, json={"collections": ["sentinel-1-grd"], "intersects": {"type": "Point", "coordinates": [-78.0, 43.6]},
                                                  "datetime": f"{a}T00:00:00Z/{b}T23:59:59Z", "limit": 100})
        r.raise_for_status(); out += r.json()["features"]
    return {"features": sorted(out, key=lambda f: f["properties"]["datetime"])}

if __name__ == "__main__":
    (ROOT/"data/labeller").mkdir(parents=True, exist_ok=True)
    for name, spans in (("scenes.json", [("2026-06-01", "2026-08-31")]), ("scenes_extra.json", [("2026-03-25", "2026-05-31"), ("2026-09-01", "2026-09-30")])):
        s = scenes(*spans); json.dump(s, open(ROOT/"data"/name, "w")); print(name, len(s["features"]), "scenes")
    p = ROOT/"data/labeller/osm.json"
    if not p.exists():
        r = requests.post("https://overpass-api.de/api/interpreter", data={"data": OSM}, headers={"User-Agent": "ship-detector/1.0"}, timeout=90); r.raise_for_status(); p.write_bytes(r.content)

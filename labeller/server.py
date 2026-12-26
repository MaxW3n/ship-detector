"""Local labelling page. Run: .venv/bin/python labeller/server.py   then open http://localhost:8140

Labels go to data/hand_labels.csv, which training reads. Only this computer can reach the page.
"""
import csv, json, os, sys, threading
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lakeships.handlabels import LABELS, RADIUS_M, match, metres, read_labels
DATA = ROOT / "data/labeller"
CSV = Path(os.environ.get("LABELS_CSV", ROOT / "data/hand_labels.csv"))
PORT = int(os.environ.get("PORT", 8140))
FIELDS = ["day", "lon", "lat", "label", "labelled_at"]
LOCK = threading.Lock()
objects = lambda: json.load(open(DATA / "objects.json"))

def write(rows):
    tmp = CSV.with_suffix(".tmp")   # write beside, then swap, so a crash can't leave half a file
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, FIELDS, extrasaction="ignore"); w.writeheader(); w.writerows(rows)
    os.replace(tmp, CSV)

class H(BaseHTTPRequestHandler):
    def send(self, code, body, kind="application/json"):
        b = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(code); self.send_header("Content-Type", kind); self.send_header("Content-Length", str(len(b)))
        self.send_header("Cache-Control", "no-store"); self.end_headers(); self.wfile.write(b)

    def local(self):   # refuse requests that other websites send through the browser
        ok = {f"localhost:{PORT}", f"127.0.0.1:{PORT}"}
        origin = self.headers.get("Origin")
        return self.headers.get("Host") in ok and (origin is None or origin.removeprefix("http://") in ok)

    def do_GET(self):
        if not self.local(): return self.send(403, {"error": "local use only"})
        path = self.path.split("?")[0]
        if path == "/": return self.send(200, (Path(__file__).parent / "index.html").read_bytes(), "text/html; charset=utf-8")
        if path == "/api/objects":
            f = DATA / "objects.json"
            if not f.exists(): return self.send(500, {"error": "Run scripts/prepare_labels.py first."})
            objs = objects()
            try:
                with LOCK: rows = read_labels(CSV)
            except ValueError as e: return self.send(500, {"error": str(e)})
            return self.send(200, {"objects": objs, "labels": {objs[j]["key"]: rows[i]["label"] for i, j in match(rows, objs).items()}})
        if path.startswith("/img/"):
            p = DATA / "img" / Path(path).name
            if p.suffix == ".png" and p.exists(): return self.send(200, p.read_bytes(), "image/png")
        self.send(404, {"error": "not found"})

    def do_POST(self):
        if not self.local() or self.headers.get("Content-Type") != "application/json": return self.send(403, {"error": "local use only"})
        if self.path != "/api/label": return self.send(404, {"error": "not found"})
        try:
            d = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            objs = objects(); known = {o["key"]: o for o in objs}
            o, label = known[d["key"]], d["label"]
            if label is not None and label not in LABELS: raise ValueError(label)
        except (KeyError, ValueError, TypeError): return self.send(400, {"error": "bad label"})
        with LOCK:
            try: rows = read_labels(CSV)
            except ValueError as e: return self.send(500, {"error": str(e)})
            # drop this object's old label, including one saved before the detector moved it slightly
            m = match(rows, objs)
            rows = [r for i, r in enumerate(rows) if (objs[m[i]] is not o if i in m else r["day"] != o["day"] or metres(r, o) > RADIUS_M)]
            if label is not None: rows.append(dict(day=o["day"], lon=o["lon"], lat=o["lat"], label=label, labelled_at=datetime.now(timezone.utc).isoformat(timespec="seconds")))
            write(rows)
        self.send(200, {"ok": True, "count": len(rows)})

    def log_message(self, *a): pass

if __name__ == "__main__":
    print(f"Open http://localhost:{PORT}   labels: {CSV}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", PORT), H).serve_forever()

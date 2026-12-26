"""Everything in one program: record ships, watch for new radar passes, and serve the page at http://localhost:8150"""
import threading, time, traceback
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from . import assess, radar, recorder
from .mask import Mask
PORT = 8150

def watch():
    mask = Mask(); assess.PUB.mkdir(parents=True, exist_ok=True)
    while True:
        try:
            assess.cables()
            for f in radar.find(3):
                if not (radar.OUT / f["id"] / "meta.json").exists(): radar.process(f, mask)
            r = assess.publish(); print(time.strftime("%b %d %H:%M", time.gmtime()), "UTC checked;", sum(len(p["unmatched"]) for p in r["passes"]), "unmatched listed", flush=True)
        except Exception: traceback.print_exc()
        time.sleep(600)

class Page(SimpleHTTPRequestHandler):
    def translate_path(self, path):
        p = path.split("?")[0]
        base, rel = (assess.PUB, p[6:]) if p.startswith("/data/") else (recorder.ROOT / "baltic/web", p.lstrip("/") or "index.html")
        f = (base / rel).resolve(); return str(f if f.is_relative_to(base.resolve()) else base / "missing")
    def end_headers(self): self.send_header("Cache-Control", "no-cache"); super().end_headers()
    def list_directory(self, path): self.send_error(404)
    def log_message(self, *a): pass

if __name__ == "__main__":
    for f in (recorder.run, watch): threading.Thread(target=f, daemon=True).start()
    print(f"Open http://localhost:{PORT}", flush=True); ThreadingHTTPServer(("127.0.0.1", PORT), Page).serve_forever()

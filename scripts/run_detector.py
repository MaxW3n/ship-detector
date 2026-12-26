import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lakeships.detect import detect_scene, ROOT
(ROOT/"outputs/detections").mkdir(parents=True, exist_ok=True)
for day in sys.argv[1:]:
    t = time.time(); o, area = detect_scene(day)
    o.to_parquet(ROOT/f"outputs/detections/{day}.parquet")
    print(day, "objects", len(o), "searched km2", round(area), f"{time.time()-t:.0f}s", flush=True)

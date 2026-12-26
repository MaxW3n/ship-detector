"""Hand labels: checking the file, and joining labels to objects by date and place.
Ids and exact positions change when the detector is rerun, so a label belongs to the nearest object within 50 m."""
import csv, math, re
LABELS = ("ship", "fixed", "false", "unsure")
RADIUS_M = 50

def metres(a, b):
    return math.hypot((float(a["lon"]) - float(b["lon"])) * 80500, (float(a["lat"]) - float(b["lat"])) * 111200)

def read_labels(path):
    rows = []
    if not path.exists(): return rows
    with open(path, newline="", encoding="utf-8-sig") as f:
        for n, r in enumerate(csv.DictReader(f), 2):
            try:
                ok = re.fullmatch(r"\d{4}-\d\d-\d\d", r["day"]) and r["label"] in LABELS and -80 <= float(r["lon"]) <= -76 and 43 <= float(r["lat"]) <= 44.5
            except (KeyError, TypeError, ValueError): ok = False
            if not ok: raise ValueError(f"{path.name} line {n} can't be read. Dates must look like 2026-07-17 and labels must be one of {', '.join(LABELS)}.")
            rows.append(r)
    return rows

def match(rows, objs):
    """{row index: object index}, one to one, nearest pairs first; the newer label wins a tie."""
    pairs = []
    for i, r in enumerate(rows):
        for j, o in enumerate(objs):
            if r["day"] == o["day"] and (d := metres(r, o)) <= RADIUS_M: pairs.append((round(d), -i, j))
    out, used = {}, set()
    for _, i, j in sorted(pairs):
        if -i not in out and j not in used: out[-i] = j; used.add(j)
    return out

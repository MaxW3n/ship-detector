"""Blind sheets for automatic labelling: the 150 unexplained objects shuffled with 34 whose answer is already known."""
import json, sys
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import numpy as np, pandas as pd
from PIL import Image, ImageDraw, ImageFont
import prepare_labels as P
from lakeships.split import TUNE, EXTRA
OUT = P.ROOT/"data/autolabel"; (OUT/"pages").mkdir(parents=True, exist_ok=True); KEYS = Path(sys.argv[1])
rng = np.random.default_rng(7)
allo = P.build(use_hand_labels=False)
page = json.load(open(P.OUT/"objects.json"))
s = allo[(allo.label == "ship") & allo.ais_length.notna()]
small, mid = s[s.ais_length < 30], s[s.ais_length.between(30, 150)]
ships = pd.concat([small, mid.sample(6, random_state=1), s[s.ais_length > 150].sample(2, random_state=1)])
f = allo[allo.label == "not_ship"].copy(); f["spot"] = f.lon.round(2).astype(str) + f.lat.round(2).astype(str)
fixed = f.sample(frac=1, random_state=1).drop_duplicates("spot").head(10)
raw = pd.concat([pd.read_parquet(P.ROOT/f"outputs/detections/{d}.parquet") for d in TUNE + EXTRA]); kept = set(allo.day + allo.id)
echo = raw[raw.side_echo & ~(raw.day + raw.id).isin(kept)].sample(8, random_state=1)
known = pd.concat([ships.assign(truth="ship"), fixed.assign(truth="fixed"), echo.assign(truth="false")], ignore_index=True)
print(known.truth.value_counts().to_dict())
P.IMG = OUT/"img"; P.IMG.mkdir(exist_ok=True)
ctx, _ = P.gather(allo, known, wind_cache=False)
for c, q in zip(ctx, known.itertuples()):
    c["echo"] = False                                                  # don't give the answer away
    if q.truth == "ship":                                              # hide the ship's own broadcast
        c["ships"] = [x for x in c["ships"] if not (x["taken"] and x["length"] == round(q.ais_length))]
items = [(c, P.IMG, q.truth) for c, q in zip(ctx, known.itertuples())] + [(c, P.OUT/"img", None) for c in page]
items = [items[i] for i in rng.permutation(len(items))]
font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 15); cap = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 12)
key = {}
def tile(n, c, img):
    T = Image.new("RGB", (1240, 470), "white"); d = ImageDraw.Draw(T); d.text((8, 4), f"OBJECT {n:03d}", fill="black", font=font)
    x = 8
    for tag, name, w in (("vh", "radar, 800 m wide", 300), ("shape", "contrast set to object, 400 m", 200), ("wide", "surroundings, 3 km", 200)):
        T.paste(Image.open(img/f"{c['key']}_{tag}.png").convert("RGB").resize((w, w), 0), (x, 26)); d.text((x, 28 + w), name, fill="black", font=cap); x += w + 8
    for p in c["photos"]:
        T.paste(Image.open(img/p["file"]).resize((150, 150), 0), (x, 26)); d.text((x, 178), f"photo {p['day'][5:]}", fill="black", font=cap); x += 158
    m = len(c["passes"])
    if m:
        w = min(58, 1220 // m); S = Image.open(img/f"{c['key']}_passes.png").convert("RGB")
        for i, p in enumerate(c["passes"]):
            T.paste(S.crop((i*40, 0, i*40+40, 40)).resize((w-3, w-3), 0), (8+i*w, 382))
            if p["back"]: d.rectangle((8+i*w, 382, 8+i*w+w-4, 382+w-4), outline="orange", width=3)
            d.text((8+i*w, 382+w), p["day"][5:], fill="black", font=cap)
    back = [p for p in c["passes"] if p["back"]]
    ships = "; ".join(f"{x['length'] or '?'} m ship {x['km']} km away, {x['knots']} kn" + (" (already paired with another object)" if x["taken"] else "") for x in c["ships"]) or "none within 5 km"
    chart = "; ".join(f"{x['kind']} {x['name']} {x['m']} m away" for x in c["chart"]) or ("nothing (no Canadian chart loaded)" if c["canada"] else "nothing within 600 m")
    lines = [f"Date {c['day']} {c['time']}   wind {c['wind']} kn", f"Size about {c['length']} x {c['width']} m   brightness {c['brightness']} (12 = minimum)", f"Shore {c['shore']} km", f"Broadcasting: {ships[:150]}",
             f"Returns at this spot on {len(back)} of {m} other passes (orange below)", f"Chart: {chart[:120]}"]
    for i, l in enumerate(lines): d.text((324, 252 + i*20), l, fill="black", font=cap)
    return T
for n, (c, img, truth) in enumerate(items, 1): key[f"{n:03d}"] = dict(key=c["key"], day=c["day"], lon=c["lon"], lat=c["lat"], truth=truth); items[n-1] = tile(n, c, img)
for b in range(0, len(items), 4):
    pg = Image.new("RGB", (1240, 480 * len(items[b:b+4])), "black")
    for i, t in enumerate(items[b:b+4]): pg.paste(t, (0, i*480))
    pg.save(OUT/"pages"/f"page_{b//4+1:02d}.png")
json.dump(key, open(KEYS, "w")); print(len(items), "objects", len(list((OUT/'pages').glob('*.png'))), "pages")

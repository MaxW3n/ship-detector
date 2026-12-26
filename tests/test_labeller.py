"""Every object on the labelling page must reach the same object in the training table."""
import json
import numpy as np, pandas as pd, pytest
from lakeships.dataset import build, apply_hand_labels, ROOT

def test_page_labels_land_on_the_right_objects():
    f = ROOT/"data/labeller/objects.json"
    if not f.exists(): pytest.skip("page not prepared")
    objs = json.load(open(f)); o = build(use_hand_labels=False)
    names = np.array(["ship", "fixed", "false", "unsure"])[np.arange(len(objs)) % 4]
    h = apply_hand_labels(o, [dict(day=x["day"], lon=x["lon"], lat=x["lat"], label=n) for x, n in zip(objs, names)])
    assert len({x["key"] for x in objs}) == len(objs) == (o.label == "unknown").sum()
    want = {x["key"]: {"ship": "ship", "fixed": "not_ship", "false": "not_ship", "unsure": "unknown"}[n] for x, n in zip(objs, names)}
    got = {f"{q.day}_{q.lon:.5f}_{q.lat:.5f}": q.label for q in h.itertuples()}
    assert all(got[k] == v for k, v in want.items())
    rest = o.label != "unknown"; assert (h.label[rest] == o.label[rest]).all()

def test_no_test_scene_reaches_the_page():
    from lakeships.split import TEST
    f = ROOT/"data/labeller/objects.json"
    if not f.exists(): pytest.skip("page not prepared")
    assert not {x["day"] for x in json.load(open(f))} & set(TEST)

def test_label_follows_its_own_object():
    from lakeships.handlabels import match
    A, B = dict(day="d", lon=-78.0, lat=43.6), dict(day="d", lon=-78.0, lat=43.60036)   # 40 m apart
    near_a, near_b = dict(A, lat=43.6001), dict(B, lat=43.6003)
    assert match([near_b, near_a], [A, B]) == {0: 1, 1: 0}
    assert match([near_a], [dict(A, day="e")]) == {}                                     # other date
    assert match([dict(A), dict(A)], [A]) == {1: 0}                                      # newer label wins

def test_bad_label_file_names_the_line(tmp_path):
    from lakeships.handlabels import read_labels
    f = tmp_path/"x.csv"; f.write_text("\ufeffday,lon,lat,label\n2026-07-17,-79,43.5,ship\n7/17/2026,-79,43.5,ship\n", encoding="utf-8")
    with pytest.raises(ValueError, match="line 3"): read_labels(f)

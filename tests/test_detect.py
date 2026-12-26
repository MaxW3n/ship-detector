import numpy as np, glob, pytest
from lakeships.detect import bright_mask, measure
from lakeships.geo import SceneGeo

def water(seed=0, n=600):
    # 4.4-look radar speckle: intensity is gamma distributed, amplitude is its square root
    return np.sqrt(np.random.default_rng(seed).gamma(4.4, 2500 / 4.4, (n, n))).astype(np.uint16) + 1

def run(vh, k=8):
    ok = np.ones(vh.shape, bool); h, s, m = bright_mask(vh, ok, k, 61, 121)
    return measure(vh, vh, h, s, m, 2, 4)

def test_finds_planted_ship_at_right_place_and_size():
    vh = water(); vh[300:303, 200:215] = 500           # 150 m x 30 m
    o = run(vh); assert len(o) == 1
    assert abs(o[0]["row"] - 301) < 1 and abs(o[0]["col"] - 207) < 1
    assert 130 <= o[0]["extent_m"] <= 190

def test_empty_water_is_quiet():
    assert sum(len(run(water(s))) for s in range(5)) == 0

def test_two_close_ships_stay_separate():
    vh = water(1); vh[300:303, 200:215] = 500; vh[300:303, 240:255] = 500
    assert len(run(vh)) == 2

def test_large_ships_450_m_apart_are_both_found():
    vh = water(2); vh[250:254, 250:280] = 1500; vh[295:299, 250:280] = 1500
    o = run(vh, 12); assert len(o) == 2 and all(x["extent_m"] > 280 for x in o)

def test_hand_labels():
    import pandas as pd
    from lakeships.dataset import apply_hand_labels
    o = pd.DataFrame(dict(day="d", lon=[-78., -77.], lat=43.6, label="ship", mmsi=1., ais_length=1., ais_sog=1., ais_type=1., pair_km=1.))
    h = apply_hand_labels(o, [dict(day="d", lon=-78.0001, lat=43.6, label="unsure")])
    assert h.label.tolist() == ["unknown", "ship"] and np.isnan(h.mmsi[0])
    with pytest.raises(ValueError): apply_hand_labels(o, [dict(day="d", lon=-78., lat=43.6, label="ships")])

def test_pixel_lonlat_round_trip():
    fs = glob.glob("data/radar/*/iw-vh.xml")
    if not fs: pytest.skip("no scenes")
    g = SceneGeo.from_file(fs[0]); r, c = np.array([5000., 9000.]), np.array([8000., 15000.])
    r2, c2 = g.to_pixel(*g.to_lonlat(r, c)); assert np.abs(r2 - r).max() < 1 and np.abs(c2 - c).max() < 1

import numpy as np, pytest
from baltic.match import position_at, radar_position, match
T = 1_000_000.0
OBJ = dict(ve_row=0., vn_row=1., ve_col=1., vn_col=0., incidence=39., slant_range_m=865_000., peak_snr=100.)   # track heads north, radar looks east

def test_position_between_reports():
    p = position_at([(T-60, 25.0, 60.0, 10, 90), (T+60, 25.01, 60.0, 10, 90)], T)
    assert p["lon"] == pytest.approx(25.005) and p["ve"] == pytest.approx(0.01*111320*0.5/120, rel=.01) and p["how"].startswith("between")
def test_worked_back_from_one_report():
    p = position_at([(T+600, 25.0, 60.0, 10, 0)], T); assert (60.0-p["lat"])*111200 == pytest.approx(10*0.514444*600, rel=.01)
def test_too_old_is_unknown(): assert position_at([(T-4000, 25., 60., 0, 0)], T) is None
def test_long_silence_is_not_interpolated():
    p = position_at([(T-3000, 25., 60., 0, 0), (T+3000, 26., 60., 0, 0)], T); assert p is None
def test_shift_backward_when_moving_away():
    s = dict(lon=25., lat=60., ve=5.144, vn=0.); lon, lat = radar_position(s, OBJ); assert (lat-60)*111200 == pytest.approx(-373, abs=5) and lon == pytest.approx(25.)
def test_moving_ship_matches_its_shifted_object():
    s = dict(mmsi=1, lon=25., lat=60., ve=10., vn=0., gap=5, how="between two reports")
    true = dict(OBJ, lon=25., lat=60 - 725/111200); wrong = dict(OBJ, lon=25., lat=60 + 725/111200)
    assert list(match([s], [wrong, true])) == [1]
def test_one_ship_cannot_explain_two_objects():
    s = dict(mmsi=1, lon=25., lat=60., ve=0., vn=0., gap=5, how="between two reports"); assert len(match([s], [dict(OBJ, lon=25., lat=60.), dict(OBJ, lon=25., lat=60.001)])) == 1
def test_far_ship_does_not_break_a_good_pair():
    a = dict(mmsi=1, lon=25., lat=60., ve=0., vn=0., gap=5, how="between two reports"); b = dict(a, mmsi=2, lon=25.02)
    m = match([a, b], [dict(OBJ, lon=25.003, lat=60.), dict(OBJ, lon=25., lat=60.02)]); assert m and m[0][0] == 0

# ---- listing rules: each case once listed a ship that was broadcasting
import sqlite3
import pandas as pd
from baltic import assess as A
ME = dict(id="S1D_IW_GRDH_1SDV_20260101T050000_x", start="2026-01-01T05:00:00Z", end="2026-01-01T05:00:25Z", platform="sentinel-1d", orbit=1, direction="ascending", outline=[[24, 59], [27, 59], [27, 61], [24, 61]], searched_km2=1)
T0 = A.ts(ME["start"]) + 12.5
def obj(lon=25., lat=59.9, **k):
    return {**OBJ, **dict(scene=ME["id"], pas=A.pass_key(ME), lon=lon, lat=lat, t=T0, length_m=120., extent_m=150., peak_snr=500., shore_km=20., side_echo=False, edge=False, descending=False, n=0), **k}
@pytest.fixture
def run(tmp_path, monkeypatch):
    def go(ships, objs, fresh=500, polls=range(-3600, 3601, 60), history=2, others=()):
        c = sqlite3.connect(":memory:"); c.execute("create table pos(mmsi int,t int,lon real,lat real,sog real,cog real)"); c.execute("create table ship(mmsi int,length int)"); c.execute("create table heard(t int,fresh int)")
        c.executemany("insert into heard values(?,?)", [(int(T0+p), fresh) for p in polls])
        for k in range(4): c.executemany("insert into pos values(?,?,?,?,0,0)", [(230000001+k, int(T0+d), 25.15, 59.95+k*.002) for d in range(-600, 601, 120)])     # ships heard nearby
        for k, rows in ships.items(): c.executemany("insert into pos values(?,?,?,?,?,?)", [(k, int(T0+d), *r) for d, *r in rows]); c.execute("insert into ship values(?,120)", (k,))
        (tmp_path/"chips").mkdir(exist_ok=True); monkeypatch.setattr(A, "PUB", tmp_path); monkeypatch.setattr(A, "near_cable", lambda *a: None); monkeypatch.setattr(A, "OUT", tmp_path)
        (tmp_path/ME["id"]).mkdir(exist_ok=True); np.savez(tmp_path/ME["id"]/"chips.npz", chips=np.full((5, 64, 64), 100, "uint16"))
        monkeypatch.setattr(A, "scenes", lambda: [ME] + [dict(ME, start=f"2025-12-{20+i}T05:00:00Z") for i in range(history)])
        return A.assess([ME], pd.DataFrame(list(objs) + list(others)), c)
    return go
HERE = (25., 59.9)
def test_truly_unexplained_object_is_listed(run): assert len(run({}, [obj()])["unmatched"]) == 1
def test_anchored_ship_silent_26_min(run): r = run({5*10**8: [(-1560, *HERE, 0, 0), (1560, *HERE, 0, 0)]}, [obj()]); assert not r["unmatched"] and r["counts"]["stale_ship"] == 1
def test_anchored_ship_silent_20_hours(run): assert not run({5*10**8: [(-72000, *HERE, 0, 0)]}, [obj()])["unmatched"]
def test_moving_ship_silent_40_min(run): assert not run({5*10**8: [(-2400, 25., 59.79, 10, 0)]}, [obj()])["unmatched"]
def test_frozen_feed_is_not_listening(run): assert run({}, [obj()], fresh=0) is None
def test_gap_in_polls_is_not_listening(run): assert run({}, [obj()], polls=[*range(-3600, -399, 60), *range(400, 3601, 60)]) is None
def test_speck_cannot_steal_the_ship(run):
    s = [(d, *HERE, 0, 0) for d in range(-600, 601, 60)]; assert not run({5*10**8: s}, [obj(lon=25.00358), obj(lon=24.9982, length_m=20., peak_snr=15., n=1)])["unmatched"]
def test_gps_jump(run): s = [(d, 24.5 if abs(d) < 400 else 25., 59.9, 0, 0) for d in range(-3000, 3001, 120)]; r = run({5*10**8: s}, [obj()]); assert not r["unmatched"] and r["counts"]["jumped"] == 1
def test_ship_that_turned_after_a_gap(run):
    s = [(1100, 25.12, 59.9, 15.6, 0)]; r = run({5*10**8: s}, [obj()], polls=range(800, 3600, 60)); assert r["rebuilt"] and not r["unmatched"] and r["counts"]["late"] == 1
def test_patchy_radio_reception(run):
    far = {240000001+i: [(-5000, 25.1, 59.9+i*.003, 0, 0), (5000, 25.1, 59.9+i*.003, 0, 0)] for i in range(5)}; r = run(far, [obj(lon=24.95, lat=59.86)]); assert not r["unmatched"] and r["counts"]["unheard"] == 1
def test_no_history_there(run): r = run({}, [obj()], history=1); assert not r["unmatched"] and r["counts"]["no_history"] == 1
def test_seen_on_another_date_is_fixed(run): assert run({}, [obj()], others=[obj(pas="other", scene="other")])["counts"]["fixed"] == 1
def test_wrong_identity_number_still_counts(run): assert not run({123456789: [(d, *HERE, 0, 0) for d in range(-600, 601, 60)]}, [obj()])["unmatched"]
def test_image_edge_is_never_listed(run): assert run({}, [obj(edge=True)])["counts"]["edge"] == 1
def test_ship_cut_by_the_seam_becomes_one():
    o = pd.DataFrame([obj(edge=True), obj(lat=59.90205, scene="next", edge=True)]); assert len(A.drop_overlap(o)) == 1
def test_empty_pass(run): assert run({}, [], others=[obj(pas="other", scene="other")])["unmatched"] == []
def test_fast_ship_matches_at_the_objects_own_second(run):
    s = [(d, 25. + 10.3*d/(111320*np.cos(np.radians(59.9))), 59.9, 20, 90) for d in range(-600, 601, 60)]; lon, lat = radar_position(dict(t=T0, lon=25., lat=59.9, ve=10.3, vn=0.), dict(OBJ, t=T0+37.5))
    assert run({5*10**8: s}, [obj(lon=lon, lat=lat, t=T0+37.5)])["counts"]["matched"] == 1
def test_length_text(): assert [A.size_text(dict(extent_m=e, length_m=l))[1] for e, l in ((150, 122), (500, 130), (300, 215))] == ["~120 m", "Length unclear", "200 m or more"]

def test_moskva_replay_claims():
    import json
    r = json.load(open(A.ROOT/"baltic/web/moskva/replay.json")); f = {x["day"]: x["contacts"] for x in r["frames"]}
    free = {d: [c for c in cs if not c["fixed"]] for d, cs in f.items()}; assert [len(free[d]) for d in sorted(free)] == [5, 5, 0] and all(sum(c["fixed"] for c in cs) == 3 for cs in f.values())
    m = next(c for c in f["2022-04-13"] if c["main"]); assert m["m_published"] == 6 and m["size"] == "~200 m" and sum(0 < c["m_published"] < 5000 for c in free["2022-04-13"]) == 4
    a = next(c for c in f["2022-04-12"] if c["main"]); e, n = metres(a["lon"], a["lat"], r["photo"]["lon"], r["photo"]["lat"]); assert 4500 < np.hypot(e, n) < 5200
from baltic.match import metres

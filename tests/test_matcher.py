"""Checks for Max's matcher. Each is skipped until its function is written."""
import numpy as np, pandas as pd, pytest
from lakeships import matcher as m

def call(f, *a, **k):
    try: return f(*a, **k)
    except NotImplementedError: pytest.skip("not written yet")

T = pd.Timestamp("2026-07-01T23:00:00Z")
def track(before, after):
    return pd.DataFrame(dict(t=[T - pd.Timedelta(seconds=before), T + pd.Timedelta(seconds=after)],
                             longitude=[-78.0, -77.9], latitude=[43.6, 43.6], sog=[10.0, 10.0], cog=[90.0, 90.0]))

def test_position_halfway(): assert call(m.position_at, track(60, 60), T)[0] == pytest.approx(-77.95, abs=1e-4)
def test_position_uneven(): assert call(m.position_at, track(30, 90), T)[0] == pytest.approx(-77.975, abs=1e-4)
def test_gap_returns_none(): assert call(m.position_at, track(400, 60), T) is None

# satellite heading north and looking right, so a ship going east moves away from it
def test_shift_size_and_direction(): assert call(m.radar_shift_m, 10, 90, 0, 39, 865_000) == pytest.approx(-373, abs=5)
def test_shift_flips_when_approaching(): assert call(m.radar_shift_m, 10, 270, 0, 39, 865_000) == pytest.approx(373, abs=5)
def test_no_shift_along_track(): assert call(m.radar_shift_m, 10, 0, 0, 39, 865_000) == pytest.approx(0, abs=1)

def test_far_ship_does_not_steal_a_pair():
    ships, objs = np.array([[0., 0.], [1000., 0.]]), np.array([[400., 0.], [0., 1000.]])
    assert sorted((int(a), int(b)) for a, b in call(m.match, ships, objs)) == [(0, 0)]
def test_picks_smallest_total():
    ships, objs = np.array([[0., 0.], [200., 0.]]), np.array([[150., 0.], [450., 0.]])
    assert sorted((int(a), int(b)) for a, b in call(m.match, ships, objs)) == [(0, 0), (1, 1)]

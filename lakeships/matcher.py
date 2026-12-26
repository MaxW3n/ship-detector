"""Match radar objects to broadcasting ships. NOT WRITTEN YET (Max is writing this one by hand).

Useful inputs:
  lakeships.ais.load_ais(day)      every AIS report on the lake that day (t, latitude, longitude, sog in knots, cog in degrees)
  outputs/detections/<day>.parquet radar objects (row, col, lon, lat, time, incidence, slant_range_m)
                                   side_echo marks a possible echo of a brighter ship nearby
  lakeships.geo.SceneGeo           to_pixel / to_lonlat. Rows increase along the satellite's track; 1 pixel = 10 m.
"""

def position_at(track, t, max_gap_s=300):
    """Ship's (lon, lat, sog, cog) at time t, from the reports before and after. None if either is more than max_gap_s away."""
    raise NotImplementedError

def radar_shift_m(sog_knots, cog_deg, sat_heading_deg, incidence_deg, slant_range_m, sat_speed_ms=7510.0):
    """How far along the satellite's track the ship appears shifted, in metres. Positive = forward."""
    raise NotImplementedError

def match(ships_xy_m, objects_xy_m, limit_m=500.0):
    """List of (ship index, object index) pairs with the smallest total distance.

    When comparing totals, any distance over limit_m counts as limit_m. Pairs over limit_m are then discarded.
    """
    raise NotImplementedError

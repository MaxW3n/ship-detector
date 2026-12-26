"""Scene geometry: convert between pixel (row, col) in a full Sentinel-1 scene and lon/lat.

Radar measures distance, so a control point on a hill lands in a different column from a point at
lake level directly below it. Each control point is first moved to the column it would have at lake
level: height difference / tan(incidence angle). After that the mapping is smooth.
"""
import xml.etree.ElementTree as ET
import numpy as np

LON0, LAT0 = -78.0, 43.6
LAKE_LEVEL_M = 39.0  # height above the WGS84 ellipsoid, as in the annotation grid (about 75 m above sea level)
PIXEL_M = 10.0
DEG = 7

def read_grid(annotation_xml):
    """Rows of (row, col, lon, lat, height, incidence_deg, slant_range_m)."""
    out = []
    for p in ET.parse(annotation_xml).getroot().iter("geolocationGridPoint"):
        g = lambda k: float(p.find(k).text)
        out.append((g("line"), g("pixel"), g("longitude"), g("latitude"), g("height"),
                    g("incidenceAngle"), g("slantRangeTime") * 299792458.0 / 2))
    return np.array(out)

def _terms(x, y):
    return np.stack([x**i * y**j for i in range(DEG + 1) for j in range(DEG + 1 - i)], -1)

class SceneGeo:
    def __init__(self, grid, level_m=LAKE_LEVEL_M, origin=(LON0, LAT0)):
        g = np.asarray(grid, float); self.origin = origin
        row = g[:, 0]
        col = g[:, 1] + (g[:, 4] - level_m) / np.tan(np.radians(g[:, 5])) / PIXEL_M
        self._rc0 = np.array([row.mean(), col.mean()]); self._rcs = np.array([row.std(), col.std()])
        L = _terms(g[:, 2] - origin[0], g[:, 3] - origin[1])
        P = _terms((row - self._rc0[0]) / self._rcs[0], (col - self._rc0[1]) / self._rcs[1])
        self._inv, *_ = np.linalg.lstsq(L, np.c_[row, col], rcond=None)
        self._fwd, *_ = np.linalg.lstsq(P, g[:, 2:4], rcond=None)
        self._inc, *_ = np.linalg.lstsq(P, g[:, 5:7], rcond=None)
        self.residual_px = np.abs(L @ self._inv - np.c_[row, col]).max(0)

    @classmethod
    def from_file(cls, path, **kw): return cls(read_grid(path), **kw)

    def _p(self, row, col):
        row, col = np.broadcast_arrays(np.asarray(row, float), np.asarray(col, float))
        return _terms((row - self._rc0[0]) / self._rcs[0], (col - self._rc0[1]) / self._rcs[1])

    def to_lonlat(self, row, col):
        v = self._p(row, col) @ self._fwd
        return v[..., 0], v[..., 1]

    def to_pixel(self, lon, lat):
        v = _terms(np.asarray(lon, float) - self.origin[0], np.asarray(lat, float) - self.origin[1]) @ self._inv
        return v[..., 0], v[..., 1]

    def incidence_and_range(self, row, col):
        """Incidence angle in degrees and slant range (distance to satellite) in metres."""
        v = self._p(row, col) @ self._inc
        return v[..., 0], v[..., 1]

class LakeMask:
    def __init__(self, path):
        z = np.load(path)
        self.shore, self.w, self.n, self.step = z["shore_km"], float(z["west"]), float(z["north"]), float(z["step"])

    def shore_km(self, lon, lat):
        """Distance to the nearest shore in km; 0 on land and outside the lake."""
        r = np.floor((self.n - np.asarray(lat)) / self.step).astype(int)
        c = np.floor((np.asarray(lon) - self.w) / self.step).astype(int)
        ok = (r >= 0) & (c >= 0) & (r < self.shore.shape[0]) & (c < self.shore.shape[1])
        return np.where(ok, self.shore[np.clip(r, 0, self.shore.shape[0]-1), np.clip(c, 0, self.shore.shape[1]-1)], 0.0)

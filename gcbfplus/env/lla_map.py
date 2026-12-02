"""Offline surface map on a regular lat/lon grid (e.g. obstacles/lla_grid_*.mat), local frame, and JAX queries.

Frame
-----
`MapFrame` is an equirectangular local frame: x east, y north (feet), z = altitude MSL (feet).
It is linear in (lat, lon), so a regular lat/lon grid becomes a regular grid of exact rectangles (no resampling).
The E-W scale is exact at `lat_ref`; elsewhere its error is |cos(lat)/cos(lat_ref) - 1| (< 0.5 % on the NYC grid).

Units
-----
The whole AAM stack (map, city generator, env, dynamics, viewer) works in feet and seconds: positions ft, speeds
ft/s, accelerations ft/s^2. Map files may store heights in meters (the NYC .mat does); `LLAGrid.load` converts them.
Displays use ft, NM for long horizontal distances and kt for speed. R_EARTH stays in meters to match
sensors/adsb_sensor.py (which is SI).

Map model
---------
The map is its grid points: each cell's center (lat, lon) at its surface height h MSL (ground + structures;
water = 0). Outside the loaded grid the surface is h = 0. An agent ingests every grid point inside a horizontal
square centered on it (`MapQuery.box_points`), and safety is a cylinder around each point (`cylinder_margin`):
a point is violated when the agent is within r_h of it horizontally AND less than v above its height.
"""
import pathlib
from typing import Optional, Tuple

import jax
import jax.lax as lax
import jax.numpy as jnp
import numpy as np
import scipy.io as sio

R_EARTH = 6378137.0  # m
M_PER_FT = 0.3048
R_EARTH_FT = R_EARTH / M_PER_FT
FT_PER_NM = 6076.115
KT_PER_FTPS = 3600.0 / FT_PER_NM  # ft/s -> knots
G_FT = 32.174  # ft/s^2
GRID_DEG = 1.0 / 1200.0  # 3 arc-seconds
DEFAULT_MAP = (pathlib.Path(__file__).resolve().parents[2] / "obstacles" /
               "lla_grid_NYCNJ_3_arcsec_mean_999prc_15std_movmedian10_5.mat")

# (lat_min, lat_max, lon_min, lon_max)
Region = Tuple[float, float, float, float]


class MapFrame:
    """LLA <-> local map frame (x east, y north, z alt MSL; all ft). LLA = [lat deg, lon deg, alt ft MSL].
    Use numpy float64 for LLA; works on (..., 3)."""

    def __init__(self, lat0: float, lon0: float, lat_ref: float):
        self.lat0, self.lon0, self.lat_ref = float(lat0), float(lon0), float(lat_ref)
        self.ft_per_deg_lat = R_EARTH_FT * np.pi / 180.0
        self.ft_per_deg_lon = R_EARTH_FT * np.cos(np.deg2rad(self.lat_ref)) * np.pi / 180.0

    def lla_to_xyz(self, lla) -> np.ndarray:
        lla = np.asarray(lla, dtype=np.float64)
        x = (lla[..., 1] - self.lon0) * self.ft_per_deg_lon
        y = (lla[..., 0] - self.lat0) * self.ft_per_deg_lat
        return np.stack([x, y, lla[..., 2]], axis=-1)

    def xyz_to_lla(self, xyz) -> np.ndarray:
        xyz = np.asarray(xyz, dtype=np.float64)
        lat = self.lat0 + xyz[..., 1] / self.ft_per_deg_lat
        lon = self.lon0 + xyz[..., 0] / self.ft_per_deg_lon
        return np.stack([lat, lon, xyz[..., 2]], axis=-1)

    @staticmethod
    def enu_to_ned(v):
        """Map-frame (east, north, up) vector -> (north, east, down), e.g. for ADSBSensor's vel_ned (which is in
        m/s: multiply by M_PER_FT first)."""
        v = np.asarray(v)
        return np.stack([v[..., 1], v[..., 0], -v[..., 2]], axis=-1)


class LLAGrid:
    """Surface-height grid H[lat_i, lon_j] (ft MSL; rows go north), cell centers lat_c / lon_c, in a shared MapFrame."""

    def __init__(self, lat_c: np.ndarray, lon_c: np.ndarray, H: np.ndarray, frame: MapFrame, name: str = "",
                 d_deg: float = GRID_DEG):
        """H in ft MSL; d_deg = grid spacing in degrees (same in lat and lon), e.g. arcsec / 3600."""
        assert H.shape == (lat_c.size, lon_c.size)
        self.lat_c, self.lon_c, self.H, self.frame, self.name = lat_c, lon_c, H, frame, name
        self.d_deg = d = float(d_deg)
        self.dx = d * frame.ft_per_deg_lon
        self.dy = d * frame.ft_per_deg_lat
        self.x_edges = (np.append(lon_c - d / 2, lon_c[-1] + d / 2) - frame.lon0) * frame.ft_per_deg_lon
        self.y_edges = (np.append(lat_c - d / 2, lat_c[-1] + d / 2) - frame.lat0) * frame.ft_per_deg_lat

    @property
    def arcsec(self) -> float:
        return self.d_deg * 3600.0

    @property
    def shape(self):
        return self.H.shape

    @classmethod
    def load(cls, path=DEFAULT_MAP, region: Optional[Region] = None, margin_ft: float = 0.0) -> "LLAGrid":
        """Load an M x N x 3 `lla_grid` (lat mesh, lon mesh, height). Axis order is detected from the data.

        Heights are returned in ft MSL. The file's height unit comes from its optional `height_units` variable
        ('m' or 'ft'); files without it (like the original NYC grid) are meters.
        The frame is always built from the full grid (origin = SW edge, lat_ref = center), so map coordinates
        do not depend on the crop. `region` crops to (lat_min, lat_max, lon_min, lon_max) plus `margin_ft`.
        """
        path = pathlib.Path(path)
        mat = sio.loadmat(str(path))
        g = mat["lla_grid"]
        units = str(np.asarray(mat.get("height_units", "m")).ravel()[0]).strip()
        if units not in ("m", "ft"):
            raise ValueError(f"unknown height_units {units!r} in {path.name}")
        lat, lon, h = g[..., 0], g[..., 1], g[..., 2]
        if units == "m":
            h = h / M_PER_FT  # 0 (water) stays exactly 0
        if np.ptp(lat, axis=0).max() == 0 and np.ptp(lon, axis=1).max() == 0:
            lat_c, lon_c, H = lat[0, :], lon[:, 0], h.T  # file is (lon, lat): the NYC grid
        elif np.ptp(lat, axis=1).max() == 0 and np.ptp(lon, axis=0).max() == 0:
            lat_c, lon_c, H = lat[:, 0], lon[0, :], h
        else:
            raise ValueError("lla_grid lat/lon channels are not a meshgrid")
        if lat_c[0] > lat_c[-1]:
            lat_c, H = lat_c[::-1], H[::-1, :]
        if lon_c[0] > lon_c[-1]:
            lon_c, H = lon_c[::-1], H[:, ::-1]
        d = float(np.diff(lat_c).mean())
        for v in (lat_c, lon_c):
            assert np.allclose(np.diff(v), d, atol=1e-9), "lat/lon spacing is not uniform and equal"
        assert np.isfinite(H).all()

        frame = MapFrame(lat0=lat_c[0] - d / 2, lon0=lon_c[0] - d / 2, lat_ref=0.5 * (lat_c[0] + lat_c[-1]))
        if region is not None:
            lat_min, lat_max, lon_min, lon_max = region
            mlat, mlon = margin_ft / frame.ft_per_deg_lat, margin_ft / frame.ft_per_deg_lon
            ii = np.flatnonzero((lat_c >= lat_min - mlat) & (lat_c <= lat_max + mlat))
            jj = np.flatnonzero((lon_c >= lon_min - mlon) & (lon_c <= lon_max + mlon))
            lat_c, lon_c, H = lat_c[ii], lon_c[jj], H[np.ix_(ii, jj)]
        return cls(np.ascontiguousarray(lat_c), np.ascontiguousarray(lon_c),
                   np.ascontiguousarray(H, dtype=np.float64), frame, name=path.stem, d_deg=d)

    def region_xyz(self, region: Optional[Region]) -> Tuple[np.ndarray, np.ndarray]:
        """(lo, hi) xy corners of a lat/lon region in the map frame; the whole grid if region is None."""
        if region is None:
            return np.array([self.x_edges[0], self.y_edges[0]]), np.array([self.x_edges[-1], self.y_edges[-1]])
        lat_min, lat_max, lon_min, lon_max = region
        lo = self.frame.lla_to_xyz([lat_min, lon_min, 0.0])[:2]
        hi = self.frame.lla_to_xyz([lat_max, lon_max, 0.0])[:2]
        return lo, hi

    def height_at_np(self, xy: np.ndarray) -> np.ndarray:
        """Surface height (numpy) of the cell under each xy (..., 2); 0 outside the grid."""
        xy = np.asarray(xy)
        j = np.floor((xy[..., 0] - self.x_edges[0]) / self.dx).astype(int)
        i = np.floor((xy[..., 1] - self.y_edges[0]) / self.dy).astype(int)
        inside = (i >= 0) & (i < self.H.shape[0]) & (j >= 0) & (j < self.H.shape[1])
        return np.where(inside, self.H[np.clip(i, 0, self.H.shape[0] - 1), np.clip(j, 0, self.H.shape[1] - 1)], 0.0)


class MapQuery:
    """Fixed-shape, jit/vmap-safe queries of the grid points around a position (map frame, ft).

    The map is held as constants (captured by jit), not as env state, since rollouts store env state every step.
    """

    def __init__(self, grid: LLAGrid, box_side: float):
        self.half = 0.5 * float(box_side)
        self.dx, self.dy = float(grid.dx), float(grid.dy)
        self.half_diag = 0.5 * float(np.hypot(grid.dx, grid.dy))
        self.x0, self.y0 = float(grid.x_edges[0]), float(grid.y_edges[0])
        self.n_lat, self.n_lon = grid.H.shape
        # a center within +-half of the agent is at most round(half / d) cells from the agent's cell
        self.w_lat = int(np.ceil(self.half / self.dy))
        self.w_lon = int(np.ceil(self.half / self.dx))
        self.win = (2 * self.w_lat + 1, 2 * self.w_lon + 1)
        self.n_pts = self.win[0] * self.win[1]
        H_pad = np.pad(grid.H, ((self.w_lat, self.w_lat), (self.w_lon, self.w_lon)))
        self.H_pad = jnp.asarray(H_pad, dtype=jnp.float32)
        self._di = jnp.arange(-self.w_lat, self.w_lat + 1, dtype=jnp.int32)
        self._dj = jnp.arange(-self.w_lon, self.w_lon + 1, dtype=jnp.int32)

    def _cell(self, pos) -> Tuple[jnp.ndarray, jnp.ndarray]:
        i = jnp.floor((pos[1] - self.y0) / self.dy).astype(jnp.int32)
        j = jnp.floor((pos[0] - self.x0) / self.dx).astype(jnp.int32)
        return i, j

    def box_points(self, pos) -> Tuple[jnp.ndarray, jnp.ndarray]:
        """Grid points around pos (3,): points (n_pts, 3) = [x_center, y_center, h], valid (n_pts,) = inside the
        square |x - px| <= half and |y - py| <= half. The window is fixed-size; points outside the square are masked."""
        i, j = self._cell(pos)
        # dynamic_slice start (i, j) in padded coords = cells i - w .. i + w; clip so far-away agents stay in bounds
        i = jnp.clip(i, 0, self.n_lat - 1)
        j = jnp.clip(j, 0, self.n_lon - 1)
        h = lax.dynamic_slice(self.H_pad, (i, j), self.win)
        yc = self.y0 + ((i + self._di).astype(jnp.float32) + 0.5) * self.dy
        xc = self.x0 + ((j + self._dj).astype(jnp.float32) + 0.5) * self.dx
        X, Y = jnp.broadcast_arrays(xc[None, :], yc[:, None])
        pts = jnp.stack([X, Y, h], axis=-1).reshape(-1, 3)
        valid = ((jnp.abs(X - pos[0]) <= self.half) & (jnp.abs(Y - pos[1]) <= self.half)).reshape(-1)
        return pts, valid

    def height_at(self, pos) -> jnp.ndarray:
        """Surface height under pos (uses x, y); 0 outside the grid."""
        i, j = self._cell(pos)
        inside = (i >= 0) & (i < self.n_lat) & (j >= 0) & (j < self.n_lon)
        h = self.H_pad[jnp.clip(i, 0, self.n_lat - 1) + self.w_lat, jnp.clip(j, 0, self.n_lon - 1) + self.w_lon]
        return jnp.where(inside, h, 0.0)


def cylinder_margin(pos, pts, valid, r_h: float, v: float) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Separation of pos (3,) from grid points (m, 3) with a cylinder around each point.

    Per point s = max(d_h - r_h, (z - h) - v): positive = outside that point's cylinder (far enough horizontally OR
    high enough above it), negative = inside. Returns (min s over valid points, index of that point); 1e6 if none.
    """
    d_h = jnp.sqrt(jnp.sum((pos[None, :2] - pts[:, :2]) ** 2, axis=-1))
    s = jnp.maximum(d_h - r_h, (pos[2] - pts[:, 2]) - v)
    s = jnp.where(valid, s, 1e6)
    k = jnp.argmin(s)
    return s[k], k

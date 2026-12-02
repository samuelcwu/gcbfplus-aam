"""Procedural city generator for AAM / GCBF training maps: random surface-height grids at any arcsecond resolution.

    grid = generate_city(0)                                         # LLAGrid, 20,000 ft square at 3", like the NYC map
    grid, info = generate_city(3, CityParams(arcsec=1.0), return_info=True)
    env = AAMTerrain(num_agents=8, grid=grid)                       # agents spawn anywhere in the city

All in feet. Works directly on the output cells (one obstacle-top height per cell, ft MSL). Five layers, each with a
toggle:
  1. hills / cliffs   smooth ground relief, plus an optional escarpment
  2. water            meandering river and/or coast, exactly 0 ft
  3. highways         gently curving open corridors at ground height (they follow the terrain)
  4. parks            rounded open patches at ground height
  5. buildings        blocks of 1-3 x 1-2 cells; heights from a downtown density field, plus a tower tail
Terrain, water, highways, parks and downtown cores are continuous functions of map-frame feet, so they are the same
at any arcsec; only the building blocks are drawn on the cells. One random stream per layer: toggling a layer never
moves another. (The earlier street/lot-level generator, in meters, is in scratch/archive/city_gen_detailed.py.)
"""
import dataclasses
import time
from typing import Optional, Tuple

import numpy as np
from scipy import ndimage

from .lla_map import R_EARTH_FT, LLAGrid, MapFrame

TOWER_MIN, TOWER_ALPHA = 500.0, 2.5  # Pareto tail of tower heights (ft, exponent)


@dataclasses.dataclass
class CityParams:
    """All lengths and heights in ft."""
    # output grid
    size_ft: Tuple[float, float] = (20000.0, 20000.0)  # (east-west, north-south), ~3.3 NM square
    arcsec: float = 3.0
    center: Tuple[float, float] = (40.70, -74.00)  # (lat, lon): sets the frame and the cell aspect
    # layer toggles
    hills: bool = True
    water: bool = True
    highways: bool = True
    parks: bool = True
    buildings: bool = True
    # 1. hills / cliffs
    hill_amp: Tuple[float, float] = (15.0, 130.0)
    p_cliff: float = 0.4
    cliff_height: Tuple[float, float] = (130.0, 400.0)
    # 2. water
    p_river: float = 0.7
    river_width: Tuple[float, float] = (1000.0, 4000.0)
    p_coast: float = 0.3
    coast_depth: Tuple[float, float] = (0.08, 0.25)  # fraction of the map taken by sea
    # 3. highways
    n_highways: Tuple[int, int] = (1, 3)
    highway_width: Tuple[float, float] = (200.0, 400.0)
    # 4. parks
    park_share: float = 0.08  # target fraction of land
    # 5. buildings
    n_cores: Tuple[int, int] = (1, 3)
    core_radius: Tuple[float, float] = (1600.0, 4600.0)
    median_low: float = 25.0  # median building height at density 0
    median_gain: float = 300.0  # + gain * density^2
    sigma: float = 0.5  # lognormal spread of block heights
    p_tower: float = 0.35  # tower-block probability at density 1 (scales as density^3)
    max_height: float = 1500.0


def _noise_field(rng, Lx, Ly, scale):
    """Smooth zero-mean noise with features ~scale (ft) as a function f(X, Y) of map-frame feet (a filtered random
    lattice sized by the map, not the raster, sampled bilinearly), so it is the same at any resolution."""
    c = scale / 3.0
    lat = ndimage.gaussian_filter(rng.standard_normal((int(np.ceil(Ly / c)) + 5, int(np.ceil(Lx / c)) + 5)), 1.0)
    lat = (lat - lat.mean()) / (lat.std() + 1e-9)

    def f(X, Y):
        X, Y = np.broadcast_arrays(np.asarray(X, float), np.asarray(Y, float))  # also works for single points
        out = ndimage.map_coordinates(lat, [Y.ravel() / c + 2.0, X.ravel() / c + 2.0], order=1, mode="nearest")
        return out.reshape(X.shape)
    return f


def _band(rng, Lx, Ly, width, meander):
    """A random band (river or highway) crossing the map at a random angle: its centerline is a smoothed random walk
    across the map and its width varies smoothly. Returns f(X, Y) = distance outside the band (ft; < 0 inside)."""
    th = rng.uniform(0, np.pi)
    walk, mid, wid = np.cumsum(rng.normal(0, meander, 8)), rng.uniform(0.3, 0.7), rng.uniform(*width, 8)
    cx, cy = np.array([0, Lx, 0, Lx]), np.array([0, 0, Ly, Ly])
    a_c, l_c = cx * np.cos(th) + cy * np.sin(th), -cx * np.sin(th) + cy * np.cos(th)  # map corners in band axes
    L_lat = l_c.max() - l_c.min()
    s_ctrl = np.linspace(a_c.min() - 0.1 * np.ptp(a_c), a_c.max() + 0.1 * np.ptp(a_c), 8)
    off = l_c.min() + mid * L_lat + (walk - walk.mean()) * L_lat
    for _ in range(3):
        off[1:-1] = 0.25 * off[:-2] + 0.5 * off[1:-1] + 0.25 * off[2:]
        wid[1:-1] = 0.25 * wid[:-2] + 0.5 * wid[1:-1] + 0.25 * wid[2:]
    ss = np.linspace(s_ctrl[0], s_ctrl[-1], 200)
    off_f = ndimage.gaussian_filter1d(np.interp(ss, s_ctrl, off), 6, mode="nearest")
    wid_f = ndimage.gaussian_filter1d(np.interp(ss, s_ctrl, wid), 6, mode="nearest")
    slope_f = np.gradient(off_f, ss)

    def f(X, Y):
        along, lateral = X * np.cos(th) + Y * np.sin(th), -X * np.sin(th) + Y * np.cos(th)
        centre, slope = np.interp(along, ss, off_f), np.interp(along, ss, slope_f)
        return np.abs(lateral - centre) * np.cos(np.arctan(slope)) - 0.5 * np.interp(along, ss, wid_f)
    return f


def _coast(rng, Lx, Ly, depth):
    """Sea along one random edge with a wavy shoreline. Returns f(X, Y) = distance inland of the shore (< 0 = sea)."""
    edge, dep, shore_n = int(rng.integers(4)), rng.uniform(*depth), _noise_field(rng, max(Lx, Ly), 1.0, 5000.0)
    L_dep = Lx if edge < 2 else Ly

    def f(X, Y):
        along, dist = [(Y, X), (Y, Lx - X), (X, Y), (X, Ly - Y)][edge]
        return dist - (dep * L_dep + 0.05 * L_dep * shore_n(along, 0.0 * along + 0.5))
    return f


def _geometry(p: CityParams):
    d = p.arcsec / 3600.0
    lat_c0, lon_c0 = p.center
    ft_lat = R_EARTH_FT * np.pi / 180.0
    ft_lon = ft_lat * np.cos(np.deg2rad(lat_c0))
    n_lon = max(2, int(round(p.size_ft[0] / (d * ft_lon))))
    n_lat = max(2, int(round(p.size_ft[1] / (d * ft_lat))))
    lat0, lon0 = lat_c0 - n_lat * d / 2, lon_c0 - n_lon * d / 2
    frame = MapFrame(lat0=lat0, lon0=lon0, lat_ref=lat_c0)
    lat_c, lon_c = lat0 + (np.arange(n_lat) + 0.5) * d, lon0 + (np.arange(n_lon) + 0.5) * d
    X = ((np.arange(n_lon) + 0.5) * d * frame.ft_per_deg_lon)[None, :]  # cell centers, map-frame ft
    Y = ((np.arange(n_lat) + 0.5) * d * frame.ft_per_deg_lat)[:, None]
    return frame, lat_c, lon_c, d, X, Y


def generate_city(seed: int, params: Optional[CityParams] = None, return_info: bool = False):
    """Generate a random city as an LLAGrid (heights ft MSL per cell). With return_info, also return its layers."""
    p = params or CityParams()
    t0 = time.time()
    frame, lat_c, lon_c, d, X, Y = _geometry(p)
    Lx, Ly = p.size_ft
    shape = np.broadcast(X, Y).shape
    rng_hill, rng_water, rng_road, rng_park, rng_core, rng_block = (np.random.default_rng([seed, k]) for k in range(6))

    # 1. hills / cliffs
    hill = [(_noise_field(rng_hill, Lx, Ly, s), w) for s, w in ((6500.0, 1.0), (2600.0, 0.5), (1000.0, 0.25),
                                                                 (400.0, 0.12))]
    amp, cliff_on = rng_hill.uniform(*p.hill_amp), rng_hill.uniform() < p.p_cliff
    th, x0, y0, ch = rng_hill.uniform(0, 2 * np.pi), rng_hill.uniform(0.2, 0.8) * Lx, \
        rng_hill.uniform(0.2, 0.8) * Ly, rng_hill.uniform(*p.cliff_height)
    ground = np.full(shape, 6.0)
    if p.hills:
        ground = ground + amp * np.clip((sum(w * f(X, Y) for f, w in hill) + 2.5) / 5.0, 0.0, 1.0)
        if cliff_on:
            sd = (X - x0) * np.cos(th) + (Y - y0) * np.sin(th)
            ground = ground + ch * (1.0 / (1.0 + np.exp(-np.clip(sd / 33.0, -50, 50)))) \
                * (1.0 - 0.5 * np.clip(sd / 6500.0, 0, 1))

    # 2. water: river and/or coast; banks slope down to the shore
    river, coast = _band(rng_water, Lx, Ly, p.river_width, 0.12), _coast(rng_water, Lx, Ly, p.coast_depth)
    river_on, coast_on = rng_water.uniform() < p.p_river, rng_water.uniform() < p.p_coast

    def water_dist(Xq, Yq):
        dist = np.full(np.broadcast(Xq, Yq).shape, np.inf)
        if p.water and river_on:
            dist = np.minimum(dist, river(Xq, Yq))
        if p.water and coast_on:
            dist = np.minimum(dist, coast(Xq, Yq))
        return dist

    d_w = water_dist(X, Y)
    water = d_w < 0
    if water.any():
        ground = np.minimum(ground, 3.0 + 0.08 * np.maximum(d_w, 0.0))

    # 3. highways: open corridors at ground height, following the terrain
    roads = [_band(rng_road, Lx, Ly, p.highway_width, 0.04) for _ in range(p.n_highways[1])]
    n_roads = int(rng_road.integers(p.n_highways[0], p.n_highways[1] + 1))
    highway = np.zeros(shape, bool)
    if p.highways:
        for f in roads[:n_roads]:
            highway |= f(X, Y) < 0
    highway &= ~water

    # 4. parks: rounded patches on land, added until park_share of the land (measured on a fixed 160 ft lattice, so
    #    the same parks are chosen at any resolution)
    cand = rng_park.uniform(0, 1, (200, 2)) * [Lx, Ly]
    rad, edge_n = rng_park.uniform(250.0, 1000.0, 200), _noise_field(rng_park, Lx, Ly, 1000.0)
    park = np.zeros(shape, bool)
    if p.parks:
        Xr, Yr = np.meshgrid(np.arange(80.0, Lx, 160.0), np.arange(80.0, Ly, 160.0))
        land_r = water_dist(Xr, Yr) >= 0
        park_r, chosen = np.zeros_like(land_r), []
        for k in range(len(cand)):
            if not land_r.any() or park_r[land_r].mean() >= p.park_share:
                break
            if water_dist(cand[k, 0], cand[k, 1]) < 0:
                continue
            chosen.append(k)
            park_r |= np.hypot(Xr - cand[k, 0], Yr - cand[k, 1]) < rad[k] * (1 + 0.3 * edge_n(Xr, Yr))
        for k in chosen:
            park |= np.hypot(X - cand[k, 0], Y - cand[k, 1]) < rad[k] * (1 + 0.3 * edge_n(X, Y))
    park &= ~water

    # 5. buildings: density from downtown cores; cells grouped into brick-like blocks sharing one height
    n_cores = int(rng_core.integers(p.n_cores[0], p.n_cores[1] + 1))
    core_xy = rng_core.uniform(0, 1, (64, 2)) * [Lx, Ly]
    core_r, core_w = rng_core.uniform(*p.core_radius, 64), rng_core.uniform(0.6, 1.0, 64)
    dens_n = _noise_field(rng_core, Lx, Ly, 5000.0)
    n01 = np.clip((dens_n(X, Y) + 2.5) / 5.0, 0.0, 1.0)
    rho = 0.15 * n01
    on_land = np.flatnonzero(water_dist(core_xy[:, 0], core_xy[:, 1]) > 1000.0)[:n_cores]
    for k in on_land:
        bump = core_w[k] * np.exp(-((X - core_xy[k, 0]) ** 2 + (Y - core_xy[k, 1]) ** 2) / (2 * core_r[k] ** 2))
        rho = np.maximum(rho, bump + 0.15 * n01)
    rho = np.clip(rho, 0.0, 1.0)
    cores = [(core_xy[k, 0], core_xy[k, 1], core_r[k]) for k in on_land]

    n_lat, n_lon = shape
    band_of_row = np.repeat(np.arange(n_lat), rng_block.integers(1, 3, n_lat))[:n_lat]  # bands 1-2 rows tall
    block = np.zeros(shape, np.int64)
    for b in range(band_of_row.max() + 1):
        runs = np.repeat(np.arange(n_lon + 3), rng_block.integers(1, 4, n_lon + 3))  # runs 1-3 cells long
        block[band_of_row == b, :] = b * (n_lon + 3) + runs[int(rng_block.integers(0, 3)):][:n_lon]
    _, inv = np.unique(block, return_inverse=True)
    inv = inv.reshape(shape)
    rho_b = np.bincount(inv.ravel(), rho.ravel()) / np.bincount(inv.ravel())
    nb = rho_b.size
    u_build, z, u_tower = rng_block.uniform(size=nb), rng_block.standard_normal(nb), rng_block.uniform(size=nb)
    u_par = np.maximum(rng_block.uniform(size=nb), 1e-12)
    h_b = (p.median_low + p.median_gain * rho_b ** 2) * np.exp(p.sigma * z)
    h_b = np.where(u_tower < p.p_tower * rho_b ** 3, np.maximum(h_b, TOWER_MIN * u_par ** (-1.0 / TOWER_ALPHA)), h_b)
    h_b = np.clip(h_b, 10.0, p.max_height)
    building = (u_build < 0.5 + 0.45 * rho_b)[inv] & ~water & ~highway & ~park
    if not p.buildings:
        building[:] = False

    H = ground + np.where(building, h_b[inv], 0.0)
    H[water] = 0.0
    grid = LLAGrid(lat_c, lon_c, np.ascontiguousarray(H, dtype=np.float64), frame,
                   name=f"city_seed{seed}_{p.arcsec:g}as", d_deg=d)
    if not return_info:
        return grid
    info = dict(ground=ground, water=water, highway=highway, park=park, building=building, density=rho,
                cores=cores, seconds=time.time() - t0)
    return grid, info

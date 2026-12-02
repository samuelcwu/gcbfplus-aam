"""3D viewer for AAMTerrain: stepped city mesh, chase camera, ingested map grid points (PyVista), top-down overview.

    log = FlightLog.from_states(env, T_agent, T_goal)        # (T, n, state_dim) arrays from a rollout
    render_chase_video(env, log, "out.mp4", speedup=10)      # offscreen mp4, third-person view of agent `own`
    show_interactive(env, log)                               # window with a time slider ('c' toggles chase camera)
    plot_overview_png(env, "overview.png", routes_lla=[...])
"""
import pathlib
from dataclasses import dataclass
from typing import Optional, Sequence

import jax
import jax.numpy as jnp
import matplotlib
import matplotlib.colors as mcolors
import numpy as np

from .lla_map import FT_PER_NM, G_FT, KT_PER_FTPS

# units: map frame in ft (speeds ft/s); the HUD shows ft, kt and NM
WATER = "#23395d"
SKY_BOTTOM, SKY_TOP = "#cfe3f3", "#7fb0dc"
OWN_COLOR, TRAFFIC_COLOR, HIT_COLOR, PT_COLOR = "#f2f2f2", "#ffb000", "#e0002a", "#ff2d55"
CITY_CMAP = mcolors.ListedColormap(matplotlib.colormaps["turbo"](np.linspace(0.12, 1.0, 256)), name="turbo_cut")
CITY_CLIM = (1.5, 1000.0)  # ft MSL; below 1.5 ft (sea level) is drawn as water


# ---------------------------------------------------------------------------- data
@dataclass
class FlightLog:
    dt: float
    pos: np.ndarray  # (T, n, 3) map frame
    vel: np.ndarray  # (T, n, 3) finite-difference velocity (works for any dynamics)
    goal: np.ndarray  # (T, n, 3)
    own: int
    own_pts: np.ndarray  # (T, W, 3) grid points in agent `own`'s box (cell center at its height)
    own_valid: np.ndarray  # (T, W) inside the box
    own_hot: np.ndarray  # (T, W) points whose unsafe-level cylinder (buffers x1.5) contains agent `own`
    own_bind: np.ndarray  # (T, 2) agent `own` vs its binding grid point: [horizontal distance, height above it]
    margin: np.ndarray  # (T, n) map margin at the collision level (< 0 = inside a grid point's cylinder)
    separation: np.ndarray  # (T, n) distance to the nearest other agent
    collide: np.ndarray  # (T, n)
    lla: np.ndarray  # (T, n, 3)
    agl: np.ndarray  # (T, n) altitude above the surface cell below

    @property
    def T(self) -> int:
        return self.pos.shape[0]

    @classmethod
    def from_states(cls, env, T_agent, T_goal, own: int = 0) -> "FlightLog":
        T_agent, T_goal = jnp.asarray(T_agent), jnp.asarray(T_goal)
        pos = np.asarray(env.pos(T_agent), dtype=np.float64)
        goal = np.asarray(env.pos(T_goal), dtype=np.float64)
        pos32 = jnp.asarray(pos, dtype=jnp.float32)
        pts, valid = jax.jit(jax.vmap(env.query.box_points))(pos32[:, own])
        pts, valid = np.asarray(pts, dtype=np.float32), np.asarray(valid)
        margin = np.asarray(jax.jit(jax.vmap(lambda P: env.map_margin(P, 1.0)))(pos32))
        p_own = pos[:, own].astype(np.float32)
        d_h = np.linalg.norm(p_own[:, None, :2] - pts[..., :2], axis=-1)
        d_v = p_own[:, None, 2] - pts[..., 2]
        (r1, v1), (ru, vu) = env.cylinder(1.0), env.cylinder(1.5)
        kb = np.where(valid, np.maximum(d_h - r1, d_v - v1), np.inf).argmin(axis=1)
        ar = np.arange(pos.shape[0])
        d = np.linalg.norm(pos[:, :, None, :] - pos[:, None, :, :], axis=-1) + np.eye(pos.shape[1]) * 1e9
        sep = d.min(axis=-1)
        r = env.params["agent_radius"]
        vel = np.gradient(pos, env.dt, axis=0) if pos.shape[0] > 1 else np.zeros_like(pos)
        return cls(dt=env.dt, pos=pos, vel=vel, goal=goal, own=own, own_pts=pts, own_valid=valid,
                   own_hot=valid & (d_h < ru) & (d_v < vu), own_bind=np.stack([d_h[ar, kb], d_v[ar, kb]], -1),
                   margin=margin, separation=sep, collide=(margin < 0) | (sep < 2 * r),
                   lla=env.frame.xyz_to_lla(pos), agl=pos[..., 2] - env.grid.height_at_np(pos[..., :2]))


def _ema_heading(vel: np.ndarray, dt: float, tau: float) -> np.ndarray:
    """Exponentially smoothed unit horizontal heading (T, 2) from velocity (T, 3)."""
    h = vel[:, :2] / np.maximum(np.linalg.norm(vel[:, :2], axis=-1, keepdims=True), 1e-6)
    alpha = min(1.0, dt / tau)
    out = np.empty_like(h)
    out[0] = h[0] if np.linalg.norm(h[0]) > 0 else np.array([0.0, 1.0])
    for k in range(1, h.shape[0]):
        m = (1 - alpha) * out[k - 1] + alpha * h[k]
        n = np.linalg.norm(m)
        out[k] = m / n if n > 1e-9 else out[k - 1]
    return out


# ---------------------------------------------------------------------------- meshes
def build_city_mesh(grid, region=None):
    """Stepped surface: one top quad per cell + vertical walls where neighbors differ (+ outer border walls).

    Matches the column collision model exactly (the look of MATLAB's bar3). Cell data 'height' = column top
    (walls take the taller neighbor's height so they share its color).
    """
    import pyvista as pv

    H, xe, ye = grid.H, grid.x_edges, grid.y_edges
    if region is not None:
        lat_min, lat_max, lon_min, lon_max = region
        ii = np.flatnonzero((grid.lat_c >= lat_min) & (grid.lat_c <= lat_max))
        jj = np.flatnonzero((grid.lon_c >= lon_min) & (grid.lon_c <= lon_max))
        H, xe, ye = H[np.ix_(ii, jj)], xe[jj[0]:jj[-1] + 2], ye[ii[0]:ii[-1] + 2]
    n_lat, n_lon = H.shape
    quads, scal = [], []

    # tops
    X0, Y0 = np.meshgrid(xe[:-1], ye[:-1])
    X1, Y1 = np.meshgrid(xe[1:], ye[1:])
    quads.append(np.stack([np.stack([X0, Y0, H], -1), np.stack([X1, Y0, H], -1),
                           np.stack([X1, Y1, H], -1), np.stack([X0, Y1, H], -1)], -2).reshape(-1, 4, 3))
    scal.append(H.ravel())

    def walls_x(x, ya, yb, ha, hb):  # wall in the plane x = const
        lo, hi = np.minimum(ha, hb), np.maximum(ha, hb)
        m = hi > lo
        x, ya, yb, lo, hi = (np.broadcast_to(v, m.shape)[m] for v in (x, ya, yb, lo, hi))
        q = np.stack([np.stack([x, ya, lo], -1), np.stack([x, yb, lo], -1),
                      np.stack([x, yb, hi], -1), np.stack([x, ya, hi], -1)], -2)
        return q, hi

    def walls_y(y, xa, xb, ha, hb):  # wall in the plane y = const
        lo, hi = np.minimum(ha, hb), np.maximum(ha, hb)
        m = hi > lo
        y, xa, xb, lo, hi = (np.broadcast_to(v, m.shape)[m] for v in (y, xa, xb, lo, hi))
        q = np.stack([np.stack([xa, y, lo], -1), np.stack([xb, y, lo], -1),
                      np.stack([xb, y, hi], -1), np.stack([xa, y, hi], -1)], -2)
        return q, hi

    Z = np.zeros((n_lat, 1))
    Hx = np.concatenate([Z, H, Z], axis=1)  # pad E-W with ground at 0 for the border walls
    q, s = walls_x(xe[None, :], ye[:-1, None], ye[1:, None], Hx[:, :-1], Hx[:, 1:])
    quads.append(q), scal.append(s)
    Zy = np.zeros((1, n_lon))
    Hy = np.concatenate([Zy, H, Zy], axis=0)
    q, s = walls_y(ye[:, None], xe[None, :-1], xe[None, 1:], Hy[:-1, :], Hy[1:, :])
    quads.append(q), scal.append(s)

    quads = np.concatenate(quads, axis=0)
    n_q = quads.shape[0]
    faces = np.hstack([np.full((n_q, 1), 4), np.arange(4 * n_q).reshape(n_q, 4)]).ravel()
    mesh = pv.PolyData(quads.reshape(-1, 3), faces)
    mesh.cell_data["height"] = np.concatenate(scal)
    return mesh


def aircraft_mesh(span: float):
    """Simple fixed-wing glyph in body axes (x forward, y left, z up), centered at the origin."""
    import pyvista as pv

    s = span
    parts = [
        pv.Cylinder(center=(0, 0, 0), direction=(1, 0, 0), radius=0.07 * s, height=0.85 * s, resolution=20),
        pv.Cone(center=(0.5 * s, 0, 0), direction=(1, 0, 0), height=0.16 * s, radius=0.07 * s, resolution=20),
        pv.Box(bounds=(-0.1 * s, 0.1 * s, -0.5 * s, 0.5 * s, -0.012 * s, 0.012 * s)),
        pv.Box(bounds=(-0.44 * s, -0.32 * s, -0.18 * s, 0.18 * s, -0.01 * s, 0.01 * s)),
        pv.Box(bounds=(-0.44 * s, -0.32 * s, -0.01 * s, 0.01 * s, 0.0, 0.2 * s)),
    ]
    return pv.merge([p.triangulate() for p in parts])


def bank_angle(vel: np.ndarray, dt: float) -> np.ndarray:
    """Coordinated-turn bank angle (rad, + = right wing down) implied by a trajectory: atan(a_right / g), where
    a_right is the horizontal acceleration to the right of the velocity (finite differences of vel (T, n, 3))."""
    acc = np.gradient(vel, dt, axis=0) if vel.shape[0] > 1 else np.zeros_like(vel)
    vh = np.maximum(np.linalg.norm(vel[..., :2], axis=-1), 1e-3)
    a_right = (vel[..., 1] * acc[..., 0] - vel[..., 0] * acc[..., 1]) / vh
    return np.clip(np.arctan(a_right / G_FT), -np.deg2rad(60), np.deg2rad(60))


def pose_matrix(p: np.ndarray, v: np.ndarray, bank: float = 0.0) -> np.ndarray:
    """4x4 body-to-world transform: yaw from horizontal velocity, pitch from climb rate, roll = bank (+ = right)."""
    vh = np.hypot(v[0], v[1])
    yaw = np.arctan2(v[1], v[0]) if vh > 1e-3 else 0.0
    pitch = np.arctan2(v[2], max(vh, 1e-3))
    cy, sy, cp, sp = np.cos(yaw), np.sin(yaw), np.cos(pitch), np.sin(pitch)
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    Ry = np.array([[cp, 0, -sp], [0, 1, 0], [sp, 0, cp]])  # rotates +x up by `pitch`
    cb, sb = np.cos(bank), np.sin(bank)
    Rx = np.array([[1, 0, 0], [0, cb, -sb], [0, sb, cb]])  # + bank raises the left wing (+y)
    M = np.eye(4)
    M[:3, :3] = Rz @ Ry @ Rx
    M[:3, 3] = p
    return M


# ---------------------------------------------------------------------------- scene
class ChaseScene:
    """All actors for one FlightLog; update(k) moves them to step k, chase(k) places the third-person camera."""

    def __init__(self, plotter, env, log: FlightLog, region=None, glyph_scale: float = 1.5, trail_s: float = 60.0,
                 show_sense: bool = False, clim=CITY_CLIM, cam_back: float = 800.0, cam_up: float = 260.0,
                 cam_ahead: float = 650.0, view_angle: float = 60.0):
        import pyvista as pv

        self.pl, self.env, self.log = plotter, env, log
        self.n = log.pos.shape[1]
        self.cam = (cam_back, cam_up, cam_ahead, view_angle)
        self.cam_heading = _ema_heading(log.vel[:, log.own], log.dt, tau=2.0)
        self.glyph_vel = np.stack([np.concatenate([_ema_heading(log.vel[:, a], log.dt, tau=0.5),
                                                   np.zeros((log.T, 1))], -1) for a in range(self.n)], 1)
        self.glyph_vel[..., 2] = log.vel[..., 2] / np.maximum(np.linalg.norm(log.vel[..., :2], axis=-1), 1e-3)
        self.bank = bank_angle(log.vel, log.dt)  # (T, n): the glyph banks into turns

        plotter.set_background(SKY_BOTTOM, top=SKY_TOP)
        plotter.add_mesh(build_city_mesh(env.grid, region), scalars="height", cmap=CITY_CMAP, clim=clim,
                         below_color=WATER, show_scalar_bar=False, preference="cell")

        span = 2 * env.params["agent_radius"] * glyph_scale
        base = aircraft_mesh(span)
        self.planes = []
        for a in range(self.n):
            color = OWN_COLOR if a == log.own else TRAFFIC_COLOR
            self.planes.append(plotter.add_mesh(base.copy(), color=color, smooth_shading=True))
        self.others = [a for a in range(self.n) if a != log.own]
        if self.others:
            self.markers = pv.PolyData(log.pos[0, self.others])
            plotter.add_mesh(self.markers, color=TRAFFIC_COLOR, point_size=10, render_points_as_spheres=True)

        self.trail_len = max(2, int(trail_s / log.dt))
        self.trails = []
        for a in range(self.n):
            tr = pv.lines_from_points(np.repeat(log.pos[0, a][None], self.trail_len, axis=0))
            color = OWN_COLOR if a == log.own else TRAFFIC_COLOR
            plotter.add_mesh(tr, color=color, line_width=2, opacity=0.8)
            self.trails.append(tr)

        # the grid points the ownship is currently ingesting (red dots)
        self.pts = pv.PolyData(log.own_pts[0].astype(np.float64))
        plotter.add_mesh(self.pts, color=PT_COLOR, point_size=7, render_points_as_spheres=True)

        self.sense = None
        if show_sense:
            sph = pv.Sphere(radius=env.params["comm_radius"], theta_resolution=24, phi_resolution=12)
            self.sense = plotter.add_mesh(sph, style="wireframe", color="#ffffff", opacity=0.15)

    def update(self, k: int):
        log, own = self.log, self.log.own
        for a in range(self.n):
            self.planes[a].user_matrix = pose_matrix(log.pos[k, a], self.glyph_vel[k, a], self.bank[k, a])
            hit = log.collide[k, a]
            self.planes[a].prop.color = HIT_COLOR if hit else (OWN_COLOR if a == own else TRAFFIC_COLOR)
            lo = max(0, k - self.trail_len + 1)
            seg = log.pos[lo:k + 1, a]
            seg = np.concatenate([np.repeat(seg[:1], self.trail_len - seg.shape[0], axis=0), seg], axis=0)
            self.trails[a].points = seg
        if self.others:
            self.markers.points = log.pos[k, self.others]

        p = log.pos[k, own]
        v = log.own_valid[k]
        # fixed-size window: slots outside the box are parked inside the aircraft, where they are hidden
        self.pts.points = np.where(v[:, None], log.own_pts[k].astype(np.float64), p[None, :])
        if self.sense is not None:
            M = np.eye(4)
            M[:3, 3] = p
            self.sense.user_matrix = M

        lat, lon, alt = log.lla[k, own]
        vel = log.vel[k, own]
        hdg = np.degrees(np.arctan2(vel[0], vel[1])) % 360
        traffic = f"{log.separation[k, own] / FT_PER_NM:5.2f} NM" if self.others else "  none"
        hud = (f"t {k * log.dt:7.1f} s   agent {own}{'   COLLISION' if log.collide[k, own] else ''}\n"
               f"lat {lat:9.5f}   lon {lon:10.5f}\n"
               f"alt {alt:6.0f} ft MSL   {log.agl[k, own]:6.0f} ft above surface\n"
               f"map margin {log.margin[k, own]:6.0f} ft   nearest-binding grid pt {log.own_bind[k, 0]:5.0f} ft away, "
               f"{log.own_bind[k, 1]:+6.0f} ft above it   grid pts {int(v.sum())}\n"
               f"speed {np.linalg.norm(vel) * KT_PER_FTPS:5.1f} kt   hdg {hdg:5.1f} deg   "
               f"bank {np.degrees(self.bank[k, own]):+5.1f} deg   nearest traffic {traffic}")
        # render=False: rendering here would draw this step from the previous camera, and a screenshot taken after
        # chase() would grab that stale image (chase() renders once the camera is in place)
        self.pl.add_text(hud, position="upper_left", font_size=11, color="black", name="hud", font="courier",
                         render=False)

    def chase(self, k: int):
        back, up, ahead, view_angle = self.cam
        p = self.log.pos[k, self.log.own]
        h = np.array([*self.cam_heading[k], 0.0])
        cam = self.pl.camera
        cam.position = tuple(p - back * h + np.array([0.0, 0.0, up]))
        cam.focal_point = tuple(p + ahead * h)
        cam.up = (0.0, 0.0, 1.0)
        cam.view_angle = view_angle
        self.pl.renderer.ResetCameraClippingRange()
        self.pl.render()


# ---------------------------------------------------------------------------- outputs
def render_chase_video(env, log: FlightLog, path, fps: int = 30, speedup: float = 10.0, k_end: Optional[int] = None,
                       window_size=(1280, 720), still_steps: Sequence[int] = (), verbose: bool = True, **scene_kw):
    """Offscreen mp4 of the chase view. One frame every round(speedup / (fps dt)) steps."""
    import time

    import pyvista as pv

    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    stride = max(1, int(round(speedup / (fps * log.dt))))
    frames = list(range(0, k_end or log.T, stride))
    still_steps = sorted(still_steps)
    pl = pv.Plotter(off_screen=True, window_size=list(window_size))
    scene = ChaseScene(pl, env, log, **scene_kw)
    pl.open_movie(str(path), framerate=fps, quality=8)
    t0 = time.time()
    for c, k in enumerate(frames):
        scene.update(k)
        scene.chase(k)
        pl.write_frame()
        while still_steps and still_steps[0] < k + stride:
            s = still_steps.pop(0)
            pl.screenshot(str(path.with_name(f"{path.stem}_step{s:05d}.png")))
        if verbose and (c % max(1, len(frames) // 10) == 0 or c == len(frames) - 1):
            print(f"  frame {c + 1}/{len(frames)} (step {k}), {time.time() - t0:.0f} s", flush=True)
    pl.close()
    if verbose:
        print(f"saved {path} ({len(frames)} frames at {fps} fps, {speedup:g}x real time)")
    return path


def show_interactive(env, log: FlightLog, chase: bool = True, window_size=(1400, 850), **scene_kw):
    """Window with a time slider. 'c' toggles the chase camera (off = free orbit with the mouse)."""
    import pyvista as pv

    pl = pv.Plotter(window_size=list(window_size))
    scene = ChaseScene(pl, env, log, **scene_kw)
    state = {"chase": chase, "k": 0}

    def on_slider(value):
        state["k"] = int(value)
        scene.update(state["k"])
        if state["chase"]:
            scene.chase(state["k"])  # renders
        else:
            pl.render()

    def toggle():
        state["chase"] = not state["chase"]
        on_slider(state["k"])

    pl.add_slider_widget(on_slider, [0, log.T - 1], value=0, title="step", fmt="%.0f",
                         pointa=(0.25, 0.06), pointb=(0.95, 0.06))
    pl.add_key_event("c", toggle)
    on_slider(0)
    pl.show()


def plot_overview_png(env, path, routes_lla: Sequence[np.ndarray] = (), labels: Sequence[str] = (), log=None,
                      clim=CITY_CLIM, dpi: int = 150):
    """Top-down height map of the loaded grid (lon/lat axes, metric aspect) with routes / flown tracks."""
    import matplotlib.pyplot as plt

    g = env.grid
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cmap = CITY_CMAP.copy()
    cmap.set_under(WATER)
    d = g.d_deg / 2
    extent = (g.lon_c[0] - d, g.lon_c[-1] + d, g.lat_c[0] - d, g.lat_c[-1] + d)
    fig, ax = plt.subplots(figsize=(7, 9))
    im = ax.imshow(g.H, origin="lower", extent=extent, cmap=cmap, vmin=clim[0], vmax=clim[1], interpolation="nearest")
    ax.set_aspect(1 / np.cos(np.deg2rad(g.frame.lat_ref)))
    for idx, r in enumerate(routes_lla):
        r = np.asarray(r)
        lab = labels[idx] if idx < len(labels) else None
        ax.plot(r[:, 1], r[:, 0], lw=1.2, label=lab)
        ax.plot(r[0, 1], r[0, 0], "o", ms=4, color=ax.lines[-1].get_color())
    if log is not None:
        for a in range(log.pos.shape[1]):
            ax.plot(log.lla[:, a, 1], log.lla[:, a, 0], "--", lw=0.8, color="white")
    if len(labels):
        ax.legend(loc="lower right", fontsize=8)
    cb = fig.colorbar(im, ax=ax, shrink=0.6, extend="both")
    cb.set_label("surface height (ft MSL)")
    ax.set_xlabel("longitude (deg)")
    ax.set_ylabel("latitude (deg)")
    ax.set_title(g.name, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return path

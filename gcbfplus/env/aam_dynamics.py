"""Pluggable agent dynamics for AAMTerrain (units: ft, s, ft/s, ft/s^2; map frame x east, y north, z up).
Gains (k_*) are in 1/s, so they do not depend on the length unit.

A plug-in only has to say how its state moves and where it is: the env builds every edge from `kin(x) = [p, v]`,
so edge features are 6-dim for any model. Goal and map-point nodes are stored as `state_from_pos(p)`, and `kin`
of such a state must have zero velocity.

Nominal controller (LQR tracker): each model tracks a reference point (p_ref, v_ref, a_ref) with per-axis LQR gains.
`tracking_gains(dt, w_h, w_v)` solves a discrete LQR on one axis of the env's Euler step (double integrator for DI3D
and CT3D, single integrator for SI3D), with Bryson's rule weights w = (max position error ft, max velocity error ft/s,
max input): Q = diag(1/pos^2, 1/vel^2), R = 1/input^2. `track(x, p_ref, v_ref, a_ref, gains)` turns the errors into
the model's inputs. Position errors are saturated so the loop never asks for more than cruise speed (horizontal) or
the climb limit (vertical), as the original GCBF+ envs clip the goal error. The nominal ignores obstacles.
"""
from abc import ABC, abstractmethod
from typing import NamedTuple, Optional, Tuple

import jax.numpy as jnp
import numpy as np

from ..utils.typing import Action, Array, State
from .lla_map import G_FT
from .utils import lqr


class TrackGains(NamedTuple):
    """Per-axis LQR gains [x, y, z]: u = k_p e_p + k_d e_v (+ feedforward). k_d = 0 for a first-order model."""
    k_p: Array  # (3,) 1/s^2 (double integrator) or 1/s (single integrator)
    k_d: Array  # (3,) 1/s


def axis_lqr(dt: float, w, order: int) -> Tuple[float, float]:
    """(k_p, k_d) of a discrete LQR on one axis of the env's Euler step, weights w = (pos, vel, input) by Bryson's
    rule. order 2: x = [e_p, e_v], p+ = p + dt v, v+ = v + dt u. order 1: x = e_p, p+ = p + dt u (k_d = 0)."""
    pos, vel, u_max = (float(a) for a in w)
    if order == 2:
        A = np.array([[1.0, dt], [0.0, 1.0]])
        B = np.array([[0.0], [dt]])
        Q, R = np.diag([1 / pos ** 2, 1 / vel ** 2]), np.array([[1 / u_max ** 2]])
        K = lqr(A, B, Q, R)
        return float(K[0, 0]), float(K[0, 1])
    K = lqr(np.eye(1), np.full((1, 1), dt), np.array([[1 / pos ** 2]]), np.array([[1 / vel ** 2]]))
    return float(K[0, 0]), 0.0


def _saturate(e: Array, lim_h: Array, lim_v: Array) -> Array:
    """Scale the horizontal part of e (..., 3) to norm <= lim_h; clip the vertical part to +-lim_v."""
    n_h = jnp.sqrt(jnp.sum(e[..., :2] ** 2, axis=-1, keepdims=True) + 1e-12)
    e_h = e[..., :2] * jnp.minimum(1.0, lim_h / n_h)
    return jnp.concatenate([e_h, jnp.clip(e[..., 2:], -lim_v, lim_v)], axis=-1)


def _fit_h(u: Array, lim_h: float) -> Array:
    """Shrink the horizontal part of u (..., 3) into the +-lim_h box keeping its direction (a plain per-axis clip
    would bend a saturated command toward the diagonal)."""
    m = jnp.maximum(jnp.abs(u[..., 0]), jnp.abs(u[..., 1]))[..., None]
    return jnp.concatenate([u[..., :2] * jnp.minimum(1.0, lim_h / jnp.maximum(m, 1e-12)), u[..., 2:]], axis=-1)


class Dynamics(ABC):
    can_hover = True  # can stop and hold a point (False: must keep flying, e.g. winged cruise)

    @property
    @abstractmethod
    def state_dim(self) -> int:
        pass

    @property
    @abstractmethod
    def action_dim(self) -> int:
        pass

    @abstractmethod
    def xdot(self, x: State, u: Action) -> State:
        pass

    @abstractmethod
    def control_affine(self, x: State) -> Tuple[Array, Array]:
        """f (n, s) and g (n, s, a) with xdot = f + g u."""
        pass

    @abstractmethod
    def state_lim(self) -> Tuple[Array, Array]:
        pass

    @abstractmethod
    def action_lim(self) -> Tuple[Array, Array]:
        pass

    @abstractmethod
    def kin(self, x: State) -> Array:
        """World-frame [p (3), v (3)] for each row of x (..., s) -> (..., 6)."""
        pass

    @abstractmethod
    def state_from_pos(self, pos: Array, vel: Optional[Array] = None) -> State:
        """A state at position pos (..., 3), at rest unless vel (..., 3) is given."""
        pass

    @abstractmethod
    def track(self, x: State, p_ref: Array, v_ref: Array, a_ref: Array, gains: TrackGains) -> Action:
        """Nominal (LQR) input to follow the reference point p_ref, v_ref, a_ref (n, 3) each; ignores obstacles."""
        pass

    def tracking_gains(self, dt: float, w_h, w_v) -> TrackGains:
        """Per-axis LQR gains for this model (double integrator by default); w_h / w_v = (pos ft, vel ft/s,
        input) Bryson weights for the horizontal and vertical axes."""
        (kp_h, kd_h), (kp_v, kd_v) = axis_lqr(dt, w_h, 2), axis_lqr(dt, w_v, 2)
        return TrackGains(jnp.array([kp_h, kp_h, kp_v]), jnp.array([kd_h, kd_h, kd_v]))

    def clip_state(self, x: State) -> State:
        lo, hi = self.state_lim()
        return jnp.clip(x, lo, hi)

    def clip_action(self, u: Action) -> Action:
        lo, hi = self.action_lim()
        return jnp.clip(u, lo, hi)

    def step(self, x: State, u: Action, dt: float) -> State:
        """Euler step with the clipped action, then clip the state."""
        return self.clip_state(x + self.xdot(x, self.clip_action(u)) * dt)

    def initial_state(self, pos: Array, goal: Optional[Array] = None) -> State:
        """State an agent spawns in at pos (..., 3) on a reset, flying toward goal (..., 3) if the model must move
        (at rest by default)."""
        return self.state_from_pos(pos)

    @property
    def max_climb_gradient(self) -> float:
        """Largest climb or descent per horizontal ft of a nominal path: climb limit / cruise speed."""
        return float(self.v_z_max / self.v_cruise)


class DoubleIntegrator3D(Dynamics):
    """x = [p, v], u = acceleration. Per-axis speed and acceleration boxes (horizontal / vertical).
    Defaults: 130 ft/s (77 kt) horizontal, 16 ft/s (~1000 fpm) vertical, cruise 115 ft/s (68 kt)."""

    def __init__(self, v_h_max: float = 130., v_z_max: float = 16., a_h_max: float = 10., a_z_max: float = 6.5,
                 v_cruise: float = 115.):
        self.v_max = jnp.array([v_h_max, v_h_max, v_z_max])
        self.a_max = jnp.array([a_h_max, a_h_max, a_z_max])
        self.v_cruise, self.v_z_max = v_cruise, v_z_max

    @property
    def state_dim(self) -> int:
        return 6

    @property
    def action_dim(self) -> int:
        return 3

    def xdot(self, x, u):
        return jnp.concatenate([x[..., 3:], u], axis=-1)

    def control_affine(self, x):
        f = jnp.concatenate([x[:, 3:], jnp.zeros_like(x[:, 3:])], axis=-1)
        g = jnp.concatenate([jnp.zeros((3, 3)), jnp.eye(3)], axis=0)
        return f, jnp.broadcast_to(g, (x.shape[0], 6, 3))

    def state_lim(self):
        inf = jnp.full(3, jnp.inf)
        return jnp.concatenate([-inf, -self.v_max]), jnp.concatenate([inf, self.v_max])

    def action_lim(self):
        return -self.a_max, self.a_max

    def kin(self, x):
        return x

    def state_from_pos(self, pos, vel=None):
        vel = jnp.zeros_like(pos) if vel is None else vel
        return jnp.concatenate([pos, vel], axis=-1)

    def track(self, x, p_ref, v_ref, a_ref, gains):
        """a = a_ref + k_p e_p + k_d e_v; e_p saturated so k_p |e_p| / k_d <= cruise (horizontal) / climb limit."""
        ratio = gains.k_p / gains.k_d  # steady speed per ft of saturated error
        e_p = _saturate(p_ref - x[:, :3], self.v_cruise / ratio[0], self.v_z_max / ratio[2])
        a = a_ref + gains.k_p * e_p + gains.k_d * (v_ref - x[:, 3:])
        return self.clip_action(_fit_h(a, self.a_max[0]))


class SingleIntegrator3D(Dynamics):
    """x = p, u = velocity (per-axis box). kin reports zero velocity (velocity is not part of the state)."""

    def __init__(self, v_h_max: float = 130., v_z_max: float = 16., v_cruise: float = 115.):
        self.v_max = jnp.array([v_h_max, v_h_max, v_z_max])
        self.v_cruise, self.v_z_max = v_cruise, v_z_max

    @property
    def state_dim(self) -> int:
        return 3

    @property
    def action_dim(self) -> int:
        return 3

    def xdot(self, x, u):
        return u

    def control_affine(self, x):
        return jnp.zeros_like(x), jnp.broadcast_to(jnp.eye(3), (x.shape[0], 3, 3))

    def state_lim(self):
        inf = jnp.full(3, jnp.inf)
        return -inf, inf

    def action_lim(self):
        return -self.v_max, self.v_max

    def kin(self, x):
        return jnp.concatenate([x, jnp.zeros_like(x)], axis=-1)

    def state_from_pos(self, pos, vel=None):
        return pos

    def tracking_gains(self, dt, w_h, w_v):
        """First-order LQR (input = velocity, so w = (pos ft, vel ft/s, unused))."""
        (kp_h, _), (kp_v, _) = axis_lqr(dt, w_h, 1), axis_lqr(dt, w_v, 1)
        return TrackGains(jnp.array([kp_h, kp_h, kp_v]), jnp.zeros(3))

    def track(self, x, p_ref, v_ref, a_ref, gains):
        """v = v_ref + k_p e_p; e_p saturated so k_p |e_p| <= cruise (horizontal) / climb limit."""
        e_p = _saturate(p_ref - x, self.v_cruise / gains.k_p[0], self.v_z_max / gains.k_p[2])
        return self.clip_action(_fit_h(v_ref + gains.k_p * e_p, self.v_max[0]))


def _wrap(a):
    return (a + jnp.pi) % (2 * jnp.pi) - jnp.pi


class CoordinatedTurn3D(Dynamics):
    """Winged-cruise point mass (coordinated turns): x = [p (3), v, psi, gamma], u = [a_t, a_lat, a_n].

        p_dot   = v [cos(gamma) cos(psi), cos(gamma) sin(psi), sin(gamma)]
        v_dot   = a_t                          tangential (along-path) acceleration
        psi_dot = a_lat / (v cos(gamma))       a_lat = g tan(bank): the bank limit is a box on a_lat
        gam_dot = a_n / v                      a_n = vertical-plane acceleration net of gravity

    psi = heading from +x (east), counter-clockwise; gamma = flight-path angle (+ = climb). Inputs enter linearly
    (g(x) depends on v and gamma), as GCBF+'s QP needs; bank angle itself would enter through tan(). Speed has a
    floor (stall), so unlike the double integrator this aircraft cannot stop or hover: it has to turn away.
    Defaults: 80-165 ft/s (47-98 kt), cruise 115 ft/s (68 kt); min turn radius ~712 ft at cruise.

    Linearized about straight, level flight along a path, the model is three double integrators in path axes (along
    track, cross track, vertical) driven by a_t, a_lat and a_n, so the double-integrator LQR gains apply (`track`).
    """
    G = G_FT
    can_hover = False

    def __init__(self, v_min: float = 80., v_max: float = 165., v_cruise: float = 115., bank_max_deg: float = 30.,
                 gamma_max_deg: float = 8., a_t_max: float = 6.5, a_n_max: float = 5.):
        self.v_min, self.v_max, self.v_cruise = v_min, v_max, v_cruise
        self.a_lat_max = self.G * float(np.tan(np.deg2rad(bank_max_deg)))
        self.gamma_max = float(np.deg2rad(gamma_max_deg))
        self.v_z_max = v_cruise * float(np.sin(self.gamma_max))  # climb rate at cruise and the max flight-path angle
        self.a_max = jnp.array([a_t_max, self.a_lat_max, a_n_max])

    @property
    def state_dim(self) -> int:
        return 6

    @property
    def action_dim(self) -> int:
        return 3

    def min_turn_radius(self, v: float) -> float:
        return v ** 2 / self.a_lat_max

    @staticmethod
    def _dir(psi, gam):
        return jnp.stack([jnp.cos(gam) * jnp.cos(psi), jnp.cos(gam) * jnp.sin(psi), jnp.sin(gam)], axis=-1)

    def xdot(self, x, u):
        v = jnp.maximum(x[..., 3], 1e-3)
        psi, gam = x[..., 4], x[..., 5]
        p_dot = v[..., None] * self._dir(psi, gam)
        rates = jnp.stack([u[..., 0], u[..., 1] / (v * jnp.cos(gam)), u[..., 2] / v], axis=-1)
        return jnp.concatenate([p_dot, rates], axis=-1)

    def control_affine(self, x):
        n = x.shape[0]
        v = jnp.maximum(x[:, 3], 1e-3)
        gam = x[:, 5]
        f = jnp.concatenate([v[:, None] * self._dir(x[:, 4], gam), jnp.zeros((n, 3))], axis=-1)
        g = jnp.zeros((n, 6, 3))
        g = g.at[:, 3, 0].set(1.0).at[:, 4, 1].set(1.0 / (v * jnp.cos(gam))).at[:, 5, 2].set(1.0 / v)
        return f, g

    def state_lim(self):
        inf = jnp.inf
        return (jnp.array([-inf, -inf, -inf, self.v_min, -inf, -self.gamma_max]),
                jnp.array([inf, inf, inf, self.v_max, inf, self.gamma_max]))

    def action_lim(self):
        return -self.a_max, self.a_max

    def step(self, x, u, dt):
        x1 = super().step(x, u, dt)
        return x1.at[..., 4].set(_wrap(x1[..., 4]))

    def kin(self, x):
        return jnp.concatenate([x[..., :3], x[..., 3:4] * self._dir(x[..., 4], x[..., 5])], axis=-1)

    def state_from_pos(self, pos, vel=None):
        if vel is None:  # goal / map nodes: v = 0, so kin has zero velocity
            return jnp.concatenate([pos, jnp.zeros_like(pos)], axis=-1)
        v = jnp.linalg.norm(vel, axis=-1)
        psi = jnp.arctan2(vel[..., 1], vel[..., 0])
        gam = jnp.arcsin(jnp.clip(vel[..., 2] / jnp.maximum(v, 1e-6), -1.0, 1.0))
        return jnp.concatenate([pos, jnp.stack([v, psi, gam], axis=-1)], axis=-1)

    def initial_state(self, pos, goal=None):
        """Spawn at cruise speed (a winged aircraft cannot start at rest), heading and flight-path angle toward the
        goal (angle clipped to +-gamma_max); level and heading east without a goal."""
        if goal is None:
            return jnp.concatenate([pos, jnp.broadcast_to(jnp.array([self.v_cruise, 0.0, 0.0]), pos.shape)], axis=-1)
        d = goal - pos
        psi = jnp.arctan2(d[..., 1], d[..., 0])
        gam = jnp.clip(jnp.arctan2(d[..., 2], jnp.linalg.norm(d[..., :2], axis=-1)), -self.gamma_max, self.gamma_max)
        return jnp.concatenate([pos, jnp.stack([jnp.full(psi.shape, self.v_cruise), psi, gam], axis=-1)], axis=-1)

    def track(self, x, p_ref, v_ref, a_ref, gains):
        """LQR in path axes. The path direction is the reference velocity's heading; a reference at rest (a point to
        hold) uses the heading toward it, which makes the lateral loop pure pursuit.
            a_t   = a_ref.t + k_p e_along + k_d (|v_ref| - v)         speed
            a_lat = a_ref.n + k_p e_cross + k_d v cos(gamma) dpsi     cross track; dpsi = wrapped heading error,
                                                                      so a reference behind still commands a turn
            a_n   = a_ref.z + k_p e_z     + k_d (v_ref,z - v sin(gamma))   vertical
        (the cross-track rate is v cos(gamma) sin(dpsi); dpsi in its place keeps full authority at 180 deg)."""
        p, v, psi, gam = x[:, :3], jnp.maximum(x[:, 3], 1e-3), x[:, 4], x[:, 5]
        e = p_ref - p
        v_ref_h = jnp.linalg.norm(v_ref[:, :2], axis=-1)
        psi_ref = jnp.where(v_ref_h > 1.0, jnp.arctan2(v_ref[:, 1], v_ref[:, 0]), jnp.arctan2(e[:, 1], e[:, 0]))
        t_h = jnp.stack([jnp.cos(psi_ref), jnp.sin(psi_ref)], axis=-1)  # along track (horizontal)
        n_h = jnp.stack([-jnp.sin(psi_ref), jnp.cos(psi_ref)], axis=-1)  # left of track (+ a_lat turns left)
        ratio = gains.k_p / gains.k_d
        e_path = jnp.stack([jnp.sum(e[:, :2] * t_h, -1), jnp.sum(e[:, :2] * n_h, -1), e[:, 2]], axis=-1)
        e_path = _saturate(e_path, self.v_cruise / ratio[0], self.v_z_max / ratio[2])
        dpsi = _wrap(psi_ref - psi)
        k_p, k_d = gains.k_p, gains.k_d
        a_t = jnp.sum(a_ref[:, :2] * t_h, -1) + k_p[0] * e_path[:, 0] + k_d[0] * (jnp.linalg.norm(v_ref, axis=-1) - v)
        a_lat = jnp.sum(a_ref[:, :2] * n_h, -1) + k_p[1] * e_path[:, 1] + k_d[1] * v * jnp.cos(gam) * dpsi
        a_n = a_ref[:, 2] + k_p[2] * e_path[:, 2] + k_d[2] * (v_ref[:, 2] - v * jnp.sin(gam))
        return self.clip_action(jnp.stack([a_t, a_lat, a_n], axis=-1))

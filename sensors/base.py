"""Sensor interface for the AAM envs: what each agent perceives of itself and of the other traffic.

    sensor = TruthSensor()
    s = sensor.init(key, x_true, dyn)                          # sensor state (any pytree; None if stateless)
    perception, s = sensor.measure(s, key, x_true, dyn, t)    # every env step
    own_lla, traffic_lla = to_lla(frame, perception, dyn)    # exact LLA, for logs / the ADS-B encoder

Everything is in the map frame (gcbfplus.env.lla_map.MapFrame: x east, y north, z altitude MSL; ft and ft/s). The
map frame is an exact linear transform of LLA, so positions stay exact in float32 training; lat/lon degrees in
float32 would round to ~1-2 ft near NYC. Convert with to_lla() only at the edges.

JAX throughout: measure() runs inside jit / vmap / lax.scan. The env hands the sensor its state and a fresh PRNG key on
every call, so noisy or stateful sensors (Gauss-Markov nav error, dropouts, latency) drop in without env changes.
"""
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, NamedTuple, Tuple

import jax
import numpy as np

if TYPE_CHECKING:  # type hints only: importing gcbfplus.env here would be circular once the env imports sensors
    from gcbfplus.env.aam_dynamics import Dynamics
    from gcbfplus.env.lla_map import MapFrame

Array = jax.Array
SensorState = Any


class Perception(NamedTuple):
    """What the n agents perceive at one time step (map frame)."""
    own: Array  # (n, state_dim) each agent's estimate of its own state (its nav solution)
    traffic: Array  # (n, 6) [p (ft), v (ft/s)] each agent broadcasts (ADS-B out, from its own nav)
    heard: Array  # (n, n) bool: [i, j] = receiver i has sender j's report. No range cut (the env applies comm_radius)


class Sensor(ABC):
    """A sensor model: true states in, Perception out."""

    @abstractmethod
    def init(self, key: Array, x_true: Array, dyn: "Dynamics") -> SensorState:
        """Sensor state at reset, from the true agent states x_true (n, state_dim)."""

    @abstractmethod
    def measure(self, state: SensorState, key: Array, x_true: Array, dyn: "Dynamics",
                t: Array) -> Tuple[Perception, SensorState]:
        """Perception of the true agent states x_true (n, state_dim) at time t (s), and the next sensor state."""


class LLAReport(NamedTuple):
    lla: np.ndarray  # (..., 3) [lat deg, lon deg, alt ft MSL], float64
    vel_ned: np.ndarray  # (..., 3) [north, east, down] ft/s


def to_lla(frame: "MapFrame", perception: Perception, dyn: "Dynamics") -> Tuple[LLAReport, LLAReport]:
    """Exact LLA of a perception (numpy float64): (ownship, traffic). Works on any leading dims, e.g. a rollout's
    (T, n, ...). ADSBSensor takes meters: multiply the altitude and vel_ned by lla_map.M_PER_FT first."""
    own_kin = np.asarray(dyn.kin(perception.own), dtype=np.float64)
    traffic = np.asarray(perception.traffic, dtype=np.float64)

    def report(kin):
        return LLAReport(frame.xyz_to_lla(kin[..., :3]), frame.enu_to_ned(kin[..., 3:]))

    return report(own_kin), report(traffic)

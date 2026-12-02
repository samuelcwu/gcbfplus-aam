"""Truth sensor: perfect perception, the baseline for every other sensor model."""
import jax.numpy as jnp

from .base import Perception, Sensor


class TruthSensor(Sensor):
    """Each agent knows its own true state, and hears every other agent's true position and velocity.
    Stateless (sensor state None) and noise-free, so the key and t are unused."""

    def init(self, key, x_true, dyn):
        return None

    def measure(self, state, key, x_true, dyn, t):
        n = x_true.shape[-2]
        perception = Perception(own=x_true, traffic=dyn.kin(x_true), heard=~jnp.eye(n, dtype=bool))
        return perception, state

from typing import Optional

from .base import MultiAgentEnv
from .single_integrator import SingleIntegrator
from .double_integrator import DoubleIntegrator
from .linear_drone import LinearDrone
from .dubins_car import DubinsCar
from .crazyflie import CrazyFlie
from .aam_terrain import AAMCity, AAMTerrain


ENV = {
    'SingleIntegrator': SingleIntegrator,
    'DoubleIntegrator': DoubleIntegrator,
    'LinearDrone': LinearDrone,
    'DubinsCar': DubinsCar,
    'CrazyFlie': CrazyFlie,
    'AAMTerrain': AAMTerrain,
    'AAMCity': AAMCity,
}

# envs that size themselves from their map (area_size may be None)
SELF_SIZED = {'AAMTerrain', 'AAMCity'}


DEFAULT_MAX_STEP = 256


def make_env(
        env_id: str,
        num_agents: int,
        area_size: float = None,
        max_step: int = None,
        max_travel: Optional[float] = None,
        num_obs: Optional[int] = None,
        n_rays: Optional[int] = None,
        dt: Optional[float] = None,
) -> MultiAgentEnv:
    """dt None = the env's own default (0.03 s for the original envs, 0.1 s for the AAM envs)."""
    assert env_id in ENV.keys(), f'Environment {env_id} not implemented.'
    assert area_size is not None or env_id in SELF_SIZED, f'{env_id} needs an area size (--area-size)'
    params = ENV[env_id].PARAMS
    max_step = DEFAULT_MAX_STEP if max_step is None else max_step
    if num_obs is not None:
        params['n_obs'] = num_obs
    if n_rays is not None:
        params['n_rays'] = n_rays
    kwargs = {} if dt is None else {'dt': dt}
    return ENV[env_id](
        num_agents=num_agents,
        area_size=area_size,
        max_step=max_step,
        max_travel=max_travel,
        params=params,
        **kwargs
    )

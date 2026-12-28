"""Chaos control on the Lorenz system as a Gymnasium environment.

The agent applies a small bounded force to dy/dt, held constant for one control
interval while the system is integrated with fixed-step RK4. The force is far
weaker than the flow, so the agent has to steer the chaos at the moments it is
sensitive instead of overpowering it.

Tasks:
    lobe         stay on the x > 0 lobe of the attractor
    fixed_point  stay within CAPTURE_RADIUS of the unstable fixed point C+
"""
from collections import deque

import gymnasium as gym
import numpy as np

from ..attractors.attractors import lorenz_system
from ..attractors.simulators import rk4_step

PARAMS = {'sigma': 10.0, 'rho': 28.0, 'beta': 8.0 / 3.0}
C_PLUS = np.array([np.sqrt(PARAMS['beta'] * (PARAMS['rho'] - 1))] * 2 + [PARAMS['rho'] - 1])
CAPTURE_RADIUS = 3.0
OBS_CENTER = np.array([0.0, 0.0, 25.0])
OBS_SCALE = 20.0
TASKS = ('lobe', 'fixed_point')


class LorenzControlEnv(gym.Env):
    metadata = {'render_modes': []}

    def __init__(self, task: str = 'lobe', max_force: float = 5.0, action_cost: float = 0.1,
                 dt: float = 0.01, substeps: int = 5, history: int = 3, episode_steps: int = 400):
        if task not in TASKS:
            raise ValueError(f"task must be one of {TASKS}")
        self.task = task
        self.max_force = max_force
        self.action_cost = action_cost
        self.dt = dt
        self.substeps = substeps
        self.episode_steps = episode_steps
        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(1,), dtype=np.float32)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, shape=(3 * history,), dtype=np.float32)
        self._points = deque(maxlen=history)

    def _advance(self, force: float) -> None:
        forcing = np.array([0.0, force, 0.0])
        for _ in range(self.substeps):
            self.state = rk4_step(lorenz_system, self.state, self.dt, PARAMS, forcing)
        self._points.append((self.state - OBS_CENTER) / OBS_SCALE)

    def _obs(self) -> np.ndarray:
        return np.concatenate(self._points).astype(np.float32)

    def on_target(self) -> bool:
        if self.task == 'lobe':
            return bool(self.state[0] > 0)
        return bool(np.linalg.norm(self.state - C_PLUS) < CAPTURE_RADIUS)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.state = OBS_CENTER + self.np_random.normal(0.0, 8.0, size=3)
        # Uncontrolled burn-in of random length puts the start on the attractor.
        for _ in range(int(self.np_random.integers(40, 120))):
            self._advance(0.0)
        self._t = 0
        return self._obs(), {}

    def step(self, action):
        a = float(np.clip(action, -1.0, 1.0).item())
        self._advance(a * self.max_force)
        self._t += 1
        on_target = self.on_target()
        reward = float(on_target) - self.action_cost * abs(a)
        info = {'on_target': on_target, 'abs_force': abs(a) * self.max_force}
        return self._obs(), reward, False, self._t >= self.episode_steps, info


def current_state(obs: np.ndarray) -> np.ndarray:
    """Physical (x, y, z) of the newest point in an observation."""
    return obs[-3:] * OBS_SCALE + OBS_CENTER

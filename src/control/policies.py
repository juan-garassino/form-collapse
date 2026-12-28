"""Hand-written baselines and the evaluation loop. A policy maps an observation to an action in [-1, 1]."""
from typing import Callable, Dict

import numpy as np
from scipy.linalg import solve_continuous_are

from ..attractors.attractors import lorenz_system
from ..attractors.simulators import _numerical_jacobian
from .lorenz_env import C_PLUS, PARAMS, LorenzControlEnv, current_state

Policy = Callable[[np.ndarray], np.ndarray]


def do_nothing(obs: np.ndarray) -> np.ndarray:
    return np.zeros(1, dtype=np.float32)


def lobe_feedback(margin: float = 6.0) -> Policy:
    """Proportional nudge towards x > 0, growing from zero at x = margin to full force at x <= 0."""
    def policy(obs):
        x = current_state(obs)[0]
        return np.array([np.clip((margin - x) / margin, 0.0, 1.0)], dtype=np.float32)
    return policy


def fixed_point_feedback(max_force: float, radius: float = np.inf) -> Policy:
    """Saturated LQR towards C+, from the flow linearised at C+ with the force on dy/dt.

    With a finite `radius` it does nothing until the chaotic orbit wanders that
    close on its own, as OGY does. This is OGY in spirit only: a continuous-time
    LQR gain, not OGY's Poincare-map construction.
    """
    A = _numerical_jacobian(lorenz_system, C_PLUS, 0.0, PARAMS)
    B = np.array([[0.0], [1.0], [0.0]])
    K = B.T @ solve_continuous_are(A, B, np.eye(3), np.eye(1))

    def policy(obs):
        error = current_state(obs) - C_PLUS
        if np.linalg.norm(error) > radius:
            return np.zeros(1, dtype=np.float32)
        return np.clip(-(K @ error) / max_force, -1.0, 1.0).astype(np.float32)
    return policy


def evaluate(env: LorenzControlEnv, policy: Policy, episodes: int = 20, seed: int = 10_000) -> Dict[str, float]:
    """Fraction of steps on target and mean |force| over `episodes` seeded initial conditions."""
    on_target, force = [], []
    for episode in range(episodes):
        obs, _ = env.reset(seed=seed + episode)
        done = False
        while not done:
            obs, _, _, done, info = env.step(policy(obs))
            on_target.append(info['on_target'])
            force.append(info['abs_force'])
    return {'time_on_target': float(np.mean(on_target)), 'mean_abs_force': float(np.mean(force))}

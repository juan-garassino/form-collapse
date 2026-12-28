"""Chaos control for any 3-D system in the catalogue, calibrated from a free run.

`LorenzControlEnv` is hand-tuned for Lorenz. This one takes a `SystemSpec` and
measures everything else from an uncontrolled trajectory: the observation
centre and scale, the control interval (a fixed fraction of the time the orbit
needs to cross its own width) and the force limit (a fixed fraction of the
typical size of the forced derivative), so the force stays a nudge on every system.

Tasks:
    side    stay on the `axis > threshold` side of the attractor (two-lobed systems)
    radius  stay within `radius` of an unstable fixed point, where `radius` is the
            distance the free orbit stays inside for `free_share` of the time

Modes:
    hold   the task as stated; the best policy parks on the fixed point
    orbit  the same region minus a disc around the fixed point, so the agent has to
           keep the motion alive: one lobe (or one band) of the attractor, forever
    draw   no region at all: the agent is paid for inking clear paper, charged for
           retracing a line and charged for running right next to one (lines closer than
           a cell overlap when wet and damage the paper), so a good episode is an evenly
           spaced drawing instead of a few saturated bands. Ink is tracked on a
           grid over the plotted plane, and the observation gains what a plotter would
           want to know: how inked the paper is here, ahead, to the left and to the
           right, and how much of each half of the picture is covered
"""
from collections import deque
from dataclasses import dataclass
from typing import Callable, Dict, Optional

import gymnasium as gym
import numpy as np
from scipy.linalg import solve_continuous_are
from scipy.optimize import fsolve

from ..attractors import attractors as A
from ..attractors.simulators import _numerical_jacobian, rk4_step


@dataclass(frozen=True)
class SystemSpec:
    func: Callable
    params: Dict[str, float]
    start: tuple
    fixed_point_guess: tuple
    task: str = 'side'
    axis: int = 0
    threshold: float = 0.0
    force_axis: int = 1
    probe_dt: float = 0.005


MODES = ('hold', 'orbit', 'draw')
GRID = 180       # ink cells per side of the plotted plane: about 1 mm each on A4
RECENT = 3       # control steps within which re-entering a cell is the same pass, not a retrace

SYSTEMS: Dict[str, SystemSpec] = {
    'lorenz': SystemSpec(A.lorenz_system, {'sigma': 10.0, 'rho': 28.0, 'beta': 8.0 / 3.0},
                         (1.0, 1.0, 20.0), (8.5, 8.5, 27.0)),
    'chen': SystemSpec(A.chen_system, {'a': 35.0, 'b': 3.0, 'c': 28.0},
                       (1.0, 1.0, 20.0), (7.9, 7.9, 21.0), probe_dt=0.002),
    'rossler': SystemSpec(A.rossler_system, {'a': 0.2, 'b': 0.2, 'c': 5.7},
                          (1.0, 1.0, 0.0), (0.0, 0.0, 0.0), task='radius', probe_dt=0.02),
}


class ChaosControlEnv(gym.Env):
    metadata = {'render_modes': []}

    def __init__(self, system: str = 'chen', force_share: float = 0.08, interval_share: float = 0.35,
                 free_share: float = 0.25, action_cost: float = 0.1, substeps: int = 5,
                 history: int = 3, episode_steps: int = 400, mode: str = 'hold'):
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        self.mode = mode
        self.name = system
        self.system = spec = SYSTEMS[system]
        self.action_cost = action_cost
        self.substeps = substeps
        self.episode_steps = episode_steps

        free = self._free_run(20_000)
        self.center = free.mean(axis=0)
        self.scale = float(free.std(axis=0).max())
        deriv = np.array([spec.func(p, 0.0, spec.params) for p in free[::10]])
        speed = float(np.sqrt((deriv ** 2).sum(axis=1).mean()))
        self.dt = interval_share * np.linalg.norm(free.std(axis=0)) / speed / substeps
        self.max_force = force_share * float(np.sqrt((deriv[:, spec.force_axis] ** 2).mean()))
        self.fixed_point = fsolve(lambda p: spec.func(p, 0.0, spec.params), spec.fixed_point_guess, xtol=1e-12)
        self.radius = float(np.quantile(np.linalg.norm(free - self.fixed_point, axis=1), free_share))
        self._cloud = free[::20]
        self._free = free
        dist = np.linalg.norm(free - self.fixed_point, axis=1)
        if spec.task == 'side':
            self.inner = float(np.quantile(dist[free[:, spec.axis] > spec.threshold], 0.4))
        else:
            self.inner = 0.5 * self.radius

        self.plane = (0, 2) if spec.task == 'side' else (0, 1)
        flat = free[:, self.plane]
        pad = 0.1 * (flat.max(axis=0) - flat.min(axis=0))
        self._grid_lo = flat.min(axis=0) - pad
        self._grid_cell = (flat.max(axis=0) + pad - self._grid_lo) / GRID
        self._split = int(np.clip(((spec.threshold if spec.task == 'side'
                           else self.fixed_point[self.plane[0]]) - self._grid_lo[0]) / self._grid_cell[0], 1, GRID - 1))

        # Ink cells the free orbit crosses per control interval: the unit of the draw reward.
        hops = np.abs(np.diff(flat[::max(1, int(round(self.dt * substeps / spec.probe_dt)))], axis=0) / self._grid_cell)
        self._pace = float(hops.max(axis=1).mean()) + 1.0
        extra = 6 if mode == 'draw' else 0
        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(1,), dtype=np.float32)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, shape=(3 * history + extra,), dtype=np.float32)
        self._points = deque(maxlen=history)

    def _free_run(self, steps: int) -> np.ndarray:
        spec = self.system
        state = np.array(spec.start, dtype=float)
        out = np.empty((steps, 3))
        for i in range(-2000, steps):
            state = rk4_step(spec.func, state, spec.probe_dt, spec.params)
            if i >= 0:
                out[i] = state
        if not np.all(np.isfinite(out)):
            raise RuntimeError(f"{self.name}: the uncontrolled orbit diverged")
        return out

    def _advance(self, force: float) -> None:
        forcing = np.zeros(3)
        forcing[self.system.force_axis] = force
        self._path = [self.state]
        for _ in range(self.substeps):
            self.state = rk4_step(self.system.func, self.state, self.dt, self.system.params, forcing)
            self._path.append(self.state)
        self._points.append((self.state - self.center) / self.scale)

    def _cells(self, points: np.ndarray) -> np.ndarray:
        return np.clip(((points - self._grid_lo) / self._grid_cell).astype(int), 0, GRID - 1)

    def _ink(self) -> tuple:
        """Mark the cells crossed in the last control interval.

        Returns how many were clear, crowded (blank, but touching ink from an earlier pass) and retraced.
        """
        path = np.array(self._path)[:, self.plane]
        gaps = np.linalg.norm(np.diff(path, axis=0) / self._grid_cell, axis=1)
        fine = np.concatenate([np.linspace(a, b, max(2, int(np.ceil(2 * g)) + 1))
                               for a, b, g in zip(path[:-1], path[1:], gaps)])
        cells = np.unique(self._cells(fine), axis=0)
        last = self._last_visit[cells[:, 0], cells[:, 1]]
        old = np.pad((self._last_visit >= 0) & (self._last_visit < self._t - RECENT), 1)
        touching = np.zeros(len(cells), dtype=bool)
        for di in (0, 1, 2):
            for dj in (0, 1, 2):
                touching |= old[cells[:, 0] + di, cells[:, 1] + dj]
        retraced = int(((last >= 0) & (last < self._t - RECENT)).sum())
        crowded = int(((last < 0) & touching).sum())
        clear = int(((last < 0) & ~touching).sum())
        self._last_visit[cells[:, 0], cells[:, 1]] = self._t
        self._heading = path[-1] - path[0]
        return clear, crowded, retraced

    def _patch(self, centre: np.ndarray, reach: int = 6) -> float:
        i, j = self._cells(centre)
        window = self._last_visit[max(0, i - reach):i + reach + 1, max(0, j - reach):j + reach + 1]
        return float((window >= 0).mean())

    def coverage(self) -> float:
        """Share of the ink grid that has been drawn on."""
        return float((self._last_visit >= 0).mean())

    def _obs(self) -> np.ndarray:
        obs = np.concatenate(self._points)
        if self.mode == 'draw':
            here = self.state[list(self.plane)]
            heading = self._heading / self._grid_cell
            heading = heading / (np.linalg.norm(heading) + 1e-9) * 13 * self._grid_cell
            side = np.array([-heading[1], heading[0]]) * self._grid_cell[::-1] / self._grid_cell
            inked = self._last_visit >= 0
            obs = np.concatenate([obs, [self._patch(here), self._patch(here + heading), self._patch(here + side),
                                        self._patch(here - side), inked[:self._split].mean(),
                                        inked[self._split:].mean()]])
        return obs.astype(np.float32)

    def distance(self) -> float:
        return float(np.linalg.norm(self.state - self.fixed_point))

    def on_target(self) -> bool:
        if self.system.task == 'side':
            inside = bool(self.state[self.system.axis] > self.system.threshold)
        else:
            inside = self.distance() < self.radius
        return inside and (self.mode == 'hold' or self.distance() > self.inner)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        # A random point of the free orbit, then a short uncontrolled run to fill the history.
        self.state = self._cloud[int(self.np_random.integers(len(self._cloud)))].copy()
        self.state += self.np_random.normal(0.0, 1e-3 * self.scale, size=3)
        for _ in range(self._points.maxlen):
            self._advance(0.0)
        self._t = 0
        self._last_visit = np.full((GRID, GRID), -1, dtype=int)
        self._heading = np.zeros(2)
        self._ink()
        return self._obs(), {}

    def step(self, action):
        a = float(np.clip(action, -1.0, 1.0).item())
        self._advance(a * self.max_force)
        self._t += 1
        clear, crowded, retraced = self._ink()
        if self.mode == 'draw':
            on_target = clear > crowded + retraced
            # Counted in cells, not as a share of the step: a share is maximised by barely
            # moving, which leaves a small, tidy drawing and most of the page empty.
            reward = (clear - 0.5 * crowded - retraced) / self._pace - self.action_cost * abs(a)
        else:
            on_target = self.on_target()
            reward = float(on_target) - self.action_cost * abs(a)
        if self.system.task == 'radius' and self.mode != 'draw':
            # Dense pull towards the fixed point; the indicator alone is too sparse to learn from.
            aim = 0.0 if self.mode == 'hold' else 0.75 * self.radius
            reward -= 0.5 * min(1.0, abs(self.distance() - aim) / (4 * self.radius))
        diverged = not np.all(np.abs(self.state - self.center) < 50 * self.scale)
        info = {'on_target': on_target, 'abs_force': abs(a) * self.max_force, 'clear': clear, 'crowded': crowded, 'retraced': retraced}
        return self._obs(), reward, diverged, self._t >= self.episode_steps, info

    def current_state(self, obs: np.ndarray) -> np.ndarray:
        return obs[3 * self._points.maxlen - 3:3 * self._points.maxlen] * self.scale + self.center


def lqr_policy(env: ChaosControlEnv, radius: Optional[float] = None):
    """Saturated LQR towards the env's fixed point, from the flow linearised there."""
    spec = env.system
    jac = _numerical_jacobian(spec.func, env.fixed_point, 0.0, spec.params)
    B = np.zeros((3, 1))
    B[spec.force_axis, 0] = 1.0
    K = B.T @ solve_continuous_are(jac, B, np.eye(3), np.eye(1))

    def policy(obs):
        error = env.current_state(obs) - env.fixed_point
        if radius is not None and np.linalg.norm(error) > radius:
            return np.zeros(1, dtype=np.float32)
        return np.clip(-(K @ error) / env.max_force, -1.0, 1.0).astype(np.float32)
    return policy

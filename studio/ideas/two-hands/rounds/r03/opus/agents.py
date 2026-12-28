"""Batched rollouts of the trained agents: run(system, mode, x0, n, start) -> states (n*sub+1, N, 3), push (same, N).
Same integration step, force limit, history and observation as src/control/chaos_env.py, for many starting points at once."""
import sys, os
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[6]; sys.path[:0] = [str(ROOT), str(ROOT / "studio/kit")]
import chaos
_c = {}
def env_model(system, mode):
    if (system, mode) not in _c:
        import torch; torch.set_num_threads(1)
        from stable_baselines3 import PPO
        from src.control.chaos_env import ChaosControlEnv
        _c[system, mode] = (ChaosControlEnv(system, mode=mode), PPO.load(ROOT.parent / f"form-collapse-outputs/models/{system}_{mode}.zip", device="cpu"))
    return _c[system, mode]
def run(system, mode, x0, n, start=0, fine=4):
    """n control intervals; the agent's force is zero before interval `start` (it may be one number per line)."""
    env, model = env_model(system, mode); p = np.atleast_2d(np.array(x0, float)); N = len(p); start = np.broadcast_to(start, (N,))
    norm = lambda q: (q - env.center) / env.scale; h = env.dt / fine
    past = [p]                                                     # two earlier observations: the flow run backwards briefly
    q = p.copy()
    for _ in range(2):
        for _ in range(env.substeps * fine): q = chaos.step(system, q, -h)
        past.insert(0, q.copy())
    out, push = [p], [np.zeros(N)]
    for i in range(n):
        obs = np.concatenate([norm(q) for q in past[-3:]], 1).astype(np.float32)
        a = np.clip(model.predict(obs, deterministic=True)[0][:, 0], -1, 1) * (i >= start)
        u = np.zeros((N, 3)); u[:, env.system.force_axis] = a * env.max_force
        for _ in range(env.substeps * fine): p = chaos.step(system, p, h, u); out.append(p); push.append(a.copy())
        past.append(p)
    return np.array(out), np.array(push)

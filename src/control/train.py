"""Train PPO on the Lorenz control environment and compare it with the baselines.

    python -m src.control.train --task lobe --timesteps 40000
"""
import argparse
from typing import Dict

import torch
from stable_baselines3 import PPO

from .lorenz_env import TASKS, LorenzControlEnv
from .policies import Policy, do_nothing, evaluate, fixed_point_feedback, lobe_feedback


def train_ppo(task: str = 'lobe', timesteps: int = 40_000, seed: int = 0, **env_kwargs) -> PPO:
    torch.set_num_threads(1)
    model = PPO('MlpPolicy', LorenzControlEnv(task, **env_kwargs), n_steps=512, batch_size=64,
                learning_rate=1e-3, seed=seed, device='cpu', verbose=0)
    model.learn(total_timesteps=timesteps)
    return model


def ppo_policy(model: PPO) -> Policy:
    return lambda obs: model.predict(obs, deterministic=True)[0]


def compare(model: PPO, task: str = 'lobe', episodes: int = 50, seed: int = 10_000,
            **env_kwargs) -> Dict[str, Dict[str, float]]:
    """Evaluate PPO and the baselines on the same initial conditions, unseen in training."""
    env = LorenzControlEnv(task, **env_kwargs)
    policies = {
        'ppo': ppo_policy(model),
        'do_nothing': do_nothing,
        'lqr_to_c_plus': fixed_point_feedback(env.max_force),
    }
    if task == 'lobe':
        policies['lobe_feedback'] = lobe_feedback()
    return {name: evaluate(env, policy, episodes, seed) for name, policy in policies.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--task', choices=TASKS, default='lobe')
    parser.add_argument('--timesteps', type=int, default=40_000)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--eval-episodes', type=int, default=50)
    parser.add_argument('--save', type=str, default=None, help='Path to save the trained model (.zip).')
    args = parser.parse_args()

    model = train_ppo(args.task, args.timesteps, args.seed)
    if args.save:
        model.save(args.save)

    print(f"{'policy':<16}{'time on target':>16}{'mean |force|':>14}")
    for name, result in compare(model, args.task, args.eval_episodes).items():
        print(f"{name:<16}{result['time_on_target']:>16.3f}{result['mean_abs_force']:>14.3f}")


if __name__ == "__main__":
    main()

"""Chaos-control environment, baselines and the PPO mini training."""
import warnings

import numpy as np
import pytest

pytest.importorskip("gymnasium")

from src.attractors.attractors import lorenz_system
from src.attractors.simulators import rk4_step
from src.control.lorenz_env import C_PLUS, PARAMS, LorenzControlEnv, current_state
from src.control.policies import do_nothing, evaluate, fixed_point_feedback, lobe_feedback


def test_rk4_step_matches_adaptive_solver():
    from scipy.integrate import solve_ivp

    start = np.array([1.0, 1.0, 1.0])
    state = start
    for _ in range(100):
        state = rk4_step(lorenz_system, state, 0.01, PARAMS)
    reference = solve_ivp(lambda t, y: lorenz_system(y, t, PARAMS), (0, 1), start,
                          rtol=1e-10, atol=1e-12).y[:, -1]
    assert np.allclose(state, reference, atol=1e-4)


def test_c_plus_is_a_fixed_point():
    assert np.allclose(lorenz_system(C_PLUS, 0.0, PARAMS), 0.0, atol=1e-9)


def test_env_api_and_seeding():
    from gymnasium.utils.env_checker import check_env

    env = LorenzControlEnv(episode_steps=20)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # gymnasium warns about the unbounded observation space
        check_env(env, skip_render_check=True)

    obs_a, _ = env.reset(seed=3)
    assert np.allclose(current_state(obs_a), env.state, atol=1e-4)
    obs_b, _ = env.reset(seed=3)
    obs_c, _ = env.reset(seed=4)
    assert obs_a.shape == (9,) and obs_a.dtype == np.float32
    assert np.array_equal(obs_a, obs_b) and not np.array_equal(obs_a, obs_c)

    truncated = False
    steps = 0
    while not truncated:
        _, reward, terminated, truncated, info = env.step(env.action_space.sample())
        assert not terminated and reward <= 1.0
        steps += 1
    assert steps == 20


def test_action_is_bounded_and_only_nudges():
    """An out-of-range action is clipped, and one control interval at full force barely moves the state."""
    free, pushed = LorenzControlEnv(), LorenzControlEnv()
    free.reset(seed=0)
    pushed.reset(seed=0)
    free.step(np.zeros(1))
    _, reward, _, _, info = pushed.step(np.array([50.0]))
    assert info['abs_force'] == pushed.max_force
    assert reward == float(info['on_target']) - pushed.action_cost
    assert 0 < np.linalg.norm(pushed.state - free.state) < 0.5


def test_lobe_feedback_only_acts_near_the_boundary():
    policy = lobe_feedback(margin=6.0)

    def obs_at(x):
        return np.tile((np.array([x, 0.0, 25.0]) - [0.0, 0.0, 25.0]) / 20.0, 3).astype(np.float32)

    assert policy(obs_at(10.0))[0] == 0.0
    assert 0.0 < policy(obs_at(3.0))[0] < 1.0
    assert policy(obs_at(-5.0))[0] == 1.0


def test_lqr_baseline_holds_the_lobe_with_small_force():
    env = LorenzControlEnv()
    idle = evaluate(env, do_nothing, episodes=4)
    lqr = evaluate(env, fixed_point_feedback(env.max_force), episodes=4)
    assert idle['mean_abs_force'] == 0.0
    assert lqr['time_on_target'] > idle['time_on_target'] + 0.2
    assert lqr['mean_abs_force'] < 0.5 * env.max_force


@pytest.mark.slow
def test_ppo_mini_training_beats_do_nothing():
    pytest.importorskip("stable_baselines3")
    from src.control.train import ppo_policy, train_ppo

    model = train_ppo('lobe', timesteps=4096, seed=0)

    env = LorenzControlEnv()
    idle = evaluate(env, do_nothing, episodes=10)
    ppo = evaluate(env, ppo_policy(model), episodes=10)
    assert np.isfinite(ppo['mean_abs_force']) and ppo['mean_abs_force'] <= env.max_force
    assert ppo['time_on_target'] > idle['time_on_target'] + 0.05

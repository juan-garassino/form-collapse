"""Generic chaos-control environment: calibration, fixed points, baselines and a PPO mini training."""
import warnings

import numpy as np
import pytest

pytest.importorskip("gymnasium")

from src.control.chaos_env import SYSTEMS, ChaosControlEnv, lqr_policy
from src.control.policies import do_nothing, evaluate


@pytest.fixture(scope="module", params=sorted(SYSTEMS))
def env(request):
    return ChaosControlEnv(request.param, episode_steps=200)


def test_fixed_point_and_calibration(env):
    spec = env.system
    assert np.allclose(spec.func(env.fixed_point, 0.0, spec.params), 0.0, atol=1e-8)
    assert env.dt > 0 and env.max_force > 0 and env.radius > 0
    # The force is a nudge: one interval at full force moves the state far less than the attractor is wide.
    env.reset(seed=0)
    before = env.state.copy()
    env.step(np.ones(1))
    pushed = env.state.copy()
    env.reset(seed=0)
    env.step(np.zeros(1))
    assert np.linalg.norm(pushed - env.state) < 0.05 * env.scale
    assert np.linalg.norm(env.state - before) > 0


def test_env_api_and_seeding(env):
    from gymnasium.utils.env_checker import check_env

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        check_env(env, skip_render_check=True)
    a, _ = env.reset(seed=3)
    assert np.allclose(env.current_state(a), env.state, atol=1e-3 * env.scale)
    b, _ = env.reset(seed=3)
    c, _ = env.reset(seed=4)
    assert np.array_equal(a, b) and not np.array_equal(a, c)


def test_calibration_reproduces_the_hand_tuned_lorenz_setup():
    env = ChaosControlEnv('lorenz')
    assert env.dt == pytest.approx(0.01, rel=0.15)
    assert env.max_force == pytest.approx(5.0, rel=0.15)


def test_lqr_beats_doing_nothing_on_the_two_lobed_systems():
    for name, margin in (('lorenz', 0.15), ('chen', 0.03)):
        env = ChaosControlEnv(name, episode_steps=200)
        free = evaluate(env, do_nothing, 6)['time_on_target']
        held = evaluate(env, lqr_policy(env), 6)['time_on_target']
        assert 0.3 < free < 0.7 and held > free + margin


@pytest.mark.slow
def test_mini_training_beats_do_nothing_on_the_generic_env():
    import torch
    from stable_baselines3 import PPO

    torch.set_num_threads(1)
    env = ChaosControlEnv('lorenz')
    model = PPO('MlpPolicy', env, n_steps=512, batch_size=64, learning_rate=1e-3, seed=0, device='cpu', verbose=0)
    model.learn(total_timesteps=4096)
    trained = evaluate(env, lambda o: model.predict(o, deterministic=True)[0], 10)['time_on_target']
    assert trained > evaluate(env, do_nothing, 10)['time_on_target'] + 0.05


def test_draw_mode_counts_clear_crowded_and_retraced_ink():
    env = ChaosControlEnv('rossler', mode='draw', episode_steps=300)
    obs, _ = env.reset(seed=0)
    assert obs.shape == (15,) and env.observation_space.shape == (15,)
    totals = np.zeros(3)
    done = False
    while not done:
        obs, reward, terminated, done, info = env.step(np.zeros(1))
        totals += [info['clear'], info['crowded'], info['retraced']]
        assert np.isfinite(reward) and np.all((obs[-6:] >= 0) & (obs[-6:] <= 1))
    assert np.all(totals > 0)  # a free orbit does all three: fresh ink, near misses and retraces
    assert 0 < env.coverage() < 1


def test_draw_reward_pays_for_ground_covered_not_for_standing_still():
    """Parking on the fixed point inks nothing new; it must score below the free orbit."""
    def episode_return(policy):
        env = ChaosControlEnv('lorenz', mode='draw', episode_steps=300)
        obs, _ = env.reset(seed=1)
        total, done = 0.0, False
        while not done:
            obs, reward, _, done, _ = env.step(policy(obs))
            total += reward
        return total, env.coverage()

    held = ChaosControlEnv('lorenz', mode='draw')
    parked, parked_cover = episode_return(lqr_policy(held))
    free, free_cover = episode_return(do_nothing)
    assert parked_cover < free_cover and parked < free


@pytest.mark.slow
def test_mini_training_runs_in_draw_mode():
    import torch
    from stable_baselines3 import PPO

    torch.set_num_threads(1)
    env = ChaosControlEnv('rossler', mode='draw', episode_steps=200)
    model = PPO('MlpPolicy', env, n_steps=400, batch_size=100, seed=0, device='cpu', verbose=0)
    model.learn(total_timesteps=1600)
    obs, _ = env.reset(seed=5)
    done, clear = False, 0
    while not done:
        obs, reward, _, done, info = env.step(model.predict(obs, deterministic=True)[0])
        clear += info['clear']
        assert np.isfinite(reward)
    assert clear > 0 and env.coverage() > 0.02

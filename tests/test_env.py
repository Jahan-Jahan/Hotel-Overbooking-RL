import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from overbooking.env import OBS_DIM, OverbookingEnv, oracle_profit, settle
from tests.conftest import make_day


def make_env(world, **kw):
    return OverbookingEnv(world.days["val"], world.capacity, world.forecaster, **kw)


def play(env, policy, **reset_kw):
    obs, info = env.reset(**reset_kw)
    observations, rewards, done = [obs], [], False
    while not done:
        obs, reward, done, _, info = env.step(policy(obs, info))
        observations.append(obs); rewards.append(reward)
    return observations, rewards, info


def test_settle_walks_the_cheapest_guests_and_charges_kappa():
    profit, stay, walked = settle(np.array([100.0, 80.0, 60.0]), capacity=2, kappa=2.0)
    assert (stay, walked) == (2, 1) and profit == pytest.approx(180 - 2 * 60)
    assert settle(np.array([100.0]), capacity=3, kappa=2.0) == (100.0, 1, 0)
    assert settle(np.array([]), capacity=3, kappa=2.0) == (0.0, 0, 0)


def test_gymnasium_api_compliance(world):
    check_env(make_env(world), skip_render_check=True)


@pytest.mark.parametrize("shaping", [False, True])
def test_episode_return_equals_profit_over_scale(world, shaping):
    """Potential-based shaping must not change the return (so it cannot change the optimal policy)."""
    env = make_env(world, shaping=shaping)
    rng = np.random.default_rng(0)
    for ep in range(60):
        p_accept = rng.random()
        _, rewards, info = play(env, lambda o, i: int(rng.random() < p_accept), seed=ep)
        scale = info["capacity"] * env.fc.ref_adr[env.day.hotel]
        assert sum(rewards) == pytest.approx(info["profit"] / scale, abs=1e-9)


def test_observations_are_finite_bounded_and_the_right_shape(world):
    obs_list, _, _ = play(make_env(world, shaping=True), lambda o, i: 1, seed=3)
    for obs in obs_list:
        assert obs.shape == (OBS_DIM,) and obs.dtype == np.float32
        assert np.isfinite(obs).all() and np.abs(obs).max() <= 10


def test_observations_never_depend_on_outcomes_of_the_current_day(world):
    """No look-ahead: flipping who cancels must not change anything the agent sees before the end."""
    env = make_env(world)
    day = world.days["val"][0]
    flipped = type(day)(day.hotel, day.date, day.p, day.adr, day.lead, 1 - day.canceled, day.calib)
    a, _, _ = play(env, lambda o, i: 1, options={"day": day})
    b, _, _ = play(env, lambda o, i: 1, options={"day": flipped})
    assert all(np.array_equal(x, y) for x, y in zip(a[:-1], b[:-1]))      # every state before the terminal one


def test_rejecting_everything_earns_nothing_and_leaves_every_room_empty(world):
    _, rewards, info = play(make_env(world), lambda o, i: 0, seed=0)
    assert info["profit"] == 0 and info["accepted"] == 0 and info["empty_rooms"] == info["capacity"]
    assert sum(rewards) == 0


def test_replay_mode_visits_days_in_order_and_is_deterministic(world):
    env1, env2 = make_env(world, mode="replay"), make_env(world, mode="replay")
    for k in range(5):
        _, _, i1 = play(env1, lambda o, i: 1)
        _, _, i2 = play(env2, lambda o, i: 1)
        assert i1["profit"] == i2["profit"] and i1["requests"] == len(world.days["val"][k])


def test_bootstrap_same_seed_same_episodes_different_seed_differs(world):
    def profits(seed):
        env = make_env(world)
        out = []
        for k in range(8):
            _, _, info = play(env, lambda o, i: 1, seed=seed if k == 0 else None)
            out.append(info["profit"])
        return out
    assert profits(5) == profits(5) and profits(5) != profits(6)


def test_calibration_scales_probabilities_and_clips(world):
    day = make_day("City Hotel", "2017-03-01", np.random.default_rng(0), calib=3.0)
    env = make_env(world, use_calibration=True)
    env.reset(options={"day": day})
    assert np.allclose(env.p, np.clip(day.p * 3.0, 0, 0.99)) and env.p.max() <= 0.99
    env = make_env(world, use_calibration=False)
    env.reset(options={"day": day})
    assert np.allclose(env.p, day.p)


def test_no_policy_beats_the_hindsight_oracle(world):
    env = make_env(world, mode="replay")
    rng = np.random.default_rng(2)
    for day in world.days["val"]:
        _, _, info = play(env, lambda o, i: int(rng.random() < 0.8), options={"day": day})
        assert info["profit"] <= oracle_profit(day, world.capacity[day.hotel]) + 1e-9

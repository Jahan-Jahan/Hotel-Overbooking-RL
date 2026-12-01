"""Running and comparing policies."""
from __future__ import annotations

import numpy as np
import pandas as pd

from overbooking.data import Dataset, Day
from overbooking.env import OverbookingEnv, oracle_profit
from overbooking.policies import Policy


def run_replay(policy: Policy, days: list[Day], ds: Dataset, kappa: float) -> pd.DataFrame:
    """Replay real days exactly as they happened. One row per day."""
    env = OverbookingEnv(days, ds.capacity, ds.forecaster, kappa=kappa, mode="replay", use_calibration=ds.use_calibration)
    rows = []
    for day in days:
        obs, info = env.reset(options={"day": day})
        done = False
        while not done:
            obs, _, done, _, info = env.step(policy.act(obs, info["raw"]))
        rows.append({"hotel": day.hotel, "date": day.date, **info,
                     "oracle": oracle_profit(day, ds.capacity[day.hotel])})
    return pd.DataFrame(rows)


def run_bootstrap(policy: Policy, days: list[Day], ds: Dataset, kappa: float, episodes: int, seed: int) -> float:
    """Mean profit over resampled days. The same seed gives every policy the same episodes
    (common random numbers), so differences between policies are not sampling noise."""
    env = OverbookingEnv(days, ds.capacity, ds.forecaster, kappa=kappa, mode="bootstrap", use_calibration=ds.use_calibration)
    obs, info = env.reset(seed=seed)
    total = 0.0
    for _ in range(episodes):
        done = False
        while not done:
            obs, _, done, _, info = env.step(policy.act(obs, info["raw"]))
        total += info["profit"]
        obs, info = env.reset()
    return total / episodes


def paired_bootstrap_ci(diff: np.ndarray, n_boot: int = 10_000, seed: int = 0) -> tuple[float, float, float]:
    """Mean and 95% CI of per-day profit differences (resampling days)."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    means = diff[idx].mean(axis=1)
    return float(diff.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def tune_grid(make_policy, grid: list, days: list[Day], ds: Dataset, kappa: float, episodes: int, seed: int):
    """Pick the parameter with the best mean profit on bootstrapped VALIDATION days."""
    scores = [(run_bootstrap(make_policy(g), days, ds, kappa, episodes, seed), g) for g in grid]
    best = max(scores, key=lambda t: t[0])
    return best[1], best[0], scores


def tune_baselines(ds: Dataset, kappa: float, episodes: int = 600, seed: int = 1, log=print) -> list[Policy]:
    """Tune every baseline on bootstrapped VALIDATION days (never on the test period)."""
    from overbooking.policies import AcceptAll, BidPrice, ExpectedShows, FixedLimit, NoOverbooking

    val = ds.days["val"]
    rho, _, _ = tune_grid(FixedLimit, [r / 100 for r in range(0, 100, 10)], val, ds, kappa, episodes, seed)
    delta, _, _ = tune_grid(ExpectedShows, [d / 100 for d in range(-10, 60, 5)], val, ds, kappa, episodes, seed)

    def bid(params):
        return BidPrice(*params)

    coarse = [(d / 100, t / 10) for d in (0, 10, 20, 30, 40) for t in (0, 3, 6, 10, 15)]
    (d0, t0), _, _ = tune_grid(bid, coarse, val, ds, kappa, episodes, seed)
    fine = [(d0 + dd, max(0.0, t0 + dt)) for dd in (-0.05, 0.0, 0.05) for dt in (-0.25, 0.0, 0.25)]
    (d1, t1), _, _ = tune_grid(bid, fine, val, ds, kappa, episodes, seed)
    policies = [NoOverbooking(), AcceptAll(), FixedLimit(rho), ExpectedShows(delta), BidPrice(d1, t1)]
    log("tuned on validation: " + ", ".join(p.name for p in policies[2:]))
    return policies

"""Train the DQN agent on bootstrapped VALIDATION days.   python -m overbooking.train --steps 400000"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from overbooking.config import MODELS_DIR, RANDOM_STATE
from overbooking.data import Dataset, load_dataset
from overbooking.dqn import DQN, DQNPolicy
from overbooking.env import OBS_DIM, OverbookingEnv
from overbooking.evaluate import run_bootstrap

SELECTION_SEED = 1          # same episodes for every candidate checkpoint (common random numbers)


def train_dqn(ds: Dataset, kappa: float = 2.0, steps: int = 400_000, seed: int = RANDOM_STATE, hidden=(64, 64),
              lr: float = 1e-3, eval_every: int = 20_000, eval_episodes: int = 600, warmup: int = 5_000,
              train_every: int = 4, target_sync: int = 2_000, eps_end: float = 0.05, eps_fraction: float = 0.4,
              shaping: bool = True, log=print) -> tuple[dict, list[dict]]:
    """Returns (best network weights by validation profit, training history)."""
    env = OverbookingEnv(ds.days["val"], ds.capacity, ds.forecaster, kappa=kappa, mode="bootstrap", shaping=shaping,
                         use_calibration=ds.use_calibration)
    agent = DQN(OBS_DIM, hidden=hidden, lr=lr, seed=seed)
    obs, _ = env.reset(seed=seed)
    best_state, best_score, history, t0 = agent.state(), -np.inf, [], time.time()

    for step in range(1, steps + 1):
        eps = max(eps_end, 1.0 - (1.0 - eps_end) * step / (eps_fraction * steps))
        action = agent.act(obs, eps)
        next_obs, reward, terminated, _, _ = env.step(action)
        agent.buffer.add(obs, action, reward, next_obs, float(terminated))
        obs = env.reset()[0] if terminated else next_obs
        if step > warmup and step % train_every == 0:
            agent.update()
        if step % target_sync == 0:
            agent.sync_target()
        if step % eval_every == 0:
            state = agent.state()
            score = run_bootstrap(DQNPolicy(state), ds.days["val"], ds, kappa, eval_episodes, SELECTION_SEED)
            history.append({"step": step, "val_profit": round(score, 1), "epsilon": round(eps, 3)})
            if score > best_score:
                best_state, best_score = state, score
            log(f"step {step:>8,}  eps {eps:.2f}  val profit {score:8.1f}  best {best_score:8.1f}  "
                f"({time.time() - t0:.0f}s)")
    return best_state, history


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=400_000)
    parser.add_argument("--kappa", type=float, default=2.0)
    parser.add_argument("--capacity-quantile", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=RANDOM_STATE)
    parser.add_argument("--tag", default="main")
    args = parser.parse_args()

    ds = load_dataset(args.capacity_quantile)
    state, history = train_dqn(ds, kappa=args.kappa, steps=args.steps, seed=args.seed)
    MODELS_DIR.mkdir(exist_ok=True)
    out = MODELS_DIR / f"dqn_{args.tag}.npz"
    np.savez(out, **state)
    Path(MODELS_DIR / f"dqn_{args.tag}_history.json").write_text(json.dumps(
        {"kappa": args.kappa, "capacity_quantile": args.capacity_quantile, "seed": args.seed,
         "steps": args.steps, "history": history}, indent=2))
    print(f"saved {out}")


if __name__ == "__main__":
    main()

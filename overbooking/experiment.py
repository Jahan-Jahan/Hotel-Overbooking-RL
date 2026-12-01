"""One experiment = one (kappa, capacity quantile, calibration) setting.

    python -m overbooking.experiment tune   --kappa 2 --capacity-quantile 0.5
    python -m overbooking.experiment train  --kappa 2 --capacity-quantile 0.5 --seed 42
    python -m overbooking.experiment report --kappa 2 --capacity-quantile 0.5

Stages are separate so that a long run can be resumed. Everything is tuned/trained on VALIDATION days;
`report` is the only stage that touches the test period.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path

import numpy as np
import pandas as pd

from overbooking.config import FIG_DIR, MODELS_DIR, REPORTS_DIR
from overbooking.data import Dataset, load_dataset
from overbooking.dqn import DQNPolicy
from overbooking.evaluate import paired_bootstrap_ci, run_bootstrap, run_replay, tune_baselines
from overbooking.policies import AcceptAll, BidPrice, ExpectedShows, FixedLimit, NoOverbooking, Policy
from overbooking.train import SELECTION_SEED, train_dqn

TUNED = ("Fixed limit", "Expected shows", "Bid price")


def run_tag(kappa: float, quantile: float, calibrated: bool = True) -> str:
    return f"k{kappa:g}_q{quantile:g}" + ("" if calibrated else "_nocal")


def run_dir(tag: str) -> Path:
    return MODELS_DIR / "runs" / tag


# ------------------------------------------------------------------------------ stages
def stage_tune(ds: Dataset, kappa: float, out_dir: Path, episodes: int = 600) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    policies = tune_baselines(ds, kappa, episodes=episodes)
    val_profit = {p.name: run_bootstrap(p, ds.days["val"], ds, kappa, episodes, SELECTION_SEED) for p in policies}
    by_type = {p.name.split(" (")[0]: p for p in policies}
    spec = {"rho": by_type["Fixed limit"].rho, "delta": by_type["Expected shows"].delta,
            "bid_delta": by_type["Bid price"].delta, "bid_theta": by_type["Bid price"].theta,
            "val_profit": val_profit}
    (out_dir / "baselines.json").write_text(json.dumps(spec, indent=2))
    return spec


def stage_train(ds: Dataset, kappa: float, seed: int, steps: int, out_dir: Path, **kwargs) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    state, history = train_dqn(ds, kappa=kappa, steps=steps, seed=seed, **kwargs)
    np.savez(out_dir / f"dqn_seed{seed}.npz", **state)
    (out_dir / f"history_seed{seed}.json").write_text(json.dumps(history))


def load_baselines(spec: dict) -> list[Policy]:
    return [NoOverbooking(), AcceptAll(), FixedLimit(spec["rho"]), ExpectedShows(spec["delta"]),
            BidPrice(spec["bid_delta"], spec["bid_theta"])]


def stage_report(ds: Dataset, kappa: float, tag: str, out_dir: Path, figures: bool = True) -> dict:
    spec = json.loads((out_dir / "baselines.json").read_text())
    baselines = load_baselines(spec)
    seeds = sorted(int(p.stem.removeprefix("dqn_seed")) for p in out_dir.glob("dqn_seed*.npz"))
    if not seeds:
        raise SystemExit(f"No trained agent in {out_dir}. Run the 'train' stage first.")
    test = ds.days["test"]

    runs = {p.name: run_replay(p, test, ds, kappa) for p in baselines}
    seed_runs = {s: run_replay(DQNPolicy.load(out_dir / f"dqn_seed{s}.npz"), test, ds, kappa) for s in seeds}
    oracle = next(iter(runs.values()))["oracle"].to_numpy()

    # The strongest baseline is chosen by VALIDATION profit (never by test profit).
    strongest = max((p for p in baselines if p.name.split(" (")[0] in TUNED), key=lambda p: spec["val_profit"][p.name]).name
    dqn_daily = np.mean([r["profit"].to_numpy() for r in seed_runs.values()], axis=0)   # average over seeds, per day
    ref_daily = runs[strongest]["profit"].to_numpy()

    def summary(name, daily, frame):
        return {"policy": name, "profit_per_day": float(daily.mean()), "pct_of_oracle": float(100 * daily.mean() / oracle.mean()),
                "walked_per_day": float(frame["walked"].mean()), "empty_rooms_per_day": float(frame["empty_rooms"].mean()),
                "accepted_per_day": float(frame["accepted"].mean())}

    table = [summary(n, r["profit"].to_numpy(), r) for n, r in runs.items()]
    seed_profit = {s: float(r["profit"].mean()) for s, r in seed_runs.items()}
    mean_frame = pd.concat(seed_runs.values()).groupby(level=0).mean(numeric_only=True)
    table.append(summary(f"DQN agent (mean of {len(seeds)} seeds)", dqn_daily, mean_frame))
    diff, lo, hi = paired_bootstrap_ci(dqn_daily - ref_daily)
    per_hotel = {h: float((dqn_daily - ref_daily)[(runs[strongest]["hotel"] == h).to_numpy()].mean())
                 for h in sorted(set(runs[strongest]["hotel"]))}
    # honest comparison: against EVERY baseline, not only the one chosen by validation
    vs_all = {}
    for name, frame in runs.items():
        m, low, high = paired_bootstrap_ci(dqn_daily - frame["profit"].to_numpy())
        vs_all[name] = {"mean": m, "ci95": [low, high],
                        "seeds_better": int(sum(r["profit"].mean() > frame["profit"].mean() for r in seed_runs.values()))}
    result = {
        "tag": tag, "kappa": kappa, "capacity": ds.capacity, "calibrated": ds.use_calibration,
        "test_days": len(test), "oracle_profit_per_day": float(oracle.mean()), "table": table,
        "strongest_baseline_by_validation": strongest, "baseline_params": {k: v for k, v in spec.items() if k != "val_profit"},
        "dqn_seed_profit_per_day": seed_profit,
        "dqn_seed_mean_sd": [float(np.mean(list(seed_profit.values()))), float(np.std(list(seed_profit.values())))],
        "dqn_minus_strongest": {"mean": diff, "ci95": [lo, hi], "per_hotel": per_hotel},
        "dqn_minus_each_baseline": vs_all, "n_seeds": len(seeds),
    }
    (REPORTS_DIR).mkdir(exist_ok=True)
    (REPORTS_DIR / f"results_{tag}.json").write_text(json.dumps(result, indent=2))
    if figures:
        _figures(tag, table, oracle.mean(), out_dir, spec)
    return result


def _figures(tag: str, table: list[dict], oracle: float, out_dir: Path, spec: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    names = [t["policy"].replace(" (", "\n(") for t in table]
    bars = ax.bar(names, [t["profit_per_day"] for t in table], color=["#bbbbbb"] * 2 + ["#6a9fd4"] * 3 + ["#d4733a"])
    for bar, t in zip(bars, table):                     # label every bar: honest about how close the top ones are
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() - 90,
                f"{t['profit_per_day']:,.0f}\n{t['pct_of_oracle']:.1f}%", ha="center", va="top", fontsize=8,
                color="white", fontweight="bold")
    ax.axhline(oracle, color="k", ls="--", lw=1, label=f"Oracle (hindsight, unattainable): {oracle:,.0f}")
    ax.set_ylim(0, oracle * 1.12)                       # axis starts at 0: no exaggerated differences
    ax.set(title=f"Mean profit per hotel-day, test period ({tag})", ylabel="profit")
    ax.legend(loc="lower right", fontsize=8)
    plt.setp(ax.get_xticklabels(), fontsize=7)
    fig.tight_layout(); fig.savefig(FIG_DIR / f"{tag}_profit.png", dpi=130); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    for path in sorted(out_dir.glob("history_seed*.json")):
        h = json.loads(path.read_text())
        ax.plot([x["step"] for x in h], [x["val_profit"] for x in h], label=path.stem.replace("history_", ""))
    for name, value in spec["val_profit"].items():
        if name.split(" (")[0] in TUNED:
            ax.axhline(value, ls=":", lw=1, color={"Fixed limit": "#999999", "Expected shows": "#2a7f62",
                                                   "Bid price": "#7a4fa3"}[name.split(" (")[0]],
                       label=name.split(" (")[0] + " (tuned)")
    ax.set(title="DQN on validation days vs tuned baselines (dotted)", xlabel="training steps", ylabel="mean profit per day")
    ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(FIG_DIR / f"{tag}_learning.png", dpi=130); plt.close(fig)


# ------------------------------------------------------------------------------ CLI
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["tune", "train", "report"])
    parser.add_argument("--kappa", type=float, default=2.0)
    parser.add_argument("--capacity-quantile", type=float, default=0.5)
    parser.add_argument("--no-calibration", action="store_true")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42], help="training seeds (train stage)")
    parser.add_argument("--steps", type=int, default=400_000)
    args = parser.parse_args()

    ds = dataclasses.replace(load_dataset(args.capacity_quantile), use_calibration=not args.no_calibration)
    tag = run_tag(args.kappa, args.capacity_quantile, ds.use_calibration)
    out_dir = run_dir(tag)
    if args.stage == "tune":
        print(json.dumps(stage_tune(ds, args.kappa, out_dir), indent=2))
    elif args.stage == "train":
        for seed in args.seeds:
            stage_train(ds, args.kappa, seed, args.steps, out_dir)
            print(f"saved {out_dir / f'dqn_seed{seed}.npz'}")
    else:
        result = stage_report(ds, args.kappa, tag, out_dir)
        print(pd.DataFrame(result["table"]).round(1).to_string(index=False))
        print("\nDQN minus each baseline (profit per day, paired 95% CI over test days):")
        for name, v in result["dqn_minus_each_baseline"].items():
            print(f"  {name:32s} {v['mean']:+8.1f}  [{v['ci95'][0]:+7.1f}, {v['ci95'][1]:+7.1f}]   seeds better: {v['seeds_better']}/{result['n_seeds']}")
        print("strongest baseline chosen on validation:", result["strongest_baseline_by_validation"])


if __name__ == "__main__":
    main()

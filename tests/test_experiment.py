import json

import dataclasses
import pytest

from overbooking import experiment
from overbooking.summary import render_summary


def test_pipeline_tune_train_report_on_synthetic_data(world, tmp_path, monkeypatch):
    monkeypatch.setattr(experiment, "REPORTS_DIR", tmp_path / "reports")
    monkeypatch.setattr(experiment, "FIG_DIR", tmp_path / "figures")
    run = tmp_path / "run"

    spec = experiment.stage_tune(world, 2.0, run, episodes=15)
    assert {"rho", "delta", "bid_delta", "bid_theta", "val_profit"} <= set(spec)
    for seed in (0, 1):
        experiment.stage_train(world, 2.0, seed, steps=2_000, out_dir=run, eval_every=1_000, eval_episodes=15,
                               warmup=300, log=lambda *a: None)
    result = experiment.stage_report(world, 2.0, "k2_q0.5", run)

    assert len(result["table"]) == 6 and result["n_seeds"] == 2 and result["test_days"] == len(world.days["test"])
    assert result["strongest_baseline_by_validation"] in spec["val_profit"]            # chosen on validation
    assert set(result["dqn_minus_each_baseline"]) == {t["policy"] for t in result["table"][:5]}
    lo, hi = result["dqn_minus_strongest"]["ci95"]
    assert lo <= result["dqn_minus_strongest"]["mean"] <= hi
    assert all(t["profit_per_day"] <= result["oracle_profit_per_day"] + 1e-9 for t in result["table"])
    assert (tmp_path / "reports" / "results_k2_q0.5.json").exists()
    assert (tmp_path / "figures" / "k2_q0.5_profit.png").exists() and (tmp_path / "figures" / "k2_q0.5_learning.png").exists()

    text = render_summary([json.loads((tmp_path / "reports" / "results_k2_q0.5.json").read_text())])
    assert "Main setting" in text and "DQN minus each baseline" in text


def test_report_without_a_trained_agent_explains_what_to_do(world, tmp_path):
    experiment.stage_tune(world, 2.0, tmp_path, episodes=10)
    with pytest.raises(SystemExit, match="train"):
        experiment.stage_report(world, 2.0, "x", tmp_path, figures=False)


def test_run_tags():
    assert experiment.run_tag(2.0, 0.5) == "k2_q0.5" and experiment.run_tag(4, 0.3, calibrated=False) == "k4_q0.3_nocal"

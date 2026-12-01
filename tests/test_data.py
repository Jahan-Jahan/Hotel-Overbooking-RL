import numpy as np
import pandas as pd
import pytest

from overbooking.data import (HOTELS, Forecaster, calibrate_capacity, calibration_ratios, load_dataset)
from tests.conftest import make_day, make_history


def test_forecaster_remaining_requests_shrinks_towards_the_arrival_date():
    fc = Forecaster(make_history())
    leads = [300, 150, 60, 20, 5, 0]
    remaining = [fc.remaining_requests("City Hotel", 3, lead) for lead in leads]
    assert all(a >= b for a, b in zip(remaining, remaining[1:]))             # fewer requests left later on
    assert remaining[0] <= fc.requests_per_day[("City Hotel", 3)] + 1e-9
    assert remaining[-1] == 0.0                                               # nothing arrives after lead 0


def test_forecaster_falls_back_for_months_without_history():
    fc = Forecaster(make_history(days=20))                                    # only March in the history
    assert fc.requests_per_day[("City Hotel", 9)] == pytest.approx(fc.requests_per_day[("City Hotel", 3)])


def _scored(days: int = 40) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    rows = []
    for d in pd.date_range("2017-03-01", periods=days):
        for _ in range(30):
            p = rng.uniform(0.1, 0.5)
            rows.append({"hotel": "City Hotel", "arrival_date": d, "p_cancel": p, "is_canceled": int(rng.random() < min(1, p * 1.5))})
    return pd.DataFrame(rows)


def test_calibration_ratio_uses_only_days_before_the_date():
    scored = _scored()
    base = calibration_ratios(scored)
    target = pd.Timestamp("2017-03-20")
    changed = scored.copy()
    later = changed["arrival_date"] >= target                                 # rewrite today and the future
    changed.loc[later, "is_canceled"] = 1 - changed.loc[later, "is_canceled"]
    assert calibration_ratios(changed)[("City Hotel", target)] == pytest.approx(base[("City Hotel", target)])
    assert calibration_ratios(changed)[("City Hotel", pd.Timestamp("2017-03-25"))] != pytest.approx(
        base[("City Hotel", pd.Timestamp("2017-03-25"))])                    # but later dates do see it


def test_calibration_ratio_is_neutral_without_history_and_tracks_underprediction():
    ratios = calibration_ratios(_scored())
    assert ratios[("City Hotel", pd.Timestamp("2017-03-01"))] == 1.0         # first day: no information
    assert ratios[("City Hotel", pd.Timestamp("2017-04-05"))] > 1.1          # outcomes ran 1.5x the predictions
    assert all(0.5 <= r <= 2.0 for r in ratios.values())


def test_capacity_is_a_quantile_of_daily_shows():
    rng = np.random.default_rng(0)
    days = [make_day(h, f"2017-03-{d:02d}", rng) for h in HOTELS for d in range(1, 21)]
    shows = {h: [int((x.canceled == 0).sum()) for x in days if x.hotel == h] for h in HOTELS}
    cap = calibrate_capacity(days, 0.5)
    assert all(cap[h] == int(round(np.median(shows[h]))) for h in HOTELS)
    assert all(calibrate_capacity(days, 0.3)[h] <= cap[h] <= calibrate_capacity(days, 0.7)[h] for h in HOTELS)


def _bookings() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    rows, rid = [], 0
    for period, start in (("train", "2016-03-01"), ("val", "2017-03-01"), ("test", "2017-06-01")):
        for hotel in HOTELS:
            for d in pd.date_range(start, periods=10):
                for _ in range(15):
                    rows.append({"row_id": rid, "hotel": hotel, "arrival_date": d, "lead_time": int(rng.exponential(60)),
                                 "adr": 100.0, "is_canceled": int(rng.random() < 0.3), "period": period})
                    rid += 1
    return pd.DataFrame(rows)


def test_load_dataset_builds_sorted_days_and_checks_scores(tmp_path):
    bookings = _bookings()
    needed = bookings[bookings["period"] != "train"]
    scores = pd.DataFrame({"row_id": needed["row_id"], "p_cancel": 0.3})
    path = tmp_path / "scores.csv"
    scores.to_csv(path, index=False)

    ds = load_dataset(0.5, scores_path=path, bookings=bookings)
    assert len(ds.days["val"]) == 20 and len(ds.days["test"]) == 20           # 2 hotels x 10 days
    for day in ds.days["val"] + ds.days["test"]:
        assert len(day) == 15 and np.all(np.diff(day.lead) <= 0)             # earliest booking first
    assert set(ds.capacity) == set(HOTELS)

    scores.iloc[:5].to_csv(path, index=False)                                 # most bookings unscored
    with pytest.raises(RuntimeError, match="make score"):
        load_dataset(0.5, scores_path=path, bookings=bookings)


# ----------------------------------------------------------------------- real data (skipped if missing)
@pytest.mark.integration
def test_real_dataset_matches_the_ml_project():
    from overbooking.config import HOTEL_CSV, SCORES_PATH
    if not (HOTEL_CSV.exists() and SCORES_PATH.exists()):
        pytest.skip("needs the Hotel-Booking-Demand CSV and a score cache (`make score`)")
    ds = load_dataset(0.5)
    assert len(ds.days["val"]) == 184 and len(ds.days["test"]) == 184          # 92 days x 2 hotels each
    assert ds.capacity == {"City Hotel": 60, "Resort Hotel": 34}               # depends on outcomes, not on scores
    assert ds.days["val"][0].calib == 1.0
    assert all(np.all(np.diff(d.lead) <= 0) for d in ds.days["test"])

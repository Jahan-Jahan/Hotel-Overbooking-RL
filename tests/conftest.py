"""Small synthetic world so tests run without the real data or the prediction API."""
import numpy as np
import pandas as pd
import pytest

from overbooking.data import Dataset, Day, Forecaster

HOTELS = ("City Hotel", "Resort Hotel")


def make_history(seed: int = 0, days: int = 60) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for hotel in HOTELS:
        for d in pd.date_range("2016-03-01", periods=days):
            for _ in range(rng.integers(20, 40)):
                rows.append({"hotel": hotel, "arrival_date": d, "lead_time": int(rng.exponential(80)),
                             "adr": float(max(40.0, rng.normal(100, 20))), "is_canceled": int(rng.random() < 0.3)})
    return pd.DataFrame(rows)


def make_day(hotel: str, date: str, rng: np.random.Generator, n: int = 40, calib: float = 1.0) -> Day:
    lead = np.sort(rng.exponential(80, size=n).round())[::-1]
    p = rng.uniform(0.05, 0.7, size=n)
    return Day(hotel, pd.Timestamp(date), p, rng.normal(100, 20, size=n).clip(40), lead,
               (rng.random(n) < np.clip(p * 1.2, 0, 0.95)).astype(int), calib)


@pytest.fixture()
def world() -> Dataset:
    rng = np.random.default_rng(1)
    days = {"val": [make_day(h, d, rng, calib=1.1) for h in HOTELS for d in pd.date_range("2017-03-01", periods=15).astype(str)],
            "test": [make_day(h, d, rng, calib=1.2) for h in HOTELS for d in pd.date_range("2017-06-01", periods=15).astype(str)]}
    return Dataset(days=days, forecaster=Forecaster(make_history()), capacity={"City Hotel": 18, "Resort Hotel": 14})

"""Turn bookings into 'days' (one hotel, one arrival date) and build demand statistics.

A day is the unit of one episode: the booking requests for one arrival night, in the order
they arrived (longest lead time first), each with its cancellation probability from the ML
model, its ADR and what really happened (canceled or not).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from overbooking.config import SCORES_PATH
from overbooking.scoring import load_clean_bookings

HOTELS = ("City Hotel", "Resort Hotel")


@dataclass
class Day:
    hotel: str
    date: pd.Timestamp
    p: np.ndarray          # model P(cancel) for each request
    adr: np.ndarray        # price of each request
    lead: np.ndarray       # days between booking and arrival
    canceled: np.ndarray   # what really happened (0/1)
    calib: float = 1.0     # recent (actual / predicted) cancellation ratio, known before this day

    @property
    def month(self) -> int:
        return int(self.date.month)

    def __len__(self) -> int:
        return len(self.p)


class Forecaster:
    """Demand statistics from the history BEFORE the validation period (no ML probabilities, no leakage).

    A hotel knows roughly how many requests a typical day of this month brings and how they are
    spread over the booking window; both the agent and the strongest baseline get this information.
    """

    def __init__(self, history: pd.DataFrame):
        self.requests_per_day: dict[tuple[str, int], float] = {}
        self.adr_month: dict[tuple[str, int], float] = {}
        self.lead_sorted: dict[str, np.ndarray] = {}
        self.ref_adr: dict[str, float] = {}
        self.show_rate: dict[str, float] = {}
        for hotel, g in history.groupby("hotel"):
            self.lead_sorted[hotel] = np.sort(g["lead_time"].to_numpy())
            self.ref_adr[hotel] = float(g["adr"].mean())
            self.show_rate[hotel] = float(1 - g["is_canceled"].mean())
            per_day = g.groupby("arrival_date").size()
            months = per_day.index.month
            for m in range(1, 13):
                sel = per_day[months == m]
                # months without history fall back to the overall average
                self.requests_per_day[(hotel, m)] = float(sel.mean()) if len(sel) else float(per_day.mean())
                gm = g[g["arrival_date"].dt.month == m]
                self.adr_month[(hotel, m)] = float(gm["adr"].mean()) if len(gm) else self.ref_adr[hotel]

    def remaining_requests(self, hotel: str, month: int, lead: float) -> float:
        """Expected number of requests still to come after one with this lead time."""
        leads = self.lead_sorted[hotel]
        frac_later = np.searchsorted(leads, lead, side="left") / len(leads)   # P(L < lead)
        return self.requests_per_day[(hotel, month)] * float(frac_later)


@dataclass
class Dataset:
    days: dict[str, list[Day]]            # "val" / "test"
    forecaster: Forecaster
    capacity: dict[str, int]
    use_calibration: bool = True          # correct model probabilities with the recent actual/predicted ratio


CALIB_WINDOW_DAYS = 21
CALIB_PRIOR_BOOKINGS = 20      # shrinkage: behaves like 20 extra bookings that were predicted exactly right


def calibration_ratios(scored: pd.DataFrame, window: int = CALIB_WINDOW_DAYS,
                       prior: float = CALIB_PRIOR_BOOKINGS) -> dict[tuple[str, pd.Timestamp], float]:
    """For each (hotel, arrival date): actual / predicted cancellations over the previous `window` days.

    Only days strictly BEFORE the date are used. A booking's outcome is known by its arrival date, so
    this is information a hotel really has when it decides. Shrunk towards 1 when there is little data.
    """
    out = {}
    for hotel, g in scored.groupby("hotel"):
        daily = g.groupby("arrival_date").agg(actual=("is_canceled", "sum"), expected=("p_cancel", "sum"))
        daily = daily.reindex(pd.date_range(daily.index.min(), daily.index.max()), fill_value=0.0)
        actual = daily["actual"].shift(1).rolling(window, min_periods=1).sum().fillna(0.0)
        expected = daily["expected"].shift(1).rolling(window, min_periods=1).sum().fillna(0.0)
        ratio = ((actual + prior) / (expected + prior)).clip(0.5, 2.0)
        out.update({(hotel, d): float(r) for d, r in ratio.items()})
    return out


def _build_days(df: pd.DataFrame, scores: pd.Series, calib: dict) -> list[Day]:
    days = []
    for (hotel, date), g in df.groupby(["hotel", "arrival_date"], sort=True):
        g = g.sort_values("lead_time", ascending=False, kind="stable")
        days.append(Day(hotel, pd.Timestamp(date), scores.loc[g["row_id"]].to_numpy(dtype=float),
                        g["adr"].to_numpy(dtype=float), g["lead_time"].to_numpy(dtype=float),
                        g["is_canceled"].to_numpy(dtype=int), calib.get((hotel, pd.Timestamp(date)), 1.0)))
    return days


def calibrate_capacity(val_days: list[Day], quantile: float) -> dict[str, int]:
    """Hotel size is not in the data. Stylised assumption: capacity = the `quantile` of the number of
    guests who actually showed up per day in the validation period (0.5 = a hotel sized for a median day)."""
    out = {}
    for hotel in HOTELS:
        shows = [int((d.canceled == 0).sum()) for d in val_days if d.hotel == hotel]
        out[hotel] = max(1, int(round(np.quantile(shows, quantile))))
    return out


def load_dataset(capacity_quantile: float = 0.5, scores_path=SCORES_PATH, bookings: pd.DataFrame | None = None) -> Dataset:
    bookings = load_clean_bookings() if bookings is None else bookings
    scores = pd.read_csv(scores_path).set_index("row_id")["p_cancel"]
    need = bookings[bookings["period"].isin(["val", "test"])]
    missing = set(need["row_id"]) - set(scores.index)
    if missing:
        raise RuntimeError(f"{len(missing):,} val/test bookings have no score yet. Run `make score` first.")
    scored = need.assign(p_cancel=scores.loc[need["row_id"]].to_numpy())
    calib = calibration_ratios(scored)
    days = {p: _build_days(bookings[bookings["period"] == p], scores, calib) for p in ("val", "test")}
    return Dataset(days=days, forecaster=Forecaster(bookings[bookings["period"] == "train"]),
                   capacity=calibrate_capacity(days["val"], capacity_quantile))

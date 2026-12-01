"""Cancellation probabilities for the bookings, obtained from the Hotel-Booking-Demand prediction API.

The reinforcement-learning project does not import the other project's code or model file: it only
talks to its HTTP API (a stable contract). Scores are cached, so the slow step runs once.
"""
from __future__ import annotations

import csv
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import numpy as np
import pandas as pd

from overbooking.config import HOTEL_CSV, MONTH_TO_NUM, PREDICT_API_URL, SCORES_PATH, TEST_START, VAL_START

# Fields accepted by the prediction API (same 26 as the model's training features).
API_FIELDS = [
    "hotel", "lead_time", "arrival_date_year", "arrival_date_month", "arrival_date_day_of_month",
    "stays_in_weekend_nights", "stays_in_week_nights", "adults", "children", "babies", "meal", "country",
    "market_segment", "distribution_channel", "is_repeated_guest", "previous_cancellations",
    "previous_bookings_not_canceled", "reserved_room_type", "booking_changes", "deposit_type", "agent",
    "company", "customer_type", "adr", "required_car_parking_spaces", "total_of_special_requests",
]


def load_clean_bookings(csv_path: Path = HOTEL_CSV) -> pd.DataFrame:
    """Same cleaning as Hotel-Booking-Demand: drop exact duplicates, zero-guest rows, negative ADR.

    `row_id` is the row number in the original CSV, a stable key for the score cache.
    """
    if not Path(csv_path).exists():
        raise FileNotFoundError(
            f"Dataset not found at {csv_path}. Set HOTEL_CSV in .env to the hotel_bookings.csv of the "
            f"Hotel-Booking-Demand project.")
    raw = pd.read_csv(csv_path)
    raw.index.name = "row_id"
    df = raw.drop_duplicates()
    guests = df["adults"] + df["children"].fillna(0) + df["babies"]
    df = df[(guests > 0) & (df["adr"] >= 0)].copy()
    df["arrival_date"] = pd.to_datetime(dict(
        year=df["arrival_date_year"], month=df["arrival_date_month"].map(MONTH_TO_NUM),
        day=df["arrival_date_day_of_month"]))
    df["period"] = np.where(df["arrival_date"] < VAL_START, "train",
                            np.where(df["arrival_date"] < TEST_START, "val", "test"))
    return df.sort_values(["arrival_date"], kind="stable").reset_index()


def to_payload(row: pd.Series) -> dict:
    """One CSV row -> API JSON. Missing values are omitted (API defaults), except `country`,
    where the model was trained with the explicit category 'missing'."""
    payload = {}
    for field in API_FIELDS:
        value = row[field]
        if field == "country" and pd.isna(value):
            value = "missing"
        if pd.isna(value):
            continue
        payload[field] = value.item() if hasattr(value, "item") else value
    return payload


def _score_one(client: httpx.Client, url: str, row_id: int, payload: dict) -> tuple[int, float]:
    response = client.post(f"{url}/predict", json=payload)
    response.raise_for_status()
    return row_id, float(response.json()["cancel_probability"])


def score_bookings(df: pd.DataFrame, api_url: str = PREDICT_API_URL, cache_path: Path = SCORES_PATH,
                   workers: int = 8, limit: int | None = None, chunk: int = 500, verbose: bool = True,
                   client: httpx.Client | None = None) -> pd.DataFrame:
    """Score `df` rows through the API, resuming from `cache_path`. Returns the full cache as a frame."""
    cache_path = Path(cache_path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    done = set(pd.read_csv(cache_path)["row_id"]) if cache_path.exists() else set()
    todo = df[~df["row_id"].isin(done)]
    if limit is not None:
        todo = todo.head(limit)
    if not cache_path.exists():
        cache_path.write_text("row_id,p_cancel\n")

    # trust_env=False: a system proxy/VPN must not intercept calls to a local API (it answers 503).
    client = client or httpx.Client(timeout=30, trust_env=False)
    with client, ThreadPoolExecutor(workers) as pool, cache_path.open("a", newline="") as fh:
        writer = csv.writer(fh)
        for start in range(0, len(todo), chunk):
            part = todo.iloc[start:start + chunk]
            futures = [pool.submit(_score_one, client, api_url, int(row["row_id"]), to_payload(row))
                       for _, row in part.iterrows()]
            for future in futures:
                writer.writerow(future.result())
            fh.flush()
            if verbose:
                print(f"scored {min(start + chunk, len(todo)):,}/{len(todo):,}", flush=True)
    return pd.read_csv(cache_path)


def main() -> None:
    """python -m overbooking.scoring [--limit N] [--workers 8]  (scores the validation and test bookings)"""
    import argparse

    parser = argparse.ArgumentParser(description="Score val/test bookings with the prediction API")
    parser.add_argument("--limit", type=int, help="score only N bookings (smoke test)")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    df = load_clean_bookings()
    needed = df[df["period"].isin(["val", "test"])]
    scored = score_bookings(needed, limit=args.limit, workers=args.workers)
    print(f"{len(scored):,} of {len(needed):,} val/test bookings scored -> {SCORES_PATH}")


if __name__ == "__main__":
    main()

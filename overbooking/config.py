"""Paths, constants and the default economic assumptions."""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")

# Raw dataset of the Hotel-Booking-Demand project (set HOTEL_CSV in .env if your folders differ).
HOTEL_CSV = Path(os.getenv("HOTEL_CSV", ROOT.parent / "Hotel-Booking-Demand" / "data" / "hotel_bookings.csv"))
# Prediction API of the same project (cancellation probabilities come from there).
PREDICT_API_URL = os.getenv("PREDICT_API_URL", "http://localhost:8000")

SCORES_PATH = ROOT / "data" / "scored_bookings.csv"      # cache: p(cancel) for the val/test bookings
REPORTS_DIR = ROOT / "reports"
FIG_DIR = REPORTS_DIR / "figures"
MODELS_DIR = ROOT / "models"

# The ML model of Hotel-Booking-Demand was trained on arrivals before VAL_START. Probabilities for
# those rows are IN-SAMPLE (AUC 0.91 vs 0.87/0.84 out of sample), so they are never used as decision
# inputs: the agent is trained and tuned on the validation period and evaluated on the test period.
VAL_START = "2017-03-01"
TEST_START = "2017-06-01"

MONTH_TO_NUM = {m: i for i, m in enumerate(
    ["January", "February", "March", "April", "May", "June", "July", "August", "September",
     "October", "November", "December"], start=1)}

RANDOM_STATE = 42

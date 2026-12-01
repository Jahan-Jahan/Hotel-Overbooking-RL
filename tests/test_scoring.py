import json

import httpx
import numpy as np
import pandas as pd
import pytest

from overbooking.scoring import API_FIELDS, load_clean_bookings, score_bookings, to_payload

ROW = {f: 1 for f in API_FIELDS} | {"hotel": "City Hotel", "country": "PRT", "agent": 9.0, "company": np.nan, "children": np.nan,
                                    "arrival_date_month": "July"}


def test_payload_omits_missing_values_but_marks_missing_country():
    payload = to_payload(pd.Series(ROW))
    assert "company" not in payload and "children" not in payload and payload["agent"] == 9.0
    assert type(payload["lead_time"]) is int                                  # plain Python types: JSON-safe
    assert to_payload(pd.Series({**ROW, "country": np.nan}))["country"] == "missing"
    json.dumps(payload)


def _mock_client(calls):
    def handler(request):
        calls.append(json.loads(request.content)["lead_time"])
        return httpx.Response(200, json={"cancel_probability": 0.25, "will_cancel": False, "threshold_used": 0.2})
    return httpx.Client(transport=httpx.MockTransport(handler))


def _frame(n):
    return pd.DataFrame([{**ROW, "row_id": i, "lead_time": 100 + i} for i in range(n)])


def test_scoring_writes_cache_and_resumes_without_rescoring(tmp_path):
    cache, calls = tmp_path / "scores.csv", []
    score_bookings(_frame(5), cache_path=cache, client=_mock_client(calls), workers=2, verbose=False, limit=3)
    assert len(calls) == 3 and len(pd.read_csv(cache)) == 3
    out = score_bookings(_frame(5), cache_path=cache, client=_mock_client(calls), workers=2, verbose=False)
    assert len(calls) == 5                                                     # only the 2 missing rows were sent
    assert sorted(out["row_id"]) == [0, 1, 2, 3, 4] and (out["p_cancel"] == 0.25).all()


def test_api_errors_are_not_swallowed(tmp_path):
    client = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(503)))
    with pytest.raises(httpx.HTTPStatusError):
        score_bookings(_frame(2), cache_path=tmp_path / "s.csv", client=client, workers=1, verbose=False)


def test_clean_bookings_follow_the_same_rules_as_the_ml_project(tmp_path):
    base = {"hotel": "City Hotel", "lead_time": 5, "arrival_date_year": 2017, "arrival_date_month": "July",
            "arrival_date_day_of_month": 1, "adults": 2, "children": 0.0, "babies": 0, "adr": 100.0, "is_canceled": 0}
    rows = [base, base,                                                        # exact duplicate
            {**base, "adults": 0},                                             # nobody staying
            {**base, "adr": -5.0},                                             # negative price
            {**base, "arrival_date_year": 2017, "arrival_date_month": "March", "adr": 90.0}]
    path = tmp_path / "bookings.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    df = load_clean_bookings(path)
    assert len(df) == 2 and list(df["period"]) == ["val", "test"]             # sorted by arrival date
    assert list(df["row_id"]) == [4, 0]                                        # stable ids = original CSV rows
    with pytest.raises(FileNotFoundError, match="HOTEL_CSV"):
        load_clean_bookings(tmp_path / "missing.csv")

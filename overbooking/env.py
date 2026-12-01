"""Gymnasium environment: overbooking decisions for one hotel and one arrival night.

Requests arrive one at a time, earliest booking first. For each one the agent decides to accept
(1) or reject (0). Nothing is observed about cancellations until the arrival night; then every
accepted booking either shows up or not. If more guests show up than there are rooms, the extra
guests are 'walked' (the hotel pays compensation and loses their revenue).

    profit = sum of ADR of the guests who stay  -  kappa * sum of ADR of the walked guests

The hotel walks its cheapest guests, so the C highest-ADR guests stay. The reward is zero until
the last request, then profit / (capacity * reference ADR), i.e. the real objective.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from overbooking.data import Day, Forecaster

OBS_DIM = 10


@dataclass
class Raw:
    """Unnormalised state, for rule-based policies (the agent only sees the normalised vector)."""
    hotel: str
    month: int
    capacity: int
    n_accepted: int
    exp_shows: float          # sum of (1 - p) over accepted bookings
    var_shows: float          # sum of p (1 - p)
    p: float                  # cancellation probability of the current request
    adr: float
    lead: float
    remaining: float          # expected number of requests still to come
    adr_month: float          # typical ADR of this hotel in this month
    show_rate: float          # historical share of bookings that show up
    adr_accepted_mean: float = 0.0   # mean ADR of the bookings accepted so far (0 if none)

    @property
    def projected_load(self) -> float:
        """Expected final shows if every remaining request were accepted."""
        return self.exp_shows + (1 - self.p) + self.remaining * self.show_rate


def settle(adr_of_shows: np.ndarray, capacity: int, kappa: float) -> tuple[float, int, int]:
    """Profit, number of guests who stay and number walked, given the ADR of everyone who showed up."""
    ordered = np.sort(adr_of_shows)[::-1]
    stay, walked = ordered[:capacity], ordered[capacity:]
    return float(stay.sum() - kappa * walked.sum()), len(stay), len(walked)


class OverbookingEnv(gym.Env):
    """mode='bootstrap': each episode resamples the requests of a random day (training, tuning).
    mode='replay': days are replayed exactly as they happened, in order (evaluation).
    reset(options={'day': day}) replays one specific day."""

    metadata: dict = {}

    def __init__(self, days: list[Day], capacity: dict[str, int], forecaster: Forecaster,
                 kappa: float = 2.0, mode: str = "bootstrap", shaping: bool = False, use_calibration: bool = True):
        assert mode in ("bootstrap", "replay")
        self.days, self.capacity, self.fc, self.kappa, self.mode = days, capacity, forecaster, kappa, mode
        self.shaping, self.use_calibration = shaping, use_calibration
        self.observation_space = spaces.Box(-10.0, 10.0, shape=(OBS_DIM,), dtype=np.float32)
        self.action_space = spaces.Discrete(2)
        self._next_day = 0
        self.day: Day | None = None

    # ------------------------------------------------------------------ helpers
    def _raw(self) -> Raw:
        d, i, h = self.day, self.i, self.day.hotel
        return Raw(hotel=h, month=d.month, capacity=self.C, n_accepted=self.n_acc, exp_shows=self.exp_shows,
                   var_shows=self.var_shows, p=float(self.p[i]), adr=float(self.adr[i]), lead=float(self.lead[i]),
                   remaining=self.fc.remaining_requests(h, d.month, float(self.lead[i])),
                   adr_month=self.fc.adr_month[(h, d.month)], show_rate=self.fc.show_rate[h],
                   adr_accepted_mean=self.adr_sum / self.n_acc if self.n_acc else 0.0)

    def _obs(self, raw: Raw) -> np.ndarray:
        """Only RELATIVE quantities (to capacity and to the typical price of the month): absolute levels
        and month encodings do not transfer from the spring validation days to the summer test days."""
        C = raw.capacity
        acc_price = raw.adr_accepted_mean / raw.adr_month if raw.n_accepted else 1.0
        return np.array([
            np.log1p(raw.lead) / np.log1p(500),     # how early in the booking window
            raw.remaining / C,                      # forecast demand still to come
            raw.n_accepted / C,
            raw.exp_shows / C,
            np.sqrt(raw.var_shows) / 10,            # uncertainty about the number of guests
            1 - raw.p,                              # chance this booking shows up
            raw.adr / raw.adr_month,                # price relative to the month's typical price
            raw.projected_load / C,                 # expected guests if everything left were accepted
            1.0 if raw.hotel == "City Hotel" else 0.0,
            acc_price,                              # price level of what is already accepted
        ], dtype=np.float32).clip(-10, 10)

    def _potential(self) -> float:
        """Expected profit if no further booking were accepted (normal approximation of the number of
        guests who show up). Used only for reward shaping; never seen by the agent."""
        if self.n_acc == 0:
            return 0.0
        mu, sigma, C = self.exp_shows, math.sqrt(self.var_shows), self.C
        if sigma < 1e-9:
            walked = max(0.0, mu - C)
        else:
            d = (mu - C) / sigma
            cdf = 0.5 * (1.0 + math.erf(d / math.sqrt(2.0)))
            walked = (mu - C) * cdf + sigma * math.exp(-0.5 * d * d) / math.sqrt(2.0 * math.pi)
        return (self.adr_sum / self.n_acc) * ((mu - walked) - self.kappa * walked)

    # ------------------------------------------------------------------ gym API
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        if options and "day" in options:
            day, resample = options["day"], False
        elif self.mode == "replay":
            day, resample = self.days[self._next_day % len(self.days)], False
            self._next_day += 1
        else:
            day, resample = self.days[int(self.np_random.integers(len(self.days)))], True
        self.day = day
        order = np.arange(len(day))
        if resample:                                   # bootstrap the day's requests, keep arrival order
            order = self.np_random.integers(0, len(day), size=len(day))
            order = order[np.argsort(-day.lead[order], kind="stable")]
        factor = day.calib if self.use_calibration else 1.0
        # `p` is the belief the policy sees: model probability corrected by the recent actual/predicted ratio
        self.p = np.clip(day.p[order] * factor, 0.0, 0.99)
        self.adr, self.lead, self.canceled = day.adr[order], day.lead[order], day.canceled[order]
        self.C = self.capacity[day.hotel]
        self.i, self.n_acc, self.exp_shows, self.var_shows, self.adr_sum = 0, 0, 0.0, 0.0, 0.0
        self.accepted: list[int] = []
        raw = self._raw()
        return self._obs(raw), {"raw": raw}

    def step(self, action: int):
        before = self._potential() if self.shaping else 0.0
        if action == 1:
            i = self.i
            self.accepted.append(i)
            self.n_acc += 1
            self.exp_shows += 1 - self.p[i]
            self.var_shows += self.p[i] * (1 - self.p[i])
            self.adr_sum += self.adr[i]
        self.i += 1
        ref = self.fc.ref_adr[self.day.hotel]
        scale = self.C * ref
        after = self._potential() if self.shaping else 0.0

        if self.i < len(self.p):
            raw = self._raw()
            return self._obs(raw), (after - before) / scale, False, False, {"raw": raw}

        acc = np.array(self.accepted, dtype=int)
        shows = self.adr[acc][self.canceled[acc] == 0] if len(acc) else np.empty(0)
        profit, stay, walked = settle(shows, self.C, self.kappa)
        info = {"profit": profit, "stay": stay, "walked": walked, "accepted": len(acc),
                "requests": len(self.p), "empty_rooms": max(0, self.C - len(shows)), "capacity": self.C}
        # Potential-based shaping: the per-step terms telescope, so the episode return stays exactly
        # profit / scale and the optimal policy is unchanged (Ng, Harada & Russell, 1999).
        reward = (profit - after + (after - before)) / scale if self.shaping else profit / scale
        return self._obs(self._terminal_raw()), reward, True, False, info

    def _terminal_raw(self) -> Raw:
        d = self.day
        return Raw(hotel=d.hotel, month=d.month, capacity=self.C, n_accepted=self.n_acc, exp_shows=self.exp_shows,
                   var_shows=self.var_shows, p=0.0, adr=0.0, lead=0.0, remaining=0.0,
                   adr_month=self.fc.adr_month[(d.hotel, d.month)], show_rate=self.fc.show_rate[d.hotel],
                   adr_accepted_mean=self.adr_sum / self.n_acc if self.n_acc else 0.0)


def oracle_profit(day: Day, capacity: int) -> float:
    """Hindsight upper bound: knows who will cancel, accepts exactly the best `capacity` guests. Not achievable."""
    return float(np.sort(day.adr[day.canceled == 0])[::-1][:capacity].sum())

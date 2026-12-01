"""Rule-based baselines. Every policy implements act(obs, raw) -> 0 (reject) / 1 (accept)."""
from __future__ import annotations

from overbooking.env import Raw


class Policy:
    name = "policy"

    def act(self, obs, raw: Raw) -> int:
        raise NotImplementedError


class NoOverbooking(Policy):
    """First come, first served until the hotel is full."""
    name = "No overbooking"

    def act(self, obs, raw):
        return int(raw.n_accepted < raw.capacity)


class AcceptAll(Policy):
    name = "Accept everything"

    def act(self, obs, raw):
        return 1


class FixedLimit(Policy):
    """Accept until C * (1 + rho) bookings: the classic 'overbook by x%' rule."""

    def __init__(self, rho: float):
        self.rho = rho
        self.name = f"Fixed limit (+{rho:.0%})"

    def act(self, obs, raw):
        return int(raw.n_accepted < round(raw.capacity * (1 + self.rho)))


class ExpectedShows(Policy):
    """Risk-aware limit using the ML model: accept while the EXPECTED number of guests who will show
    up stays within C * (1 + delta). A booking that is likely to cancel counts for less."""

    def __init__(self, delta: float):
        self.delta = delta
        self.name = f"Expected shows (d={delta:+.2f})"

    def act(self, obs, raw):
        return int(raw.exp_shows + (1 - raw.p) <= raw.capacity * (1 + self.delta))


class BidPrice(Policy):
    """Strongest baseline, a revenue-management 'bid price' rule that uses the same information as the
    RL agent: the ML cancellation probability, the price, and the demand forecast.

    * capacity: expected shows must stay within C * (1 + delta);
    * selectivity: when forecast demand exceeds capacity ('pressure' > 0), accept only requests whose
      expected value (1 - p) * adr / typical ADR is at least theta * pressure.
    """

    def __init__(self, delta: float, theta: float):
        self.delta, self.theta = delta, theta
        self.name = f"Bid price (d={delta:+.2f}, th={theta:.2f})"

    def act(self, obs, raw):
        if raw.exp_shows + (1 - raw.p) > raw.capacity * (1 + self.delta):
            return 0
        pressure = max(0.0, raw.projected_load / raw.capacity - 1.0)
        value = (1 - raw.p) * raw.adr / raw.adr_month
        return int(value >= self.theta * pressure)

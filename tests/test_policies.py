from overbooking.env import Raw
from overbooking.policies import AcceptAll, BidPrice, ExpectedShows, FixedLimit, NoOverbooking


def raw(**kw) -> Raw:
    base = dict(hotel="City Hotel", month=7, capacity=10, n_accepted=0, exp_shows=0.0, var_shows=0.0, p=0.3,
                adr=100.0, lead=30.0, remaining=0.0, adr_month=100.0, show_rate=0.7)
    return Raw(**{**base, **kw})


def test_no_overbooking_stops_exactly_at_capacity():
    assert NoOverbooking().act(None, raw(n_accepted=9)) == 1
    assert NoOverbooking().act(None, raw(n_accepted=10)) == 0


def test_accept_all_and_fixed_limit():
    assert AcceptAll().act(None, raw(n_accepted=99)) == 1
    assert FixedLimit(0.5).act(None, raw(n_accepted=14)) == 1
    assert FixedLimit(0.5).act(None, raw(n_accepted=15)) == 0


def test_expected_shows_counts_risky_bookings_for_less():
    rule = ExpectedShows(0.0)
    assert rule.act(None, raw(exp_shows=9.5, p=0.7)) == 1      # +0.3 expected show -> 9.8 <= 10
    assert rule.act(None, raw(exp_shows=9.5, p=0.1)) == 0      # +0.9 expected show -> 10.4 > 10


def test_bid_price_with_zero_theta_is_expected_shows():
    for p, shows in [(0.1, 9.5), (0.7, 9.5), (0.3, 2.0)]:
        r = raw(exp_shows=shows, p=p, remaining=40.0)
        assert BidPrice(0.1, 0.0).act(None, r) == ExpectedShows(0.1).act(None, r)


def test_bid_price_rejects_cheap_bookings_only_when_demand_exceeds_capacity():
    cheap = dict(adr=50.0, exp_shows=3.0)
    assert BidPrice(0.5, 1.0).act(None, raw(**cheap, remaining=0.0)) == 1       # no pressure: accept
    assert BidPrice(0.5, 1.0).act(None, raw(**cheap, remaining=20.0)) == 0      # demand ~1.8x capacity: reject cheap
    assert BidPrice(0.5, 1.0).act(None, raw(adr=300.0, exp_shows=3.0, remaining=20.0)) == 1   # but accept pricey

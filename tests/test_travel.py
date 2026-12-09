from datetime import datetime

import numpy as np
import pandas as pd

from ontime.travel import fares, features, planner
from ontime.travel.journey import conformal_margin


def _trips(rows):
    frame = pd.DataFrame(rows, columns=["from_lat", "from_lon", "to_lat", "to_lon", "kind", "actual_minutes",
                                        "planned_minutes", "hour", "weekend"])
    return frame


def test_pathos_rule_matches_commute_learning():
    home, college = (12.978, 77.640), (12.941, 77.566)
    rows = [(*home, *college, "metro", 55, 50, 8, 0),     # ratio 1.1
            (*home, *college, "metro", 60, 50, 9, 0),     # 1.2
            (*home, *college, "metro", 65, 50, 18, 0),    # 1.3 (evening: not like a morning trip)
            (*home, *college, "metro", 0, 50, 8, 0)]      # the trip being planned
    factors = features.pathos_rule_factors(_trips(rows))
    assert np.isnan(factors[0]) and np.isnan(factors[1])          # fewer than 2 earlier trips
    # Two morning trips are within 2 hours of 8: their median, 1.15.
    assert abs(factors[3] - 1.15) < 1e-9


def test_pathos_rule_clamps_and_ignores_other_routes():
    a, b, far = (12.978, 77.640), (12.941, 77.566), (13.05, 77.70)
    rows = [(*a, *b, "road", 150, 50, 8, 0), (*a, *b, "road", 160, 50, 8, 0), (*a, *far, "road", 50, 50, 8, 0),
            (*a, *b, "road", 0, 50, 8, 0)]
    assert features.pathos_rule_factors(_trips(rows))[3] == 2.0    # held at twice


def test_conformal_margin_covers_level():
    rng = np.random.default_rng(0)
    scores = rng.normal(0, 1, 2000)
    margin = conformal_margin(scores)
    assert abs((scores <= margin).mean() - 0.9) < 0.01
    weights = np.r_[np.ones(1000) * 0.01, np.ones(1000)]          # recent half dominates
    shifted = np.r_[rng.normal(5, 1, 1000), rng.normal(0, 1, 1000)]
    assert conformal_margin(shifted, weights) < 3


def test_planner_offers_sensible_ways():
    options = planner.plan((12.978, 77.640, "Home"), (12.941, 77.566, "College"), datetime(2026, 11, 23, 8, 20))
    kinds = {o.kind for o in options}
    assert {"road", "metro"} <= kinds
    for o in options:
        assert 20 < o.planned_minutes < 120 and o.fare > 0
    metro = next(o for o in options if o.kind == "metro")
    assert metro.legs[1].mode == "metro" and metro.legs[1].stations > 0
    assert 5 < metro.legs[1].km < 15                              # track distance, not minutes in disguise


def test_pathos_fare_factor_is_median_of_last_ten():
    fares_paid = np.array([110, 120, 130, 140, 150.0])
    estimates = np.full(5, 100.0)
    factors = fares.pathos_fare_factors(fares_paid, estimates)
    assert np.isnan(factors[2])                                   # only two receipts before the third ride
    assert abs(factors[3] - 1.2) < 1e-9                           # median of 1.1, 1.2, 1.3


def test_margins_follow_how_variable_each_kind_of_trip_is():
    """Metro keeps to a timetable, road trips don't: the conformal margin must be narrower for metro."""
    from ontime.travel import journey

    rng = np.random.default_rng(0)
    n = 160
    kind = np.where(np.arange(n) % 2 == 0, "metro", "road")
    frame = pd.DataFrame({"at": pd.date_range("2026-08-17", periods=n, freq="12h", tz="Asia/Kolkata"), "kind": kind,
                          "raining": np.zeros(n, int), "planned_minutes": 40.0, "x": rng.normal(size=n)})
    noise = np.where(kind == "metro", 0.03, 0.25)
    frame["target"] = rng.normal(0, noise)
    model = journey.fit(frame, ["x", "planned_minutes"])
    assert model.margin_for("metro|dry") < model.margin_for("road|dry")
    assert model.margin_for("bus|rain") == model.margin_for("bus|dry") == model.margin_for("pooled")   # unseen: pooled


def test_the_day_travel_log_becomes_trips_to_learn_from():
    from types import SimpleNamespace

    travel = pd.DataFrame([
        {"start": "2026-11-20T08:40:00+05:30", "end": "2026-11-20T09:22:00+05:30", "modeRaw": "bikeTaxi",
         "distanceMeters": 7600, "fromLatitude": 12.97, "fromLongitude": 77.64, "toLatitude": 12.94, "toLongitude": 77.57},
        {"start": "2026-11-20T18:00:00+05:30", "end": "2026-11-20T18:01:00+05:30", "modeRaw": "walk",      # too short
         "distanceMeters": 80, "fromLatitude": 12.94, "fromLongitude": 77.57, "toLatitude": 12.94, "toLongitude": 77.57},
        {"start": "2026-11-21T09:00:00+05:30", "end": "2026-11-21T09:40:00+05:30", "modeRaw": "metro",
         "distanceMeters": 11000, "fromLatitude": None, "fromLongitude": None, "toLatitude": 12.94, "toLongitude": 77.57},
    ])
    trips = features.journeys_from_travel(SimpleNamespace(travel=travel, commute=pd.DataFrame()))
    assert len(trips) == 1                                   # the walk is too short; the metro has no start point
    first = trips.iloc[0]
    assert first["kind"] == "road" and first["actualMinutes"] == 42 and 20 < first["plannedMinutes"] < 45


def test_rain_slows_roads_by_how_hard_it_rains():
    from ontime.travel.simulate import rain_extra

    assert rain_extra(0) == 0 and rain_extra(1) < rain_extra(5) < rain_extra(10) < rain_extra(20)
    assert rain_extra(1) <= 0.1                              # light rain barely slows traffic

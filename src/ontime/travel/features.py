"""Turns the journey log into a table a model can learn from.

One row per trip followed to the end in PathOS. The target is the log of actual over planned
minutes, the correction to the planner. Every history feature is computed from earlier trips only,
so nothing a trip couldn't have known leaks into its own prediction.
"""
from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from ..data import weather as weather_data
from ..data.pathos import PathOSExport
from ..geo import haversine_m

KINDS = ("walk", "road", "metro", "bus")
SAME_ENDS_M = 500.0          # PathOS CommuteLearning.sameEnds
AT_LEAST = 2                 # PathOS CommuteLearning.atLeast
KEPT = 200                   # PathOS CommuteLearning.kept

CALENDAR = ["holiday", "exam_week", "day_before_holiday"]
WEATHER = ["rain_mm", "rain_prev_mm", "temperature", "raining"]
TIME = ["hour_sin", "hour_cos", "weekday", "weekend", "peak", "minute_of_day"]
TRIP = ["planned_minutes", "log_planned", "straight_km", "planned_kmh"] + [f"kind_{k}" for k in KINDS]
HISTORY = ["route_prior_ratio", "route_prior_count", "kind_prior_ratio", "route_last_ratio", "same_hour_prior_ratio"]
FEATURES = TRIP + TIME + CALENDAR + WEATHER + HISTORY


def exam_days(export: PathOSExport) -> set[date]:
    """Exam weeks from the college record, when the export has them."""
    days: set[date] = set()
    weeks = (export.college or {}).get("examWeeks", []) if isinstance(export.college, dict) else []
    for start, end in weeks:
        for day in pd.date_range(start, end):
            days.add(day.date())
    return days


def holiday_days(export: PathOSExport) -> set[date]:
    holidays = export.holidays
    if not len(holidays):
        return set()
    if "isOff" in holidays:
        holidays = holidays[holidays["isOff"].fillna(True).astype(bool)]
    return set(pd.to_datetime(holidays["dayStart"]).dt.date)


STRETCH_KIND = {"walk": "walk", "metro": "metro", "bus": "bus", "road": "road", "auto": "road", "bikeTaxi": "road",
                "cab": "road", "drive": "road"}


SOURCE_RANK = {"receipt": 3, "followed": 2, "noticed": 1}


def clean_stretches(travel: pd.DataFrame) -> pd.DataFrame:
    """The day travel log, cleaned of what the phone got wrong:

    * a ride logged twice — once from the ride app's receipt, once from movement as an unnamed
      "road" stretch — overlaps in time with itself: the receipt's copy is kept (it knows the vehicle,
      the distance and the fare);
    * a "walk" faster than 8 km/h was a ride the phone took for walking: it's a trip by road."""
    s = travel.copy()
    s["start"], s["end"] = pd.to_datetime(s["start"]), pd.to_datetime(s["end"])
    s["actual"] = (s["end"] - s["start"]).dt.total_seconds() / 60
    s["km"] = s["distanceMeters"].astype(float) / 1000
    speed = s["km"] / (s["actual"].clip(lower=0.5) / 60)
    s.loc[(s["modeRaw"] == "walk") & (speed > 8), "modeRaw"] = "road"
    s["_rank"] = s.get("sourceRaw", pd.Series("noticed", index=s.index)).map(SOURCE_RANK).fillna(1)
    s = s.sort_values("start").reset_index(drop=True)
    keep: list[int] = []
    for i, row in s.iterrows():
        if keep:
            j = keep[-1]
            other = s.loc[j]
            overlap = (min(row["end"], other["end"]) - max(row["start"], other["start"])).total_seconds() / 60
            if overlap > 0.5 * max(0.5, min(row["actual"], other["actual"])):
                if (row["_rank"], row["actual"]) > (other["_rank"], other["actual"]):
                    keep[-1] = i            # the better record of the same ride replaces the other
                continue
        keep.append(i)
    return s.loc[keep].drop(columns="_rank").reset_index(drop=True)


def journeys_from_travel(export: PathOSExport) -> pd.DataFrame:
    """Every trip PathOS logged in its day travel log (a ride, a metro ride, a walk), as a journey:
    the planner's time for that mode and distance at that hour against the time it really took.
    The log fills itself as the student moves, so it holds far more trips than the journey log,
    which only gets a trip PathOS guided to its end."""
    from .midtrip import planned_leg_minutes

    travel = export.travel if hasattr(export, "travel") else pd.DataFrame()
    if travel is None or not len(travel):
        return pd.DataFrame(columns=["fromLatitude", "fromLongitude", "toLatitude", "toLongitude", "kind", "at",
                                     "plannedMinutes", "actualMinutes", "source"])
    s = clean_stretches(travel)
    for column in ("fromLatitude", "fromLongitude", "toLatitude", "toLongitude"):
        if column not in s:
            s[column] = np.nan          # older backups (and the simulator) don't say where a stretch ran
    s["kind"] = s["modeRaw"].map(STRETCH_KIND)
    keep = (s["kind"].notna() & s["actual"].between(3, 180) & (s["km"] >= 0.3)
            & s[["fromLatitude", "fromLongitude", "toLatitude", "toLongitude"]].notna().all(axis=1))
    s = s[keep]
    planned = [planned_leg_minutes({"road": "auto"}.get(k, k), km, t) for k, km, t in zip(s["kind"], s["km"], s["start"])]
    return pd.DataFrame({"fromLatitude": s["fromLatitude"], "fromLongitude": s["fromLongitude"],
                         "toLatitude": s["toLatitude"], "toLongitude": s["toLongitude"], "kind": s["kind"],
                         "at": s["start"], "plannedMinutes": planned, "actualMinutes": s["actual"],
                         "source": s.get("sourceRaw", "travel log")}).reset_index(drop=True)


def journeys(export: PathOSExport) -> pd.DataFrame:
    """All the trips to learn from: the journey log (trips PathOS guided) and the day travel log."""
    log = export.commute.copy()
    if len(log):
        log["source"] = "journey log"
    travel = journeys_from_travel(export)
    parts = [p for p in (log, travel) if len(p)]
    return pd.concat(parts, ignore_index=True).sort_values("at").reset_index(drop=True) if parts else log


def build(export: PathOSExport, hourly: pd.DataFrame | None = None) -> pd.DataFrame:
    """The modelling table for every journey: the journey log and the day travel log together."""
    trips = journeys(export)
    if not len(trips):
        raise ValueError("The export has no trips. Import a recent PathOS backup (`ontime import`) or simulate one.")
    trips = trips[(trips["plannedMinutes"] > 0) & (trips["actualMinutes"] >= 3)].sort_values("at").reset_index(drop=True)
    at = pd.to_datetime(trips["at"])
    if hourly is None:
        try:
            hourly = weather_data.history(at.min().date(), at.max().date())
        except Exception:
            hourly = pd.DataFrame()
    wx = weather_data.at(hourly, at)

    exams, holidays = exam_days(export), holiday_days(export)
    trip_days = at.dt.date
    out = pd.DataFrame({
        "at": at,
        "kind": trips["kind"].astype(str),
        "planned_minutes": trips["plannedMinutes"].astype(float),
        "actual_minutes": trips["actualMinutes"].astype(float),
        "from_lat": trips["fromLatitude"], "from_lon": trips["fromLongitude"],
        "to_lat": trips["toLatitude"], "to_lon": trips["toLongitude"],
    })
    out["log_planned"] = np.log(out["planned_minutes"])
    out["straight_km"] = haversine_m(out["from_lat"], out["from_lon"], out["to_lat"], out["to_lon"]) / 1000
    out["planned_kmh"] = out["straight_km"] / (out["planned_minutes"] / 60)
    for kind in KINDS:
        out[f"kind_{kind}"] = (out["kind"] == kind).astype(int)
    hour = at.dt.hour + at.dt.minute / 60
    out["hour"] = at.dt.hour
    out["minute_of_day"] = at.dt.hour * 60 + at.dt.minute
    out["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    out["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    out["weekday"] = at.dt.dayofweek
    out["weekend"] = (out["weekday"] >= 5).astype(int)
    out["peak"] = (((at.dt.hour >= 8) & (at.dt.hour < 11)) | ((at.dt.hour >= 17) & (at.dt.hour < 20))).astype(int)
    out["holiday"] = trip_days.map(lambda d: int(d in holidays))
    out["exam_week"] = trip_days.map(lambda d: int(d in exams))
    out["day_before_holiday"] = trip_days.map(lambda d: int((pd.Timestamp(d) + pd.Timedelta(days=1)).date() in holidays))
    out[["rain_mm", "rain_prev_mm", "temperature"]] = wx[["rain_mm", "rain_prev_mm", "temperature"]].to_numpy()
    out["raining"] = ((out["rain_mm"] > 0.3) | (out["rain_prev_mm"] > 0.3)).astype(int)
    out["target"] = np.log(out["actual_minutes"] / out["planned_minutes"])
    out = add_history(out)
    out["pathos_rule_factor"] = pathos_rule_factors(out)
    return out


def add_history(frame: pd.DataFrame) -> pd.DataFrame:
    """Route and habit features from strictly earlier trips."""
    n = len(frame)
    route_ratio = np.full(n, np.nan)
    route_count = np.zeros(n)
    kind_ratio = np.full(n, np.nan)
    route_last = np.full(n, np.nan)
    hour_ratio = np.full(n, np.nan)
    fl, fo = frame["from_lat"].to_numpy(), frame["from_lon"].to_numpy()
    tl, to = frame["to_lat"].to_numpy(), frame["to_lon"].to_numpy()
    kinds, ratios, hours = frame["kind"].to_numpy(), frame["target"].to_numpy(), frame["hour"].to_numpy()
    for i in range(n):
        if i == 0:
            continue
        prior = slice(0, i)
        same_kind = kinds[prior] == kinds[i]
        if same_kind.any():
            kind_ratio[i] = np.median(ratios[prior][same_kind])
        same_route = same_kind & (haversine_m(fl[prior], fo[prior], fl[i], fo[i]) <= SAME_ENDS_M) \
            & (haversine_m(tl[prior], to[prior], tl[i], to[i]) <= SAME_ENDS_M)
        route_count[i] = same_route.sum()
        if same_route.any():
            route_ratio[i] = np.median(ratios[prior][same_route])
            route_last[i] = ratios[prior][same_route][-1]
            near_hour = same_route & (np.abs(hours[prior] - hours[i]) <= 2)
            if near_hour.any():
                hour_ratio[i] = np.median(ratios[prior][near_hour])
    frame = frame.copy()
    frame["route_prior_ratio"] = route_ratio
    frame["route_prior_count"] = route_count
    frame["kind_prior_ratio"] = kind_ratio
    frame["route_last_ratio"] = route_last
    frame["same_hour_prior_ratio"] = hour_ratio
    return frame


def pathos_rule_factors(frame: pd.DataFrame) -> np.ndarray:
    """PathOS's current correction, `CommuteLearning.factor`, ported exactly.

    For each trip: earlier trips (the latest 200) by the same kind of way with both ends within
    500 m; of those, the ones within 2 hours of the hour and on the same kind of day (weekday or
    weekend) if there are at least two, else all of them; at least two needed; the median of
    actual over planned, held between 0.5 and 2. Nil (here NaN, i.e. no correction) otherwise.
    """
    n = len(frame)
    factors = np.full(n, np.nan)
    fl, fo = frame["from_lat"].to_numpy(), frame["from_lon"].to_numpy()
    tl, to = frame["to_lat"].to_numpy(), frame["to_lon"].to_numpy()
    kinds = frame["kind"].to_numpy()
    ratio = (frame["actual_minutes"] / frame["planned_minutes"]).to_numpy()
    hours = frame["hour"].to_numpy()
    weekend = frame["weekend"].to_numpy()
    for i in range(1, n):
        lo = max(0, i - KEPT)
        idx = np.arange(lo, i)
        same = (kinds[idx] == kinds[i]) \
            & (haversine_m(fl[idx], fo[idx], fl[i], fo[i]) <= SAME_ENDS_M) \
            & (haversine_m(tl[idx], to[idx], tl[i], to[i]) <= SAME_ENDS_M)
        same_idx = idx[same]
        if len(same_idx) == 0:
            continue
        like_now = same_idx[(np.abs(hours[same_idx] - hours[i]) <= 2) & (weekend[same_idx] == weekend[i])]
        chosen = like_now if len(like_now) >= AT_LEAST else same_idx
        if len(chosen) < AT_LEAST:
            continue
        factors[i] = float(np.clip(np.median(ratio[chosen]), 0.5, 2.0))
    return factors


def for_new_trips(trips: pd.DataFrame, history: pd.DataFrame, exams: set[date] | None = None,
                  holidays: set[date] | None = None, hourly: pd.DataFrame | None = None) -> pd.DataFrame:
    """Feature rows for trips that haven't happened yet.

    `trips` needs: at, kind, planned_minutes, from_lat, from_lon, to_lat, to_lon. History features
    are computed against `history` (a built journey table) as if each trip came right after it.
    Weather comes from `hourly` (archive or forecast) when given, else it's taken as dry.
    """
    exams, holidays = exams or set(), holidays or set()
    trips = trips.reset_index(drop=True).copy()
    at = pd.to_datetime(trips["at"])
    wx = weather_data.at(hourly if hourly is not None else pd.DataFrame(), at)
    out = trips.copy()
    out["actual_minutes"] = np.nan
    out["log_planned"] = np.log(out["planned_minutes"])
    out["straight_km"] = haversine_m(out["from_lat"], out["from_lon"], out["to_lat"], out["to_lon"]) / 1000
    out["planned_kmh"] = out["straight_km"] / (out["planned_minutes"] / 60)
    for kind in KINDS:
        out[f"kind_{kind}"] = (out["kind"] == kind).astype(int)
    hour = at.dt.hour + at.dt.minute / 60
    out["hour"] = at.dt.hour
    out["minute_of_day"] = at.dt.hour * 60 + at.dt.minute
    out["hour_sin"], out["hour_cos"] = np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24)
    out["weekday"] = at.dt.dayofweek
    out["weekend"] = (out["weekday"] >= 5).astype(int)
    out["peak"] = (((at.dt.hour >= 8) & (at.dt.hour < 11)) | ((at.dt.hour >= 17) & (at.dt.hour < 20))).astype(int)
    days = at.dt.date
    out["holiday"] = days.map(lambda d: int(d in holidays))
    out["exam_week"] = days.map(lambda d: int(d in exams))
    out["day_before_holiday"] = days.map(lambda d: int((pd.Timestamp(d) + pd.Timedelta(days=1)).date() in holidays))
    out[["rain_mm", "rain_prev_mm", "temperature"]] = wx[["rain_mm", "rain_prev_mm", "temperature"]].to_numpy()
    out["raining"] = ((out["rain_mm"] > 0.3) | (out["rain_prev_mm"] > 0.3)).astype(int)
    for column in HISTORY:
        out[column] = np.nan
    out["route_prior_count"] = 0.0
    if len(history):
        h = history
        for i, row in out.iterrows():
            same_kind = (h["kind"] == row["kind"]).to_numpy()
            ratios = h["target"].to_numpy()
            if same_kind.any():
                out.at[i, "kind_prior_ratio"] = np.median(ratios[same_kind])
            same = same_kind & (haversine_m(h["from_lat"], h["from_lon"], row["from_lat"], row["from_lon"]) <= SAME_ENDS_M) \
                & (haversine_m(h["to_lat"], h["to_lon"], row["to_lat"], row["to_lon"]) <= SAME_ENDS_M)
            out.at[i, "route_prior_count"] = float(same.sum())
            if same.any():
                out.at[i, "route_prior_ratio"] = np.median(ratios[same])
                out.at[i, "route_last_ratio"] = ratios[same][-1]
                near = same & (np.abs(h["hour"].to_numpy() - row["hour"]) <= 2)
                if near.any():
                    out.at[i, "same_hour_prior_ratio"] = np.median(ratios[near])
    return out


def pathos_factor_for(history: pd.DataFrame, trip: dict) -> float | None:
    """The PathOS rule for one new trip, given the built journey history."""
    if not len(history):
        return None
    columns = ["from_lat", "from_lon", "to_lat", "to_lon", "kind", "actual_minutes", "planned_minutes", "hour", "weekend"]
    frame = pd.concat([history[columns], pd.DataFrame([{**{c: trip.get(c) for c in columns}, "actual_minutes": 1.0}])],
                      ignore_index=True)
    factor = pathos_rule_factors(frame)[-1]
    return None if np.isnan(factor) else float(factor)

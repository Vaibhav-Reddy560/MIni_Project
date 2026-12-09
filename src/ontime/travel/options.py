"""Which way to go, and when to leave.

For a trip with a time you must arrive by, every way PathOS would plan is scored by what the
models predict for *this* student: real time (P50 and a conformal P90), real fare, CO2, the latest
time to leave so that 9 trips in 10 arrive on time, and — if you're deciding now — the chance of
being late if you set off this minute. The pick is the cheapest in money-plus-time among the ways
that keep that chance under the target, with less CO2 breaking ties.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import norm

from ..data import weather as weather_data
from . import features as F
from . import planner
from .fares import FareModel
from .journey import JourneyModel

VALUE_OF_TIME_RS_PER_MIN = 2.0     # what a minute is worth to a student, for the trade-off only
LATE_TARGET = 0.10


@dataclass
class Context:
    journey: JourneyModel
    history: pd.DataFrame            # the built journey table the models were trained on
    fares: FareModel | None = None
    exams: set | None = None
    holidays: set | None = None
    hourly: pd.DataFrame | None = None


def _fare(option: planner.Option, when: pd.Timestamp, rain_mm: float, fares: FareModel | None) -> float:
    total = 0.0
    for leg in option.legs:
        if leg.mode in planner.ROAD_VEHICLES and fares is not None:
            total += fares.predict(leg.mode, leg.km, when, rain_mm)
        else:
            total += leg.fare
    return total


def _fare_known(option: planner.Option, fares: FareModel | None) -> bool:
    """Whether every hired vehicle on this way is priced from the student's own fares."""
    if fares is None or not hasattr(fares, "basis"):
        return True
    return all(not fares.basis(leg.mode).startswith("rate card") for leg in option.legs if leg.mode in planner.ROAD_VEHICLES)


def late_probability(log_mu: float, log_sigma: float, minutes_available: float) -> float:
    """P(trip takes longer than the minutes available), with the trip time log-normal through P50/P90."""
    if minutes_available <= 0:
        return 1.0
    return float(1 - norm.cdf((np.log(minutes_available) - log_mu) / max(log_sigma, 1e-3)))


def rank(context: Context, origin, destination, arrive_by: pd.Timestamp, now: pd.Timestamp | None = None,
         late_target: float = LATE_TARGET, value_of_time: float = VALUE_OF_TIME_RS_PER_MIN) -> pd.DataFrame:
    """Every way to go, scored and sorted, with the recommended one first."""
    arrive_by = pd.Timestamp(arrive_by)
    rows = []
    for option in planner.plan(origin, destination, (arrive_by - pd.Timedelta(minutes=60)).floor("s").to_pydatetime()):
        if not option.available:
            continue
        depart = arrive_by - pd.Timedelta(minutes=60)
        for _ in range(2):   # plan, predict, re-plan at the leave-by time once
            planned = planner.plan(origin, destination, depart.floor("s").to_pydatetime())
            same = next((o for o in planned if o.name == option.name), option)
            trip = pd.DataFrame([{"at": depart, "kind": same.kind, "planned_minutes": same.planned_minutes,
                                  "from_lat": origin[0], "from_lon": origin[1], "to_lat": destination[0],
                                  "to_lon": destination[1]}])
            feats = F.for_new_trips(trip, context.history, context.exams, context.holidays, context.hourly)
            pred = context.journey.predict(feats).iloc[0]
            depart = arrive_by - pd.Timedelta(minutes=float(pred["p90"]))
        rain = float(feats["rain_mm"].iloc[0])
        fare = _fare(same, depart, rain, context.fares)
        row = {
            "way": same.name, "kind": same.kind, "vehicle": same.vehicle,
            "planned_min": round(same.planned_minutes, 1), "p50_min": round(float(pred["p50"]), 1),
            "p90_min": round(float(pred["p90"]), 1), "leave_by": depart.floor("min"),
            "fare_rs": round(fare), "co2_kg": round(same.co2_kg, 2), "raining": bool(feats["raining"].iloc[0]),
            "note": same.note, "_mu": float(pred["log_mu"]), "_sigma": float(pred["log_sigma"]),
        }
        if now is not None:
            available = (arrive_by - pd.Timestamp(now)).total_seconds() / 60
            row["late_risk_now"] = round(late_probability(row["_mu"], row["_sigma"], available), 3)
        row["score"] = fare + value_of_time * row["p50_min"]
        row["fare_known"] = _fare_known(same, context.fares)
        rows.append(row)
    table = pd.DataFrame(rows)
    if table.empty:
        return table
    feasible = table["late_risk_now"] <= late_target if "late_risk_now" in table else pd.Series(True, index=table.index)
    # A way whose fare is only the rate card's guess can't win on price: recommend among ways priced
    # from the student's own fares (when there are any).
    if table["fare_known"].any():
        feasible = feasible & table["fare_known"] if (feasible & table["fare_known"]).any() else table["fare_known"]
    if not feasible.any():
        feasible = table["late_risk_now"] == table["late_risk_now"].min()
    table["recommended"] = False
    best = table[feasible].sort_values(["score", "co2_kg"]).index[0]
    table.loc[best, "recommended"] = True
    table["why"] = ""
    table.loc[best, "why"] = _why(table, best, now is not None, late_target)
    table = table.sort_values(["recommended", "fare_known", "score"], ascending=[False, False, True]).reset_index(drop=True)
    return table.drop(columns=["_mu", "_sigma"])


def _why(table: pd.DataFrame, best, deciding_now: bool, target: float) -> str:
    """One line on why this way: the risk, what it saves or costs against the alternatives, its CO2."""
    pick = table.loc[best]
    others = table.drop(index=best)
    parts = []
    if deciding_now:
        parts.append(f"{pick['late_risk_now']:.0%} chance of being late if you leave now (target ≤ {target:.0%})")
    if len(others):
        fastest = others.loc[others["p50_min"].idxmin()]
        slower_by = pick["p50_min"] - fastest["p50_min"]
        saving = fastest["fare_rs"] - pick["fare_rs"]
        if slower_by > 1 and saving > 0:
            parts.append(f"{slower_by:.0f} min slower than {fastest['way'].lower()} but ₹{saving:.0f} cheaper")
        elif slower_by <= 1 and saving > 0:
            parts.append(f"as quick as {fastest['way'].lower()} and ₹{saving:.0f} cheaper")
        elif slower_by < -1:
            parts.append(f"{-slower_by:.0f} min quicker than {fastest['way'].lower()}")
    parts.append(f"{pick['co2_kg']:.2f} kg CO2")
    return "; ".join(parts)


def context_from(export, journeys: pd.DataFrame, journey: JourneyModel, fares: FareModel | None,
                 hourly: pd.DataFrame | None = None) -> Context:
    return Context(journey, journeys, fares, F.exam_days(export), F.holiday_days(export), hourly)


def weather_for(start, end) -> pd.DataFrame:
    try:
        return weather_data.hourly(start, end)
    except Exception:
        return pd.DataFrame()


def weather_effect(context: Context, origin, destination, kind: str, planned_minutes: float, depart: pd.Timestamp) -> dict:
    """The forecast at the time of the trip and what it does to it: the trip predicted with that
    weather against the same trip on a dry day. Rain and the hour after it are model features, so the
    difference is what the model learned rain costs (on the student's own trips once it has them)."""
    row = pd.DataFrame([{"at": depart, "kind": kind, "planned_minutes": planned_minutes, "from_lat": origin[0],
                         "from_lon": origin[1], "to_lat": destination[0], "to_lon": destination[1]}])
    feats = F.for_new_trips(row, context.history, context.exams, context.holidays, context.hourly)
    wet = context.journey.predict(feats).iloc[0]
    dry_feats = feats.copy()
    for column in ("rain_mm", "rain_prev_mm", "raining"):
        if column in dry_feats:
            dry_feats[column] = 0
    dry = context.journey.predict(dry_feats).iloc[0]
    first = feats.iloc[0]
    return {"rain_mm": float(first.get("rain_mm", 0) or 0), "rain_prev_mm": float(first.get("rain_prev_mm", 0) or 0),
            "temperature": float(first["temperature"]) if "temperature" in feats and pd.notna(first["temperature"]) else None,
            "forecast": bool(context.hourly is not None and len(context.hourly)),
            "extra_p50": float(wet["p50"] - dry["p50"]), "extra_p90": float(wet["p90"] - dry["p90"])}

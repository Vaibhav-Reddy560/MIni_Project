"""Will I be late for this session? The chance of reaching college after the first session starts.

Two ways, compared:

* **Two-step.** When the student will leave (learned from past departures from home and the day's
  first session) plus how long the trip takes (the journey model's P50/P90 for each way they
  usually go, mixed by how often they take it) give the chance that leaving plus travelling runs
  past the start, by simulation.
* **Direct.** A classifier trained straight on past late and on-time mornings, from what is known
  the night before: the day, the first session's time, the rain forecast, exam weeks and the recent
  record.

Both are judged by the Brier score (Brier, 1950) on weeks they haven't seen, against the simplest
honest forecast: the late rate so far.
"""
from __future__ import annotations

from datetime import datetime, time, timedelta

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .. import config, tracking
from ..data import weather as weather_data
from ..data.pathos import PathOSExport
from . import features as F
from . import planner
from .journey import JourneyModel

DIRECT_FEATURES = ["weekday", "first_minute", "exam_week", "rain_forecast_mm", "raining", "recent_late_rate",
                   "days_into_term", "usual_p50", "usual_p90"]
SIMULATIONS = 4000


def college_days(export: PathOSExport, hourly: pd.DataFrame | None = None) -> pd.DataFrame:
    """One row per day the student went to college: first session, when they left, when they arrived."""
    sessions = export.sessions
    if not len(sessions):
        raise ValueError("No weekly schedule in the export.")
    active = sessions[sessions.get("isActive", True).fillna(True).astype(bool)] if "isActive" in sessions else sessions
    first_by_weekday = active.groupby("weekday")["startMinutes"].min().to_dict()   # Swift weekday → minutes
    visits = export.visits
    arrivals = visits[visits["kind"] == "work"].copy() if len(visits) and "kind" in visits else pd.DataFrame()
    deps = export.departures
    if not len(arrivals) or not len(deps):
        raise ValueError("Needs departures from home and arrivals at college.")
    arrivals["arrived"] = pd.to_datetime(arrivals["arrived"])
    arrivals["day"] = arrivals["arrived"].dt.date
    first_arrival = arrivals.groupby("day")["arrived"].min()
    deps = deps.assign(date=pd.to_datetime(deps["date"]))
    deps = deps[deps["placeKindRaw"] == "home"]
    exams, holidays = F.exam_days(export), F.holiday_days(export)
    rows = []
    for day, arrived in first_arrival.items():
        swift_weekday = (pd.Timestamp(day).isoweekday() % 7) + 1
        if swift_weekday not in first_by_weekday or day in holidays:
            continue
        start = pd.Timestamp(datetime.combine(day, time()) + timedelta(minutes=int(first_by_weekday[swift_weekday])),
                             tz=config.TIMEZONE)
        left = deps[(deps["date"].dt.date == day) & (deps["date"] < arrived)]["date"]
        if not len(left):
            continue
        departure = left.max()
        rows.append({"day": day, "first_start": start, "departed": departure, "arrived": arrived,
                     "lead_minutes": (start - departure).total_seconds() / 60,
                     "travel_minutes": (arrived - departure).total_seconds() / 60,
                     "late": int(arrived > start), "late_minutes": (arrived - start).total_seconds() / 60,
                     "weekday": pd.Timestamp(day).day_of_week, "first_minute": int(first_by_weekday[swift_weekday]),
                     "exam_week": int(day in exams)})
    frame = pd.DataFrame(rows).sort_values("day").reset_index(drop=True)
    if hourly is None:
        try:
            hourly = weather_data.history(frame["day"].min(), frame["day"].max())
        except Exception:
            hourly = pd.DataFrame()
    usual = frame["first_start"] - pd.Timedelta(minutes=60)          # the forecast that matters: an hour before
    wx = weather_data.at(hourly, usual)
    frame["rain_forecast_mm"] = wx["rain_mm"].to_numpy()
    frame["raining"] = ((wx["rain_mm"] > 0.3) | (wx["rain_prev_mm"] > 0.3)).astype(int).to_numpy()
    frame["recent_late_rate"] = frame["late"].shift().rolling(10, min_periods=1).mean().fillna(0.3)
    frame["days_into_term"] = (pd.to_datetime(frame["day"]) - pd.to_datetime(frame["day"]).min()).dt.days
    return frame


def usual_ways(journeys: pd.DataFrame, to_lat: float, to_lon: float) -> dict[str, float]:
    """How often each kind of way was taken to this place: the mixture for the travel time."""
    from ..geo import haversine_m

    near = haversine_m(journeys["to_lat"], journeys["to_lon"], to_lat, to_lon) <= F.SAME_ENDS_M
    counts = journeys.loc[near, "kind"].value_counts()
    if counts.empty:
        return {"road": 1.0}
    return (counts / counts.sum()).to_dict()


def travel_distribution(model: JourneyModel, journeys: pd.DataFrame, origin, destination, depart: pd.Timestamp,
                        export: PathOSExport, hourly: pd.DataFrame | None, mix: dict[str, float]) -> list[tuple[float, float, float, str]]:
    """[(weight, log_mu, log_sigma, way)] for the student's usual ways at that time."""
    when = depart.floor("s").to_pydatetime()
    options = {o.kind: o for o in planner.plan(origin, destination, when)
               if o.available and (o.kind != "road" or o.vehicle == "auto")}
    rows = []
    for kind, weight in mix.items():
        option = options.get(kind)
        if option is None:
            continue
        rows.append({"at": depart, "kind": kind, "planned_minutes": option.planned_minutes,
                     "from_lat": origin[0], "from_lon": origin[1], "to_lat": destination[0], "to_lon": destination[1],
                     "weight": weight})
    if not rows:
        return []
    trips = pd.DataFrame(rows)
    feats = F.for_new_trips(trips, journeys, F.exam_days(export), F.holiday_days(export), hourly)
    pred = model.predict(feats)
    return [(w, mu, sigma, k) for w, mu, sigma, k in zip(trips["weight"], pred["log_mu"], pred["log_sigma"], trips["kind"])]


def two_step_probability(lead_samples: np.ndarray, travel: list[tuple[float, float, float, str]],
                         rng: np.random.Generator) -> float:
    """P(travel > lead): the trip takes longer than the time left between leaving and the start."""
    if not travel:
        return float("nan")
    weights = np.array([t[0] for t in travel])
    choice = rng.choice(len(travel), size=SIMULATIONS, p=weights / weights.sum())
    mu = np.array([t[1] for t in travel])[choice]
    sigma = np.array([t[2] for t in travel])[choice]
    minutes = np.exp(rng.normal(mu, sigma))
    leads = rng.choice(lead_samples, size=SIMULATIONS)
    return float(np.mean(minutes > leads))


def walk_forward(days: pd.DataFrame, journeys: pd.DataFrame, export: PathOSExport, origin, destination,
                 hourly: pd.DataFrame | None = None, seed: int = config.SEED, min_weeks: int = 4) -> pd.DataFrame:
    from .journey import fit as fit_journey

    rng = np.random.default_rng(seed)
    days = days.sort_values("day").reset_index(drop=True)
    week = ((pd.to_datetime(days["day"]) - pd.to_datetime(days["day"]).min()).dt.days // 7).astype(int)
    if hourly is None:
        try:
            hourly = weather_data.history(days["day"].min() - timedelta(days=1), days["day"].max())
        except Exception:
            hourly = pd.DataFrame()
    out = []
    for w in sorted(week.unique()):
        if w < min_weeks:
            continue
        train_days, test_days = days[week < w], days[week == w]
        cutoff = pd.Timestamp(test_days["day"].min(), tz=config.TIMEZONE)
        history = journeys[journeys["at"] < cutoff]
        if len(train_days) < 10 or len(history) < 20 or not len(test_days):
            continue
        model = fit_journey(history, seed=seed)
        mix = usual_ways(history, destination[0], destination[1])
        # The departure habit: how many minutes before the first session the student leaves, and
        # how much that varies from day to day.
        residual_pool = _lead_residuals(train_days)
        direct = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=0.5, max_iter=1000))
        train_x = _direct_features(train_days, model, history, export, origin, destination, hourly, mix)
        test_x = _direct_features(test_days, model, history, export, origin, destination, hourly, mix)
        if train_days["late"].nunique() > 1:
            direct.fit(train_x[DIRECT_FEATURES], train_days["late"])
            p_direct = direct.predict_proba(test_x[DIRECT_FEATURES])[:, 1]
        else:
            p_direct = np.full(len(test_days), train_days["late"].mean())
        for (_, day), (_, x), pd_ in zip(test_days.iterrows(), test_x.iterrows(), p_direct):
            expected_lead = _expected_lead(train_days, day)
            leads = expected_lead + residual_pool
            depart = day["first_start"] - pd.Timedelta(minutes=float(expected_lead))
            travel = travel_distribution(model, history, origin, destination, depart, export, hourly, mix)
            out.append({"day": day["day"], "week": w, "late": day["late"], "late_minutes": day["late_minutes"],
                        "base_rate": train_days["late"].mean(),
                        "two_step": two_step_probability(leads, travel, rng), "direct": pd_})
    return pd.DataFrame(out)


def _expected_lead(train_days: pd.DataFrame, day: pd.Series) -> float:
    """The usual gap between leaving and the first session, for this kind of day."""
    same = train_days[(train_days["exam_week"] == day["exam_week"])]
    pool = same if len(same) >= 5 else train_days
    return float(np.median(pool["lead_minutes"]))


def _lead_residuals(train_days: pd.DataFrame) -> np.ndarray:
    medians = train_days.groupby("exam_week")["lead_minutes"].transform("median")
    return (train_days["lead_minutes"] - medians).to_numpy()


def _direct_features(days: pd.DataFrame, model: JourneyModel, history: pd.DataFrame, export: PathOSExport,
                     origin, destination, hourly, mix) -> pd.DataFrame:
    rows = []
    for _, day in days.iterrows():
        depart = day["first_start"] - pd.Timedelta(minutes=60)
        travel = travel_distribution(model, history, origin, destination, depart, export, hourly, mix)
        if travel:
            w = np.array([t[0] for t in travel])
            p50 = float(np.sum(w * np.exp([t[1] for t in travel])) / w.sum())
            p90 = float(np.sum(w * np.exp([t[1] + 1.2816 * t[2] for t in travel])) / w.sum())
        else:
            p50 = p90 = np.nan
        rows.append({**{k: day[k] for k in DIRECT_FEATURES if k in day}, "usual_p50": p50, "usual_p90": p90})
    return pd.DataFrame(rows, index=days.index)


def score(predictions: pd.DataFrame) -> dict:
    y = predictions["late"].to_numpy()
    results = {}
    for column in ("base_rate", "two_step", "direct"):
        p = np.clip(predictions[column].to_numpy(dtype=float), 1e-3, 1 - 1e-3)
        entry = {"brier": float(brier_score_loss(y, p)), "log_loss": float(log_loss(y, p, labels=[0, 1]))}
        if len(np.unique(y)) > 1:
            entry["roc_auc"] = float(roc_auc_score(y, p))
        results[column] = entry
    results["late_rate_pct"] = float(y.mean() * 100)
    return results


def calibration(predictions: pd.DataFrame, column: str, bins: int = 5) -> list[dict]:
    p = predictions[column].to_numpy(dtype=float)
    edges = np.linspace(0, 1, bins + 1)
    table = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        inside = (p >= lo) & (p < hi if hi < 1 else p <= hi)
        if inside.any():
            table.append({"bin": f"{lo:.1f}-{hi:.1f}", "days": int(inside.sum()),
                          "predicted": float(p[inside].mean()), "observed": float(predictions["late"][inside].mean())})
    return table


# Below these, a score (an AUC from seven forecast days, say) would only be noise.
MIN_COLLEGE_DAYS = 40
MIN_TESTED_DAYS = 20


def run(export: PathOSExport, journeys: pd.DataFrame, source: str, seed: int = config.SEED) -> dict:
    places = export.places
    home = places[places["kindRaw"] == "home"].iloc[0]
    college = places[places["kindRaw"] == "work"].iloc[0]
    origin = (float(home["latitude"]), float(home["longitude"]), "Home")
    destination = (float(college["latitude"]), float(college["longitude"]), "College")
    days = college_days(export)
    if len(days) < MIN_COLLEGE_DAYS:
        raise ValueError(f"{len(days)} college mornings with a departure and an arrival: at least {MIN_COLLEGE_DAYS} "
                         "are needed before a test of late arrivals means anything.")
    predictions = walk_forward(days, journeys, export, origin, destination, seed=seed)
    if len(predictions) < MIN_TESTED_DAYS or "late" not in predictions:
        raise ValueError(f"{len(days)} college mornings with a departure and an arrival: not enough yet to learn "
                         "from some weeks and test on later ones (about five weeks are needed).")
    results = {"source": source, "college_days": int(len(days)), "tested_days": int(len(predictions)),
               "scores": score(predictions),
               "calibration": {c: calibration(predictions, c) for c in ("two_step", "direct")}}
    predictions.to_parquet(config.METRICS / "travel_late_walk_forward.parquet", index=False)
    with tracking.run("getting-there", "late-arrival", {"source": source, "simulations": SIMULATIONS}) as tracker:
        for name, values in results["scores"].items():
            if isinstance(values, dict):
                tracker.metrics({f"{name}.{k}": v for k, v in values.items()})
    tracking.save_metrics("travel_late", results)
    return results


def print_summary(results: dict) -> None:
    s = results["scores"]
    print(f"Late arrival — {results['source']}: {results['college_days']} college days, {results['tested_days']} "
          f"forecast walk-forward, {s['late_rate_pct']:.0f}% late")
    for name in ("base_rate", "two_step", "direct"):
        values = s[name]
        auc = f"  AUC {values['roc_auc']:.3f}" if "roc_auc" in values else ""
        print(f"  {name:10s} Brier {values['brier']:.3f}  log loss {values['log_loss']:.3f}{auc}")

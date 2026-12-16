"""Time left, mid-trip: as each leg finishes, re-predict how long the rest will take.

Learned from the day's travel stretches: for each kind of leg, how its real moving time compares
with the planner's time for that distance, and how long the waits between legs are (for the auto
to arrive, for the next train). Those are kept by mode, peak hour and rain, and sampled to give a
P50 and P90 for the rest of the trip. The baseline is what a plain planner says: the planned
minutes of the legs still to go.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .. import config, tracking
from ..data.pathos import PathOSExport
from . import planner

LONG_KM = 10.0            # a leg this long runs largely on arterial roads, faster than the city average
MAX_GAP_MIN = 12          # stretches closer than this are one trip; a longer gap is a stop, not a change of vehicle
SAMPLES = 2000


def _group(mode: str) -> str:
    return "road" if mode in planner.ROAD_VEHICLES or mode == "road" else mode


def planned_leg_minutes(mode: str, km: float, when: pd.Timestamp) -> float:
    if mode == "walk":
        return km / planner.WALK_KMH * 60
    if mode == "metro":
        return km / planner.METRO_KMH * 60
    return km / planner.road_kmh(when.hour, when.day_of_week) * 60


def legs_from(export: PathOSExport) -> pd.DataFrame:
    """Every stretch with its planned and real moving time, the wait before it, and a trip id."""
    s = export.travel
    if not len(s):
        raise ValueError("No travel stretches in the export.")
    from .features import clean_stretches

    s = clean_stretches(s)
    gap = (s["start"] - s["end"].shift()).dt.total_seconds() / 60
    s["trip"] = (gap.isna() | (gap > MAX_GAP_MIN)).cumsum()
    s["wait_before"] = np.where(s["trip"] == s["trip"].shift(), gap, np.nan)
    s["km"] = s["distanceMeters"] / 1000
    s["actual"] = (s["end"] - s["start"]).dt.total_seconds() / 60
    s["planned"] = [planned_leg_minutes(m, km, t) for m, km, t in zip(s["modeRaw"], s["km"], s["start"])]
    s["group"] = s["modeRaw"].map(_group)
    s["peak"] = (((s["start"].dt.hour >= 8) & (s["start"].dt.hour < 11)) | ((s["start"].dt.hour >= 17) & (s["start"].dt.hour < 20)))
    s["ratio"] = s["actual"] / s["planned"].clip(lower=0.5)
    return s[(s["actual"] > 0) & (s["planned"] > 0)]


class MidTrip:
    def __init__(self) -> None:
        self.ratios: dict = {}
        self.waits: dict = {}
        self.first_waits: dict = {}

    def fit(self, legs: pd.DataFrame) -> "MidTrip":
        for (group, peak), part in legs.groupby(["group", "peak"]):
            self.ratios[(group, bool(peak))] = part["ratio"].to_numpy()
        for group, part in legs[legs["km"] >= LONG_KM].groupby("group"):
            self.ratios[(group, "long")] = part["ratio"].to_numpy()
        long_all = legs.loc[legs["km"] >= LONG_KM, "ratio"].to_numpy()
        if len(long_all):
            self.ratios[("any", "long")] = long_all
        for group, part in legs.groupby("group"):
            self.ratios.setdefault((group, None), part["ratio"].to_numpy())
            waits = part["wait_before"].dropna().to_numpy()
            if len(waits):
                self.waits[group] = waits
        return self

    def _ratio_pool(self, group: str, peak: bool, km: float = 0.0) -> np.ndarray:
        if km >= LONG_KM and group != "walk":
            # A long ride uses faster roads than the city average: learn from long rides alone.
            for key in ((group, "long"), ("any", "long")):
                pool = self.ratios.get(key)
                if pool is not None and len(pool) >= 3:
                    return pool
        pool = self.ratios.get((group, peak))
        if pool is None or len(pool) < 8:
            pool = self.ratios.get((group, None), np.array([1.0]))
        return pool

    def remaining(self, legs: list[dict], index: int, elapsed_in_leg: float, now: pd.Timestamp,
                  rng: np.random.Generator | None = None, started: bool = True) -> dict:
        """legs: [{mode, km, planned}], index of the leg underway, minutes into it so far.
        `started=False` means leg `index` hasn't begun: its wait (the auto, the train) is still ahead."""
        rng = rng or np.random.default_rng(config.SEED)
        peak = bool(8 <= now.hour < 11 or 17 <= now.hour < 20)
        total = np.zeros(SAMPLES)
        current = legs[index]
        pool = self._ratio_pool(_group(current["mode"]), peak, current["km"])
        sampled = current["planned"] * rng.choice(pool, SAMPLES)
        total += np.maximum(sampled - elapsed_in_leg, 0.5)
        if not started:
            waits = self.waits.get(_group(current["mode"]))
            if waits is not None and len(waits):
                total += rng.choice(waits, SAMPLES)
        for leg in legs[index + 1:]:
            group = _group(leg["mode"])
            total += leg["planned"] * rng.choice(self._ratio_pool(group, peak, leg["km"]), SAMPLES)
            waits = self.waits.get(group)
            if waits is not None and len(waits):
                total += rng.choice(waits, SAMPLES)
        naive = max(current["planned"] - elapsed_in_leg, 0) + sum(l["planned"] for l in legs[index + 1:])
        return {"p50": float(np.median(total)), "p90": float(np.quantile(total, 0.9)), "planner": float(naive)}


def evaluate(legs: pd.DataFrame, seed: int = config.SEED) -> dict:
    """At each leg boundary of each trip in the last third of the term, predict the time left with a
    model fitted on the first two thirds; compare with the plain planner."""
    rng = np.random.default_rng(seed)
    cutoff = legs["start"].quantile(2 / 3)
    model = MidTrip().fit(legs[legs["start"] < cutoff])
    rows = []
    for _, trip in legs[legs["start"] >= cutoff].groupby("trip"):
        trip = trip.sort_values("start")
        if len(trip) < 2:
            continue
        spec = [{"mode": m, "km": k, "planned": p} for m, k, p in zip(trip["modeRaw"], trip["km"], trip["planned"])]
        end = trip["end"].iloc[-1]
        for i in range(1, len(trip)):          # just as leg i is about to start (previous one finished)
            now = trip["end"].iloc[i - 1]
            pred = model.remaining(spec, i, 0.0, now, rng, started=False)
            actual = (end - now).total_seconds() / 60
            rows.append({"actual": actual, **pred})
    frame = pd.DataFrame(rows)
    if frame.empty:
        return {"boundaries": 0}
    return {
        "boundaries": int(len(frame)),
        "mae_min": {"planner": float((frame["planner"] - frame["actual"]).abs().mean()),
                    "midtrip_p50": float((frame["p50"] - frame["actual"]).abs().mean())},
        "median_error_min": {"planner": float((frame["planner"] - frame["actual"]).abs().median()),
                             "midtrip_p50": float((frame["p50"] - frame["actual"]).abs().median())},
        "p90_coverage_pct": float((frame["actual"] <= frame["p90"]).mean() * 100),
    }


# Below this many leg boundaries a test can't tell the model from the planner; the model is still fitted
# (the planner uses it) but the last test with enough boundaries is kept as the reported result.
MIN_BOUNDARIES = 30


def run(export: PathOSExport, source: str) -> dict:
    legs = legs_from(export)
    results = {"source": source, "legs": int(len(legs)), **evaluate(legs)}
    model = MidTrip().fit(legs)
    path = config.MODELS / "travel" / "midtrip.joblib"
    path.parent.mkdir(parents=True, exist_ok=True)
    import joblib

    joblib.dump(model, path)
    if results.get("boundaries", 0) < MIN_BOUNDARIES:
        raise ValueError(f"fitted on {source}, but {results.get('boundaries', 0)} leg boundaries are too few to test "
                         f"(at least {MIN_BOUNDARIES}); the last test's results are kept.")
    with tracking.run("getting-there", "mid-trip", {"source": source}) as tracker:
        if "mae_min" in results:
            tracker.metrics({f"mae.{k}": v for k, v in results["mae_min"].items()})
            tracker.metrics({"p90_coverage_pct": results["p90_coverage_pct"]})
    tracking.save_metrics("travel_midtrip", results)
    return results

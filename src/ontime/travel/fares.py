"""What a ride will really cost, learned from Uber, Rapido and Ola receipts.

The target is log(fare / tariff), where the tariff is what the meter or the app's base price says
for the distance (PathOS's road-fares data). Baselines: the tariff itself, and PathOS's own
correction — the median fare/estimate ratio of the last 10 receipts, needing at least 3
(`ServiceMail.fareFactor`), one factor for every vehicle and every hour.
"""
from __future__ import annotations

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .. import config, tracking
from ..data import transit
from ..data import weather as weather_data
from ..data.pathos import PathOSExport

VEHICLES = ("auto", "bikeTaxi", "cab")
FEATURES = ["log_km", "km", "hour_sin", "hour_cos", "peak", "night", "weekend", "rain_mm", "raining"] + \
    [f"vehicle_{v}" for v in VEHICLES]


def build(export: PathOSExport, hourly: pd.DataFrame | None = None) -> pd.DataFrame:
    rides = export.rides
    if not len(rides):
        raise ValueError("No ride receipts in the export.")
    rides = rides[rides["fare"].notna() & rides["distanceKm"].notna() & rides["vehicleRaw"].isin(VEHICLES)].copy()
    at = pd.to_datetime(rides["startedAt"].fillna(rides["at"]) if "startedAt" in rides else rides["at"])
    rides = rides.assign(at=at).sort_values("at").reset_index(drop=True)
    at = rides["at"]
    if hourly is None:
        try:
            hourly = weather_data.history(at.min().date(), at.max().date())
        except Exception:
            hourly = pd.DataFrame()
    wx = weather_data.at(hourly, at)
    rates = transit.road_rates()
    out = pd.DataFrame({"at": at, "vehicle": rides["vehicleRaw"], "km": rides["distanceKm"].astype(float),
                        "fare": rides["fare"].astype(float)})
    out["tariff"] = [rates[v].fare(km, t.hour) for v, km, t in zip(out["vehicle"], out["km"], out["at"])]
    out["log_km"] = np.log1p(out["km"])
    hour = at.dt.hour + at.dt.minute / 60
    out["hour_sin"], out["hour_cos"] = np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24)
    out["peak"] = (((at.dt.hour >= 8) & (at.dt.hour < 11)) | ((at.dt.hour >= 17) & (at.dt.hour < 20))).astype(int)
    out["night"] = ((at.dt.hour >= 22) | (at.dt.hour < 5)).astype(int)
    out["weekend"] = (at.dt.dayofweek >= 5).astype(int)
    out["rain_mm"] = wx["rain_mm"].to_numpy()
    out["raining"] = ((wx["rain_mm"] > 0.3) | (wx["rain_prev_mm"] > 0.3)).astype(int).to_numpy()
    for v in VEHICLES:
        out[f"vehicle_{v}"] = (out["vehicle"] == v).astype(int)
    out["target"] = np.log(out["fare"] / out["tariff"])
    out["pathos_factor"] = np.nan
    for vehicle, part in out.groupby("vehicle"):
        out.loc[part.index, "pathos_factor"] = pathos_fare_factors(part["fare"].to_numpy(), part["tariff"].to_numpy())
    return out


def pathos_fare_factors(fares: np.ndarray, estimates: np.ndarray, recent: int = 10, at_least: int = 3) -> np.ndarray:
    """PathOS's `ServiceMail.fareFactor` as it stood before each ride: median of the last 10 ratios.
    (Called per vehicle by `build`.)"""
    factors = np.full(len(fares), np.nan)
    for i in range(len(fares)):
        ratios = (fares[max(0, i - recent):i] / estimates[max(0, i - recent):i])
        ratios = ratios[np.isfinite(ratios) & (ratios > 0)]
        if len(ratios) >= at_least:
            factors[i] = float(np.median(ratios))
    return factors


def models(seed: int = config.SEED) -> dict:
    return {
        "ridge": make_pipeline(SimpleImputer(), StandardScaler(), Ridge(alpha=2.0)),
        "lightgbm": lgb.LGBMRegressor(objective="regression_l1", n_estimators=250, learning_rate=0.04, num_leaves=8,
                                      min_child_samples=6, random_state=seed, verbose=-1),
    }


def walk_forward(frame: pd.DataFrame, seed: int = config.SEED, min_train: int = 25, step: int = 10) -> pd.DataFrame:
    """Train on every earlier receipt, predict the next `step`."""
    frame = frame.sort_values("at").reset_index(drop=True)
    parts = []
    for start in range(min_train, len(frame), step):
        train, test = frame.iloc[:start], frame.iloc[start:start + step]
        out = test[["at", "vehicle", "km", "fare", "tariff", "pathos_factor"]].copy()
        out["tariff_only"] = test["tariff"]
        out["pathos_rule"] = test["tariff"] * test["pathos_factor"].fillna(1.0)
        for name, model in models(seed).items():
            model.fit(train[FEATURES], train["target"])
            out[name] = test["tariff"] * np.exp(model.predict(test[FEATURES]))
        out["rule_corrected"] = RuleCorrection().fit(train).predict_frame(test)
        parts.append(out)
    return pd.concat(parts, ignore_index=True)


class RuleCorrection:
    """PathOS's rule (the tariff times the median of your last ten fare-to-tariff ratios), with a small,
    heavily regularised correction for what the rule can't see: hour, rain, distance. With few receipts
    the correction stays near zero, so it can't do much worse than the rule; with more it learns."""

    def __init__(self, alpha: float = 20.0, correct: bool = True) -> None:
        self.model = make_pipeline(SimpleImputer(), StandardScaler(), Ridge(alpha=alpha))
        self.factor = 1.0
        self.correct = correct          # False: PathOS's rule alone, no learned correction at all

    def fit(self, frame: pd.DataFrame) -> "RuleCorrection":
        factor = frame["pathos_factor"].fillna(1.0)
        self.model.fit(frame[FEATURES], np.log(frame["fare"] / (frame["tariff"] * factor)))
        # Each vehicle's own factor, from its own last ten receipts: Uber autos costing 1.4× the auto
        # tariff say nothing about bike taxis. A vehicle with fewer than 3 receipts keeps the tariff.
        self.factors = {}
        for vehicle, part in frame.groupby("vehicle"):
            ratios = (part["fare"] / part["tariff"]).tail(10)
            if len(ratios) >= 3:
                self.factors[vehicle] = float(np.median(ratios))
        self.factor = 1.0
        return self

    def predict_frame(self, frame: pd.DataFrame) -> np.ndarray:
        factor = frame["pathos_factor"].fillna(self.factor)
        return (frame["tariff"] * factor * np.exp(self.model.predict(frame[FEATURES]))).to_numpy()


USUAL = config.INTERIM / "app_state" / "usual_fares.json"


def usual_fares() -> dict:
    """What the student says they usually pay, per vehicle: {"bikeTaxi": {"fare": 98, "km": 7.6, …}}."""
    import json

    try:
        return json.loads(USUAL.read_text())
    except (OSError, ValueError):
        return {}


def save_usual_fare(vehicle: str, fare: float, km: float, note: str = "") -> None:
    import json

    saved = usual_fares()
    saved[vehicle] = {"fare": float(fare), "km": float(km), "note": note, "saved_at": pd.Timestamp.now().isoformat(timespec="seconds")}
    USUAL.parent.mkdir(parents=True, exist_ok=True)
    USUAL.write_text(json.dumps(saved, indent=1))


class FareModel:
    def __init__(self, model, n: int) -> None:
        self.model, self.trained_on = model, n

    def factor(self, vehicle: str) -> tuple[float, str]:
        """How this student's fares for a vehicle compare with the rate card, and on what evidence:
        their own receipts (3 or more), else the price they told us they usually pay, else none."""
        receipts = getattr(self.model, "factors", {}) if isinstance(self.model, RuleCorrection) else {}
        if vehicle in receipts:
            return receipts[vehicle], "your receipts"
        usual = usual_fares().get(vehicle)
        if usual:
            tariff = transit.road_rates()[vehicle].fare(usual["km"], 12)
            return usual["fare"] / tariff, "your usual price"
        return 1.0, "rate card, a guess"

    def basis(self, vehicle: str) -> str:
        return self.factor(vehicle)[1]

    def predict(self, vehicle: str, km: float, when: pd.Timestamp, rain_mm: float = 0.0) -> float:
        rate = transit.road_rates()[vehicle]
        tariff = rate.fare(km, when.hour)
        hour = when.hour + when.minute / 60
        row = {"log_km": np.log1p(km), "km": km, "hour_sin": np.sin(2 * np.pi * hour / 24),
               "hour_cos": np.cos(2 * np.pi * hour / 24),
               "peak": int(8 <= when.hour < 11 or 17 <= when.hour < 20), "night": int(when.hour >= 22 or when.hour < 5),
               "weekend": int(when.dayofweek >= 5), "rain_mm": rain_mm, "raining": int(rain_mm > 0.3)}
        row.update({f"vehicle_{v}": int(v == vehicle) for v in VEHICLES})
        x = pd.DataFrame([row])[FEATURES]
        if isinstance(self.model, RuleCorrection):
            factor, basis = self.factor(vehicle)
            if basis != "your receipts" or not getattr(self.model, "correct", True):
                return float(tariff * factor)        # the rule alone; nothing learned from other vehicles
            return float(tariff * factor * np.exp(self.model.model.predict(x)[0]))
        return float(tariff * np.exp(self.model.predict(x)[0]))

    def save(self):
        path = config.MODELS / "travel" / "fares.joblib"
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)
        return path

    @staticmethod
    def load() -> "FareModel":
        return joblib.load(config.MODELS / "travel" / "fares.joblib")


def run(frame: pd.DataFrame, source: str, seed: int = config.SEED) -> dict:
    predictions = walk_forward(frame, seed)
    results = {"source": source, "receipts": int(len(frame)), "tested": int(len(predictions)), "scores": {}}
    for column in ("tariff_only", "pathos_rule", "ridge", "lightgbm", "rule_corrected"):
        error = predictions[column] - predictions["fare"]
        results["scores"][column] = {"mae_rs": float(error.abs().mean()),
                                     "mape_pct": float((error.abs() / predictions["fare"]).mean() * 100),
                                     "bias_rs": float(error.mean())}
    by_vehicle = predictions.assign(err=(predictions["lightgbm"] - predictions["fare"]).abs()).groupby("vehicle")["err"].mean()
    results["lightgbm_mae_by_vehicle"] = by_vehicle.round(1).to_dict()
    # The fare model used for planning: PathOS's rule with a learned correction. A free model needs
    # far more receipts than one student has to beat the rule (see the scores above).
    # Until the correction beats the plain rule on receipts it hadn't seen, plan with the rule.
    corrected, rule = results["scores"]["rule_corrected"]["mae_rs"], results["scores"]["pathos_rule"]["mae_rs"]
    final = RuleCorrection(correct=corrected <= rule).fit(frame)
    results["used_for_planning"] = "rule_corrected" if corrected <= rule else "pathos_rule"
    path = FareModel(final, len(frame)).save()
    with tracking.run("getting-there", "fares", {"source": source}) as tracker:
        for name, values in results["scores"].items():
            tracker.metrics({f"{name}.{k}": v for k, v in values.items()})
        tracker.artifact(path)
    tracking.save_metrics("travel_fares", results)
    return results


def print_summary(results: dict) -> None:
    print(f"Fares — {results['source']}: {results['receipts']} receipts, {results['tested']} predicted walk-forward")
    for name, values in results["scores"].items():
        print(f"  {name:12s} MAE ₹{values['mae_rs']:6.1f}  MAPE {values['mape_pct']:5.1f}%  bias ₹{values['bias_rs']:+6.1f}")

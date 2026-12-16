"""Journey time: how long a trip will really take, and a bound you'd beat 9 times in 10.

Models predict r = log(actual / planned), the correction to the planner, so a prediction is
planned × exp(r). They are judged by walk-forward validation — train on every earlier week, test on
the next — against two baselines: the planner's time as it is, and PathOS's own median-ratio rule.

The P90 is conformal: each training trip is predicted by a model that never saw it (5 folds), the
amount it overran that prediction is kept, and the bound is the median prediction plus the 90th
percentile of those overruns. Rainy and dry trips are calibrated separately (Mondrian conformal),
and recent weeks count more (a 4-week half-life; Barber et al., 2023), because a semester drifts:
monsoon weeks overrun far more than the dry weeks after them. Quantile LightGBM is kept alongside
as `p90_raw`, for comparison — on one student's data it promises 90% and delivers about 75%.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .. import config, tracking
from . import features as F

P90 = 0.9
MIN_TRAIN_WEEKS = 4
CALIBRATION_SHARE = 0.25
LGB_PARAMS = dict(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=8,
                  subsample=0.9, subsample_freq=1, colsample_bytree=0.9, reg_lambda=1.0, verbose=-1)


def _lgb(objective: str = "regression_l1", alpha: float | None = None, seed: int = config.SEED) -> lgb.LGBMRegressor:
    params = dict(LGB_PARAMS, objective=objective, random_state=seed)
    if alpha is not None:
        params["alpha"] = alpha
    return lgb.LGBMRegressor(**params)


def point_models(seed: int = config.SEED) -> dict:
    """The ladder: simplest first."""
    return {
        "ridge": make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=3.0)),
        "random_forest": make_pipeline(SimpleImputer(strategy="median"),
                                       RandomForestRegressor(n_estimators=300, min_samples_leaf=4, random_state=seed)),
        "lightgbm": _lgb("regression_l1", seed=seed),
    }


HALF_LIFE_WEEKS = 4.0
MIN_GROUP = 10


@dataclass
class JourneyModel:
    """The fitted model used to predict: P50 and a conformal P90, both as minutes."""

    features: list[str]
    p50: object
    p90: object                      # quantile LightGBM, kept for comparison
    p90_margin: dict                 # log-ratio overrun to add to P50: {"dry": m, "rain": m}
    trained_on: int
    meta: dict = field(default_factory=dict)

    def predict(self, frame: pd.DataFrame) -> pd.DataFrame:
        X = frame[self.features]
        planned = frame["planned_minutes"].to_numpy()
        r50 = self.p50.predict(X)
        margin = np.array([self.margin_for(key) for key in group_keys(frame)])
        r90 = np.maximum(r50 + margin, r50)
        sigma = np.maximum((r90 - r50) / 1.2816, 1e-3)   # for probabilities: a log-normal through P50 and P90
        return pd.DataFrame({"p50": planned * np.exp(r50), "p90": planned * np.exp(r90),
                             "p90_raw": planned * np.exp(np.maximum(self.p90.predict(X), r50)),
                             "log_mu": np.log(planned) + r50, "log_sigma": sigma}, index=frame.index)

    def margin_for(self, key: str) -> float:
        """The log-ratio margin for a (mode|weather) group; a group never seen falls back to its
        mode's dry margin, then to the pooled one."""
        m = self.p90_margin
        return m.get(key, m.get(key.split("|")[0] + "|dry", m.get("pooled", m.get("dry", 0.0))))

    def save(self, path=None):
        path = path or config.MODELS / "travel" / "journey.joblib"
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)
        return path

    @staticmethod
    def load(path=None) -> "JourneyModel":
        return joblib.load(path or config.MODELS / "travel" / "journey.joblib")


def group_keys(frame: pd.DataFrame) -> np.ndarray:
    """Each trip's calibration group: its mode family (metro, road, walk…) and whether it rains."""
    kind = frame["kind"].astype(str).to_numpy() if "kind" in frame else np.full(len(frame), "trip")
    raining = frame["raining"].to_numpy().astype(bool) if "raining" in frame else np.zeros(len(frame), bool)
    return np.char.add(np.char.add(kind.astype(str), "|"), np.where(raining, "rain", "dry"))


SHRINK = 10.0       # trips' worth of weight the pooled spread counts for, in each group's spread


def fit(frame: pd.DataFrame, feature_list: list[str] | None = None, seed: int = config.SEED,
        folds: int = 5) -> JourneyModel:
    """Fits P50 and P90 on every row given.

    The P90 is normalised, Mondrian, cross-conformal (Papadopoulos et al., 2008; Lei et al., 2018):
    each trip's overrun is measured against a model that never saw it (5 folds); overruns are
    divided by the typical overrun of the trip's group (metro or road, rain or dry), so a metro
    ride — which keeps to a timetable — gets a narrow margin and a road trip in the rain a wide
    one; and one conformal quantile of those scaled overruns sets every group's margin. A group's
    typical overrun is shrunk towards the pooled one, so a group of five rainy trips can't swing
    its margin. Recent weeks weigh more (a 4-week half-life; Barber et al., 2023)."""
    from sklearn.model_selection import KFold

    feature_list = feature_list or F.FEATURES
    frame = frame.sort_values("at")
    X, y = frame[feature_list], frame["target"].to_numpy()
    overruns = np.empty(len(frame))
    for train_idx, held_idx in KFold(n_splits=min(folds, len(frame)), shuffle=True, random_state=seed).split(X):
        model = _lgb("regression_l1", seed=seed).fit(X.iloc[train_idx], y[train_idx])
        overruns[held_idx] = y[held_idx] - model.predict(X.iloc[held_idx])
    age_weeks = ((frame["at"].max() - frame["at"]).dt.days / 7).to_numpy()
    weights = 0.5 ** (age_weeks / HALF_LIFE_WEEKS)
    keys = group_keys(frame)
    pooled_scale = float(np.average(np.abs(overruns), weights=weights))
    scales = {}
    for key in np.unique(keys):
        sel = keys == key
        scales[key] = float((np.sum(weights[sel] * np.abs(overruns[sel])) + SHRINK * pooled_scale) / (weights[sel].sum() + SHRINK))
    q = conformal_margin(overruns / np.array([scales[k] for k in keys]), weights=weights)
    margins = {key: scale * q for key, scale in scales.items()}
    margins["pooled"] = pooled_scale * q
    p50 = _lgb("regression_l1", seed=seed).fit(X, y)
    p90 = _lgb("quantile", alpha=P90, seed=seed).fit(X, y)
    return JourneyModel(feature_list, p50, p90, margins, len(frame), {"scaled_quantile": q, "scales": scales})


FEATURE_SETS = {"all features": None, "without route history": "no_history"}


def feature_set(name: str | None) -> list[str]:
    return [f for f in F.FEATURES if f not in F.HISTORY] if name == "no_history" else F.FEATURES


def select_features(frame: pd.DataFrame, seed: int = config.SEED) -> tuple[str, dict]:
    """Which feature set to use, chosen by walk-forward on the given (earlier) trips only, so the
    choice never sees a trip it is later judged on."""
    frame = frame.sort_values("at").reset_index(drop=True)
    week = weeks(frame)
    errors = {}
    for label, name in FEATURE_SETS.items():
        cols, found = feature_set(name), []
        for v in sorted(week.unique()):
            if v < MIN_TRAIN_WEEKS - 1:
                continue
            train, test = frame[week < v], frame[week == v]
            if len(train) < 20 or not len(test):
                continue
            model = _lgb("regression_l1", seed=seed).fit(train[cols], train["target"])
            found.append(np.abs(test["planned_minutes"].to_numpy() * np.exp(model.predict(test[cols])) - test["actual_minutes"].to_numpy()))
        errors[label] = float(np.mean(np.concatenate(found))) if found else np.inf
    best = min(errors, key=errors.get)
    return best, errors


def conformal_margin(scores: np.ndarray, weights: np.ndarray | None = None, level: float = P90) -> float:
    """The weighted conformal quantile of the overruns: the smallest margin m with (weighted)
    P(overrun <= m) >= level, counting the new trip's own weight as unknown (Barber et al., 2023)."""
    scores = np.asarray(scores, dtype=float)
    if len(scores) == 0:
        return 0.0
    weights = np.ones_like(scores) if weights is None else np.asarray(weights, dtype=float)
    order = np.argsort(scores)
    cumulative = np.cumsum(weights[order]) / (weights.sum() + weights.max())
    index = int(np.searchsorted(cumulative, level))
    return float(scores[order][min(index, len(scores) - 1)])


# ---------------------------------------------------------------------------------------------
# Walk-forward evaluation


def weeks(frame: pd.DataFrame) -> pd.Series:
    start = frame["at"].min().normalize()
    return ((frame["at"] - start).dt.days // 7).astype(int)


def walk_forward(frame: pd.DataFrame, feature_list: list[str] | None = None, seed: int = config.SEED,
                 models: dict | None = None, select: bool = True) -> pd.DataFrame:
    """Predictions for every week after the first few, each made by models trained only on the
    weeks before it."""
    feature_list = feature_list or F.FEATURES
    frame = frame.sort_values("at").reset_index(drop=True)
    week = weeks(frame)
    rows = []
    for test_week in sorted(week.unique()):
        if test_week < MIN_TRAIN_WEEKS:
            continue
        train, test = frame[week < test_week], frame[week == test_week]
        if len(train) < 20 or not len(test):
            continue
        out = test[["at", "kind", "planned_minutes", "actual_minutes", "pathos_rule_factor"]].copy()
        out["week"] = test_week
        factor = test["pathos_rule_factor"].to_numpy()
        use = ~np.isnan(factor) & (np.abs(factor - 1) >= 0.05)            # PathOS only applies |f-1| >= 0.05
        out["planner"] = test["planned_minutes"].to_numpy()
        out["pathos_rule"] = np.where(use, np.maximum(1, np.round(test["planned_minutes"] * np.nan_to_num(factor, nan=1.0))),
                                      test["planned_minutes"])
        for name, model in (models or point_models(seed)).items():
            model.fit(train[feature_list], train["target"])
            out[name] = test["planned_minutes"].to_numpy() * np.exp(model.predict(test[feature_list]))
        chosen_cols = feature_list
        if select and models is None:
            chosen, _ = select_features(train, seed)
            chosen_cols = feature_set(FEATURE_SETS[chosen])
            out["lightgbm_all_features"] = out["lightgbm"]
            model = _lgb("regression_l1", seed=seed).fit(train[chosen_cols], train["target"])
            out["lightgbm"] = test["planned_minutes"].to_numpy() * np.exp(model.predict(test[chosen_cols]))
            out["features_chosen"] = chosen
        fitted = fit(train, chosen_cols, seed)
        bounds = fitted.predict(test)
        out["p90_raw"] = bounds["p90_raw"].to_numpy()
        out["p90"] = bounds["p90"].to_numpy()
        out["raining"] = test["raining"].to_numpy()
        rows.append(out)
    return pd.concat(rows, ignore_index=True)


def score(predictions: pd.DataFrame, columns: list[str]) -> dict[str, dict[str, float]]:
    actual = predictions["actual_minutes"].to_numpy()
    results = {}
    for column in columns:
        error = predictions[column].to_numpy() - actual
        results[column] = {
            "mae_min": float(np.mean(np.abs(error))),
            "rmse_min": float(np.sqrt(np.mean(error ** 2))),
            "mape_pct": float(np.mean(np.abs(error) / actual) * 100),
            "within_5min_pct": float(np.mean(np.abs(error) <= 5) * 100),
            "bias_min": float(np.mean(error)),
        }
    for column in ("p90_raw", "p90"):
        if column in predictions:
            covered = actual <= predictions[column].to_numpy()
            results[column] = {
                "coverage_pct": float(np.mean(covered) * 100),
                "mean_margin_min": float(np.mean(predictions[column] - predictions["lightgbm"])) if "lightgbm" in predictions else None,
            }
            if "raining" in predictions:
                for flag, name in ((1, "rain"), (0, "dry")):
                    group = predictions["raining"].to_numpy() == flag
                    if group.any():
                        results[column][f"coverage_{name}_pct"] = float(np.mean(covered[group]) * 100)
            if "kind" in predictions:
                for kind in sorted(predictions["kind"].astype(str).unique()):
                    group = predictions["kind"].astype(str).to_numpy() == kind
                    results[column][f"coverage_{kind}_pct"] = float(np.mean(covered[group]) * 100)
    return results


ABLATIONS = {
    "all features": F.FEATURES,
    "without weather": [f for f in F.FEATURES if f not in F.WEATHER],
    "without calendar": [f for f in F.FEATURES if f not in F.CALENDAR],
    "without route history": [f for f in F.FEATURES if f not in F.HISTORY],
    "planned time only": ["planned_minutes", "log_planned"] + [f"kind_{k}" for k in F.KINDS],
}


def ablations(frame: pd.DataFrame, seed: int = config.SEED) -> dict[str, float]:
    results = {}
    for name, feature_list in ABLATIONS.items():
        preds = walk_forward(frame, feature_list, seed, models={"lightgbm": _lgb("regression_l1", seed=seed)})
        results[name] = float(np.mean(np.abs(preds["lightgbm"] - preds["actual_minutes"])))
    return results


def explain(model: JourneyModel, frame: pd.DataFrame, top: int = 12) -> dict:
    """SHAP values of the P50 model: which features move the predicted correction, and how much."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import shap

    X = frame[model.features]
    explainer = shap.TreeExplainer(model.p50)
    values = explainer.shap_values(X)
    importance = pd.Series(np.abs(values).mean(axis=0), index=model.features).sort_values(ascending=False)
    config.FIGURES.mkdir(parents=True, exist_ok=True)
    plt.figure()
    shap.summary_plot(values, X, show=False, max_display=top)
    plt.tight_layout()
    path = config.FIGURES / "travel_shap_summary.png"
    plt.savefig(path, dpi=160)
    plt.close()
    return {"mean_abs_shap": importance.head(top).round(4).to_dict(), "figure": str(path)}


def compare(predictions: pd.DataFrame, model: str = "lightgbm", against: tuple[str, ...] = ("planner", "pathos_rule", "random_forest"),
            n_boot: int = 10000, seed: int = config.SEED) -> dict[str, dict[str, float]]:
    """Is the model really better than each other method on the same tested trips? The paired difference
    in absolute error (model minus other; below zero means the model is better), a 95% bootstrap interval
    for its mean, and the Wilcoxon signed-rank test. Trips in one week are not fully independent, so read
    the interval as a guide, not a proof."""
    from scipy.stats import wilcoxon

    rng = np.random.default_rng(seed)
    actual = predictions["actual_minutes"].to_numpy()
    mine = np.abs(predictions[model].to_numpy() - actual)
    results = {}
    for other in against:
        if other not in predictions:
            continue
        diff = mine - np.abs(predictions[other].to_numpy() - actual)
        means = diff[rng.integers(0, len(diff), (n_boot, len(diff)))].mean(axis=1)
        low, high = np.percentile(means, [2.5, 97.5])
        p = float(wilcoxon(diff).pvalue) if np.any(diff != 0) else 1.0
        results[other] = {"mean_diff_min": float(diff.mean()), "ci95_low": float(low), "ci95_high": float(high),
                          "wilcoxon_p": p, "better_on_pct": float(np.mean(diff < 0) * 100),
                          "significant": bool(high < 0 and p < 0.05)}
    return results


def run(frame: pd.DataFrame, source: str, seed: int = config.SEED) -> dict:
    """Evaluates the ladder, fits the final model, explains it, and records everything."""
    config.seed_everything(seed)
    predictions = walk_forward(frame, seed=seed)
    columns = ["planner", "pathos_rule", "ridge", "random_forest", "lightgbm_all_features", "lightgbm"]
    columns = [c for c in columns if c in predictions]
    results = {"source": source, "trips": int(len(frame)), "tested_trips": int(len(predictions)),
               "weeks_tested": int(predictions["week"].nunique()), "scores": score(predictions, columns)}
    results["compared_with_lightgbm"] = compare(predictions, seed=seed)
    if "features_chosen" in predictions:
        results["features_chosen_by_week"] = {int(k): v for k, v in predictions.groupby("week")["features_chosen"].first().items()}
    results["ablation_mae_min"] = ablations(frame, seed)
    chosen, inner = select_features(frame, seed)
    final = fit(frame, feature_set(FEATURE_SETS[chosen]), seed=seed)
    final.meta = {"source": source, "trips": int(len(frame)), "features": chosen, "inner_walk_forward_mae": inner}
    results["final_features"] = chosen
    path = final.save()
    results["explanation"] = explain(final, frame)
    results["p90_margin_log"] = final.p90_margin
    results["p90_margin_pct"] = {k: round((np.exp(v) - 1) * 100, 1) for k, v in final.p90_margin.items()}
    predictions.to_parquet(config.METRICS / "travel_walk_forward.parquet", index=False)
    with tracking.run("getting-there", "journey-time", {"source": source, "features": F.FEATURES, **LGB_PARAMS}) as tracker:
        for model_name, values in results["scores"].items():
            tracker.metrics({f"{model_name}.{k}": v for k, v in values.items() if v is not None})
        tracker.metrics({f"ablation.{k}": v for k, v in results["ablation_mae_min"].items()})
        tracker.artifact(results["explanation"]["figure"])
        tracker.artifact(path)
    tracking.save_metrics("travel_journey", results)
    if "simulated" in source:       # kept apart too, so a later run on real trips doesn't replace it
        tracking.save_metrics("travel_journey_simulated", results)
    return results


def print_summary(results: dict) -> None:
    print(f"Journey time — {results['source']}: {results['trips']} trips, {results['tested_trips']} tested over "
          f"{results['weeks_tested']} weeks (walk-forward)")
    for name, values in results["scores"].items():
        if "mae_min" in values:
            print(f"  {name:14s} MAE {values['mae_min']:5.2f} min  RMSE {values['rmse_min']:5.2f}  "
                  f"within ±5 min {values['within_5min_pct']:5.1f}%  bias {values['bias_min']:+5.2f}")
        else:
            print(f"  {name:14s} P90 coverage {values['coverage_pct']:5.1f}%")
    for other, c in results.get("compared_with_lightgbm", {}).items():
        print(f"  LightGBM vs {other:14s} {c['mean_diff_min']:+5.2f} min per trip, 95% CI [{c['ci95_low']:+.2f}, "
              f"{c['ci95_high']:+.2f}], Wilcoxon p {c['wilcoxon_p']:.3f}{'  (significant)' if c['significant'] else ''}")
    print("  ablations (LightGBM MAE):", json.dumps({k: round(v, 2) for k, v in results["ablation_mae_min"].items()}))
    print("  top SHAP features:", list(results["explanation"]["mean_abs_shap"])[:6])

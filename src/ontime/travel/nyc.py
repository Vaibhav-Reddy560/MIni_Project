"""The journey-time method at scale, on real public data: New York City yellow-taxi trips.

One student's journey log is a few hundred trips. To check that the method itself holds up — a
correction to a planner's estimate, gradient boosting, a conformal P90 — it runs here on a month of
NYC Taxi & Limousine Commission trip records (public, no key needed), with real hourly weather.

The "planner" is what a generic map would say: the trip's distance at the city's median speed for
that hour. The neighbour baseline is Wang et al. (2016): the median time of earlier trips between
the same two zones at a similar hour. Training is on the first three weeks, testing on the fourth.
"""
from __future__ import annotations

from datetime import date

import lightgbm as lgb
import numpy as np
import pandas as pd
import requests

from .. import config, tracking
from ..data import weather as weather_data
from .journey import conformal_margin

FOLDER = config.EXTERNAL / "nyc"
TRIPS_URL = "https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_{month}.parquet"
ZONES_URL = "https://d37ci6vzurychx.cloudfront.net/misc/taxi_zone_lookup.csv"
NYC_LAT, NYC_LON, NYC_TZ = 40.7, -74.0, "America/New_York"
AIRPORTS = {1, 132, 138}
FEATURES = ["log_km", "km", "hour_sin", "hour_cos", "weekday", "weekend", "pu_zone", "do_zone", "pu_borough",
            "do_borough", "same_zone", "airport", "passengers", "rain_mm", "raining", "log_planned"]


def download(month: str = "2025-01") -> tuple:
    FOLDER.mkdir(parents=True, exist_ok=True)
    trips = FOLDER / f"yellow_tripdata_{month}.parquet"
    zones = FOLDER / "taxi_zone_lookup.csv"
    for url, path in ((TRIPS_URL.format(month=month), trips), (ZONES_URL, zones)):
        if not path.exists():
            with requests.get(url, stream=True, timeout=300, headers={"User-Agent": "ontime-student-project"}) as r:
                r.raise_for_status()
                with open(path, "wb") as handle:
                    for chunk in r.iter_content(1 << 20):
                        handle.write(chunk)
    return trips, zones


def prepare(month: str = "2025-01", sample: int = 300_000, seed: int = config.SEED) -> pd.DataFrame:
    trips_path, zones_path = download(month)
    cols = ["tpep_pickup_datetime", "tpep_dropoff_datetime", "trip_distance", "PULocationID", "DOLocationID", "passenger_count"]
    t = pd.read_parquet(trips_path, columns=cols)
    t = t.rename(columns={"tpep_pickup_datetime": "pickup", "tpep_dropoff_datetime": "dropoff", "trip_distance": "miles",
                          "PULocationID": "pu_zone", "DOLocationID": "do_zone", "passenger_count": "passengers"})
    year, mon = (int(x) for x in month.split("-"))
    t = t[(t["pickup"].dt.year == year) & (t["pickup"].dt.month == mon)]
    t["minutes"] = (t["dropoff"] - t["pickup"]).dt.total_seconds() / 60
    t["km"] = t["miles"] * 1.609344
    speed = t["km"] / (t["minutes"] / 60)
    t = t[(t["minutes"].between(2, 120)) & (t["km"].between(0.5, 50)) & (speed.between(2, 90))
          & t["pu_zone"].between(1, 263) & t["do_zone"].between(1, 263)]
    t = t.sample(min(sample, len(t)), random_state=seed).sort_values("pickup").reset_index(drop=True)
    zones = pd.read_csv(zones_path)
    borough = dict(zip(zones["LocationID"], zones["Borough"].astype("category").cat.codes))
    t["pu_borough"], t["do_borough"] = t["pu_zone"].map(borough).fillna(-1), t["do_zone"].map(borough).fillna(-1)
    t["pickup"] = t["pickup"].dt.tz_localize(NYC_TZ, ambiguous="NaT", nonexistent="NaT")
    t = t.dropna(subset=["pickup"])
    try:
        hourly = weather_data.history(date(year, mon, 1), t["pickup"].max().date(), lat=NYC_LAT, lon=NYC_LON, tz=NYC_TZ)
        wx = weather_data.at(hourly, t["pickup"])
        t["rain_mm"] = wx["rain_mm"].to_numpy()
        t["raining"] = ((wx["rain_mm"] > 0.3) | (wx["rain_prev_mm"] > 0.3)).astype(int).to_numpy()
    except Exception:
        t["rain_mm"], t["raining"] = 0.0, 0
    hour = t["pickup"].dt.hour + t["pickup"].dt.minute / 60
    t["hour"] = t["pickup"].dt.hour
    t["hour_sin"], t["hour_cos"] = np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24)
    t["weekday"] = t["pickup"].dt.dayofweek
    t["weekend"] = (t["weekday"] >= 5).astype(int)
    t["same_zone"] = (t["pu_zone"] == t["do_zone"]).astype(int)
    t["airport"] = (t["pu_zone"].isin(AIRPORTS) | t["do_zone"].isin(AIRPORTS)).astype(int)
    t["log_km"] = np.log(t["km"])
    t["week"] = ((t["pickup"].dt.day - 1) // 7).clip(upper=3)
    return t


def run(month: str = "2025-01", sample: int = 300_000, seed: int = config.SEED) -> dict:
    t = prepare(month, sample, seed)
    train, test = t[t["week"] < 3].copy(), t[t["week"] == 3].copy()
    # The planner: distance at the median speed for the hour, learned from the training weeks.
    hour_kmh = (train["km"] / (train["minutes"] / 60)).groupby(train["hour"]).median()
    for frame in (train, test):
        frame["planned"] = frame["km"] / frame["hour"].map(hour_kmh) * 60
        frame["log_planned"] = np.log(frame["planned"])
        frame["target"] = np.log(frame["minutes"] / frame["planned"])
    # Wang et al. (2016): neighbouring trips — same zones, hour within ±1 — median time, else zone pair.
    pair_hour = train.groupby(["pu_zone", "do_zone", "hour"])["minutes"].median()
    pair = train.groupby(["pu_zone", "do_zone"])["minutes"].median()
    keys = list(zip(test["pu_zone"], test["do_zone"], test["hour"]))
    neighbour = []
    for pu, do, hr in keys:
        values = [pair_hour.get((pu, do, h)) for h in (hr - 1, hr, hr + 1)]
        values = [v for v in values if v is not None]
        neighbour.append(np.median(values) if values else pair.get((pu, do), np.nan))
    test["neighbour"] = np.where(np.isnan(neighbour), test["planned"], neighbour)
    # The models.
    params = dict(objective="regression_l1", n_estimators=600, learning_rate=0.05, num_leaves=127,
                  min_child_samples=40, subsample=0.8, subsample_freq=1, colsample_bytree=0.9, verbose=-1, random_state=seed)
    cat = ["pu_zone", "do_zone", "pu_borough", "do_borough"]
    for frame in (train, test):
        for c in cat:
            frame[c] = frame[c].astype("int32").astype("category")
    calib_cut = int(len(train) * 0.85)
    proper, calib = train.iloc[:calib_cut], train.iloc[calib_cut:]
    model = lgb.LGBMRegressor(**params).fit(proper[FEATURES], proper["target"], categorical_feature=cat)
    overrun = calib["target"].to_numpy() - model.predict(calib[FEATURES])
    margins = {flag: conformal_margin(overrun[calib["raining"].to_numpy() == flag]) for flag in (0, 1)
               if (calib["raining"] == flag).sum() >= 50}
    pooled = conformal_margin(overrun)
    r50 = model.predict(test[FEATURES])
    test["lightgbm"] = test["planned"] * np.exp(r50)
    margin = np.array([margins.get(int(f), pooled) for f in test["raining"]])
    test["p90"] = test["planned"] * np.exp(r50 + margin)
    results = {"month": month, "train_trips": int(len(train)), "test_trips": int(len(test)), "scores": {}}
    for column in ("planned", "neighbour", "lightgbm"):
        err = test[column] - test["minutes"]
        results["scores"][column] = {"mae_min": float(err.abs().mean()), "mape_pct": float((err.abs() / test["minutes"]).mean() * 100),
                                     "within_5min_pct": float((err.abs() <= 5).mean() * 100)}
    results["p90_coverage_pct"] = float((test["minutes"] <= test["p90"]).mean() * 100)
    results["p90_coverage_rain_pct"] = float((test.loc[test["raining"] == 1, "minutes"] <= test.loc[test["raining"] == 1, "p90"]).mean() * 100) \
        if (test["raining"] == 1).any() else None
    with tracking.run("getting-there", "nyc-taxi-scale-check", {"month": month, "sample": sample, **params}) as tracker:
        for name, values in results["scores"].items():
            tracker.metrics({f"{name}.{k}": v for k, v in values.items()})
        tracker.metrics({"p90_coverage_pct": results["p90_coverage_pct"]})
    tracking.save_metrics("travel_nyc", results)
    return results


def print_summary(results: dict) -> None:
    print(f"NYC taxi, {results['month']}: trained on {results['train_trips']:,} trips (weeks 1-3), tested on "
          f"{results['test_trips']:,} (week 4)")
    for name, values in results["scores"].items():
        print(f"  {name:10s} MAE {values['mae_min']:5.2f} min  MAPE {values['mape_pct']:5.1f}%  within ±5 min {values['within_5min_pct']:5.1f}%")
    print(f"  conformal P90 coverage {results['p90_coverage_pct']:.1f}%")

"""Hourly weather from Open-Meteo: the archive for past trips, the forecast for the week ahead.

Requests name a 0.1° grid square (about 11 km), never a precise location, and every answer is
cached under data/external/weather so a rerun makes no requests at all.
"""
from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import requests

from .. import config

CACHE = config.EXTERNAL / "weather"
ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
VARIABLES = "precipitation,rain,temperature_2m,relative_humidity_2m"


def _grid(value: float) -> float:
    return round(value, 1)


def _fetch(url: str, params: dict) -> pd.DataFrame:
    response = requests.get(url, params=params, timeout=60, headers={"User-Agent": "ontime-student-project"})
    response.raise_for_status()
    hourly = response.json()["hourly"]
    frame = pd.DataFrame(hourly)
    frame["time"] = pd.to_datetime(frame["time"]).dt.tz_localize(params["timezone"])
    return frame.rename(columns={"temperature_2m": "temperature", "relative_humidity_2m": "humidity"})


def history(start: date, end: date, lat: float = config.CITY_LAT, lon: float = config.CITY_LON,
            tz: str = config.TIMEZONE) -> pd.DataFrame:
    """Hourly weather between two dates (inclusive), from the archive."""
    lat, lon = _grid(lat), _grid(lon)
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / f"archive_{lat}_{lon}_{start}_{end}.parquet"
    if path.exists():
        return pd.read_parquet(path)
    frame = _fetch(ARCHIVE_URL, {"latitude": lat, "longitude": lon, "start_date": str(start),
                                 "end_date": str(end), "hourly": VARIABLES, "timezone": tz})
    frame.to_parquet(path, index=False)
    return frame


def forecast(days: int = 7, lat: float = config.CITY_LAT, lon: float = config.CITY_LON,
             tz: str = config.TIMEZONE) -> pd.DataFrame:
    """Hourly forecast for the coming days. Cached for the day it was fetched."""
    lat, lon = _grid(lat), _grid(lon)
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / f"forecast_{lat}_{lon}_{date.today()}_{days}.parquet"
    if path.exists():
        return pd.read_parquet(path)
    frame = _fetch(FORECAST_URL, {"latitude": lat, "longitude": lon, "forecast_days": days,
                                  "hourly": VARIABLES + ",precipitation_probability", "timezone": tz})
    frame.to_parquet(path, index=False)
    return frame


def hourly(start: date, end: date, **where) -> pd.DataFrame:
    """History up to a few days ago, forecast after that: the archive trails real time by ~5 days."""
    archive_end = min(end, date.today() - timedelta(days=6))
    parts = []
    if start <= archive_end:
        parts.append(history(start, archive_end, **where))
    if end > archive_end:
        try:
            parts.append(forecast(16, **where))
        except requests.RequestException:
            pass
    frame = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["time"])
    frame = frame.drop_duplicates("time", keep="first").sort_values("time")
    return frame[(frame["time"].dt.date >= start) & (frame["time"].dt.date <= end)].reset_index(drop=True)


def at(frame: pd.DataFrame, times: pd.Series) -> pd.DataFrame:
    """The weather at each time: the hour it falls in, and how much rain fell in the hour before."""
    if frame.empty:
        return pd.DataFrame({"rain_mm": 0.0, "rain_prev_mm": 0.0, "temperature": 25.0}, index=times.index)
    indexed = frame.set_index("time").sort_index()
    hours = times.dt.floor("h")
    rain = indexed["precipitation"].reindex(hours).to_numpy()
    previous = indexed["precipitation"].reindex(hours - pd.Timedelta(hours=1)).to_numpy()
    temperature = indexed["temperature"].reindex(hours).to_numpy()
    out = pd.DataFrame({"rain_mm": rain, "rain_prev_mm": previous, "temperature": temperature}, index=times.index)
    return out.fillna({"rain_mm": 0.0, "rain_prev_mm": 0.0, "temperature": float(indexed["temperature"].median())})


def save_path(name: str) -> Path:
    return CACHE / name

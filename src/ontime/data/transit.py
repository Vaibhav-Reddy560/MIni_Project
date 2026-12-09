"""Bengaluru's metro network and road fares, as PathOS ships them.

The files are copied from the PathOS repository (`PathOS/Resources/Transit`) into
data/external/pathos_transit the first time they're needed, so runs stay reproducible even if the
app's copy changes later. The app's own files are only read.
"""
from __future__ import annotations

import functools
import json
import shutil
from dataclasses import dataclass
from pathlib import Path

import yaml

from .. import config
from ..geo import haversine_m

SNAPSHOT = config.EXTERNAL / "pathos_transit"
FILES = ("metro.json", "road-fares.json")


def snapshot() -> Path:
    SNAPSHOT.mkdir(parents=True, exist_ok=True)
    source = config.PATHOS_REPO / "PathOS" / "Resources" / "Transit"
    for name in FILES:
        target = SNAPSHOT / name
        if not target.exists():
            if not (source / name).exists():
                raise FileNotFoundError(f"{source / name} not found; set PATHOS_REPO to the PathOS repository")
            shutil.copy2(source / name, target)
    return SNAPSHOT


@dataclass(frozen=True)
class Station:
    name: str
    line: str
    index: int
    lat: float
    lon: float


@dataclass(frozen=True)
class RoadRate:
    id: str
    base: float
    base_km: float
    per_km: float
    minimum: float
    night_multiplier: float
    night_from: int  # hour
    night_to: int
    spread: float

    def fare(self, km: float, hour: int) -> float:
        """The tariff fare for a road distance: what the meter, or the app's base price, says."""
        metered = self.base + max(0.0, km - self.base_km) * self.per_km
        night = self.night_from <= hour or hour < self.night_to
        return max(self.minimum, metered) * (self.night_multiplier if night else 1.0)


@functools.lru_cache(maxsize=1)
def metro() -> dict:
    return json.loads((snapshot() / "metro.json").read_text())


@functools.lru_cache(maxsize=1)
def road_rates() -> dict[str, RoadRate]:
    data = json.loads((snapshot() / "road-fares.json").read_text())
    rates = {}
    for mode in data["modes"]:
        rates[mode["id"]] = RoadRate(
            id=mode["id"], base=mode["base"], base_km=mode["baseKm"], per_km=mode["perKm"],
            minimum=mode["minimum"], night_multiplier=mode["nightMultiplier"],
            night_from=int(mode["nightFrom"][:2]), night_to=int(mode["nightTo"][:2]), spread=mode["spread"],
        )
    return rates


@functools.lru_cache(maxsize=1)
def stations() -> list[Station]:
    found = []
    for line in metro()["lines"]:
        for index, stop in enumerate(line["stations"]):
            found.append(Station(stop["name"], line["id"], index, stop["lat"], stop["lon"]))
    return found


def nearest_stations(lat: float, lon: float, count: int = 3) -> list[tuple[Station, float]]:
    """The closest stations, nearest first, with the straight-line distance in metres."""
    ranked = sorted(((s, haversine_m(lat, lon, s.lat, s.lon)) for s in stations()), key=lambda pair: pair[1])
    seen, picked = set(), []
    for station, metres in ranked:
        if station.name in seen:
            continue
        seen.add(station.name)
        picked.append((station, metres))
        if len(picked) == count:
            break
    return picked


def metro_fare(stations_travelled: int) -> float:
    fares = metro()["fares"]
    if stations_travelled <= 0:
        return float(fares["sameStation"])
    for slab in fares["slabs"]:
        if stations_travelled <= slab["upToStations"]:
            return float(slab["fare"])
    return float(fares["slabs"][-1]["fare"])


def line_service(line_id: str) -> dict:
    return next(line["service"] for line in metro()["lines"] if line["id"] == line_id)


def interchange_walk_minutes() -> dict[str, float]:
    return {item["station"]: float(item["walkMinutes"]) for item in metro()["interchanges"]}


@functools.lru_cache(maxsize=1)
def emission_factors() -> dict[str, float]:
    data = yaml.safe_load((config.CONFIGS / "emissions.yaml").read_text())
    return {mode: float(value) for mode, value in data["kg_co2_per_km"].items()}

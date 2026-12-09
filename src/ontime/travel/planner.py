"""Door-to-door ways to get somewhere, planned the way PathOS plans them.

A port of the parts of PathOS's `DoorToDoor` and `MetroRouter` this project needs: the whole
journey, every leg, its planned minutes, fare and CO2. The constants are PathOS's own (station
entry 4 minutes, walk to a station up to 1.1 km, metro 33 km/h with a 1.08 track factor, 4 minutes
to change lines, the ride covering at least 45% of the trip).

PathOS times road and walking legs with Apple Maps, which Python can't call. Here a road leg is
timed by a speed model for Bengaluru by hour, from TomTom's 2025 Traffic Index (10 km in about
36 minutes on average, 41 in the morning peak and 45 in the evening peak), on a road distance of
1.35 times the straight line. These are the *planned* times the models learn to correct — the
same role Apple Maps' times play in the real journey log.
"""
from __future__ import annotations

import heapq
import math
from dataclasses import dataclass, field
from datetime import datetime

from ..data import transit
from ..geo import haversine_m

ROAD_DETOUR = 1.35
WALK_DETOUR = 1.25
WALK_KMH = 4.8
WALK_TO_STATION_M = 1_100.0      # PathOS: further than this, take an auto to the station
WALKABLE_JOURNEY_M = 2_000.0      # PathOS: under this, walking the whole way is offered
STATION_ENTRY_MIN = 4.0           # PathOS: getting in, a token, the platform
METRO_KMH = 33.0                  # PathOS MetroRouter.averageSpeedKmh
METRO_TRACK_FACTOR = 1.08         # PathOS MetroRouter.trackFactor
CHANGE_PENALTY_MIN = 4.0          # PathOS MetroRouter.changePenaltyMinutes
RIDE_SHARE = 0.45                 # PathOS DoorToDoor.rideShare
STATIONS_TRIED = 3                # PathOS DoorToDoor.stationsTried
ROAD_VEHICLES = ("auto", "bikeTaxi", "cab")


def road_kmh(hour: int, weekday: int) -> float:
    """Planned road speed by hour. Weekday is Monday=0 .. Sunday=6."""
    weekend = weekday >= 5
    if 8 <= hour < 11:
        return 17.0 if weekend else 14.6   # TomTom 2025: 41 min 6 s per 10 km, morning peak
    if 17 <= hour < 20:
        return 15.0 if weekend else 13.2   # TomTom 2025: 45 min 27 s per 10 km, evening peak
    if 22 <= hour or hour < 6:
        return 28.0
    return 16.6                             # TomTom 2025: 36 min 9 s per 10 km, all-day average


@dataclass
class Leg:
    mode: str                 # walk, auto, bikeTaxi, cab, metro
    origin: str
    destination: str
    km: float
    minutes: float
    fare: float = 0.0
    line: str | None = None
    stations: int = 0
    via: tuple[str, ...] = ()        # for a metro ride: the stations where you change lines

    @property
    def co2_kg(self) -> float:
        return self.km * transit.emission_factors().get(self.mode, 0.0)


@dataclass
class Option:
    name: str                 # "Metro, with an auto to the station"
    kind: str                 # walk, road or metro: what PathOS's journey log calls the way
    vehicle: str              # the main vehicle: walk, auto, bikeTaxi, cab or metro
    legs: list[Leg] = field(default_factory=list)
    available: bool = True
    note: str = ""

    @property
    def planned_minutes(self) -> float:
        return sum(leg.minutes for leg in self.legs)

    @property
    def fare(self) -> float:
        return sum(leg.fare for leg in self.legs)

    @property
    def co2_kg(self) -> float:
        return sum(leg.co2_kg for leg in self.legs)

    @property
    def km(self) -> float:
        return sum(leg.km for leg in self.legs)

    @property
    def road_km(self) -> float:
        return sum(leg.km for leg in self.legs if leg.mode in ROAD_VEHICLES)

    def as_dict(self) -> dict:
        return {
            "name": self.name, "kind": self.kind, "vehicle": self.vehicle,
            "planned_minutes": round(self.planned_minutes, 1), "fare": round(self.fare), "co2_kg": round(self.co2_kg, 3),
            "km": round(self.km, 2), "available": self.available, "note": self.note,
            "legs": [leg.__dict__ for leg in self.legs],
        }


def road_leg(mode: str, origin: str, destination: str, metres: float, when: datetime) -> Leg:
    km = metres * ROAD_DETOUR / 1_000
    minutes = km / road_kmh(when.hour, when.weekday()) * 60
    fare = transit.road_rates()[mode].fare(km, when.hour) if mode in transit.road_rates() else 0.0
    return Leg(mode, origin, destination, km, minutes, fare)


def walk_leg(origin: str, destination: str, metres: float) -> Leg:
    km = metres * WALK_DETOUR / 1_000
    return Leg("walk", origin, destination, km, km / WALK_KMH * 60)


def access_leg(origin: str, destination: str, metres: float, when: datetime, vehicle: str = "auto") -> Leg:
    return walk_leg(origin, destination, metres) if metres <= WALK_TO_STATION_M else road_leg(vehicle, origin, destination, metres, when)


# ---------------------------------------------------------------------------------------------
# Metro routing over the line graph, with a penalty for changing lines


def _graph() -> dict[tuple[str, int], list[tuple[tuple[str, int], float, bool]]]:
    edges: dict[tuple[str, int], list[tuple[tuple[str, int], float, bool]]] = {}
    by_name: dict[str, list[tuple[str, int]]] = {}
    for line in transit.metro()["lines"]:
        stops = line["stations"]
        for i, stop in enumerate(stops):
            node = (line["id"], i)
            edges.setdefault(node, [])
            by_name.setdefault(stop["name"], []).append(node)
            if i:
                prev = stops[i - 1]
                km = haversine_m(prev["lat"], prev["lon"], stop["lat"], stop["lon"]) / 1_000 * METRO_TRACK_FACTOR
                edges[node].append(((line["id"], i - 1), km, False))
                edges[(line["id"], i - 1)].append((node, km, False))
    walk = transit.interchange_walk_minutes()
    for name, nodes in by_name.items():
        for a in nodes:
            for b in nodes:
                if a != b:
                    edges[a].append((b, walk.get(name, 0.0), True))
    return edges


_GRAPH: dict | None = None


def metro_route(origin: transit.Station, destination: transit.Station):
    """Fastest ride between two stations:
    (minutes riding and changing, track km, stations travelled, changes, lines, stations changed at)."""
    global _GRAPH
    if _GRAPH is None:
        _GRAPH = _graph()
    start, goal = (origin.line, origin.index), (destination.line, destination.index)
    names = {(st.line, st.index): st.name for st in transit.stations()}
    queue = [(0.0, 0.0, 0, 0, start, (origin.line,), ())]
    best: dict = {}
    while queue:
        minutes, km, hops, changes, node, lines, via = heapq.heappop(queue)
        if node == goal:
            return minutes, km, hops, changes, lines, via
        if best.get(node, math.inf) <= minutes:
            continue
        best[node] = minutes
        for neighbour, weight, is_change in _GRAPH[node]:
            if is_change:
                heapq.heappush(queue, (minutes + CHANGE_PENALTY_MIN + weight, km, hops, changes + 1, neighbour,
                                       lines + (neighbour[0],), via + (names.get(node, ""),)))
            else:
                heapq.heappush(queue, (minutes + weight / METRO_KMH * 60, km + weight, hops + 1, changes, neighbour,
                                       lines, via))
    return None


def _metro_running(line_id: str, when: datetime) -> tuple[bool, float]:
    """Whether trains run then, and the planned wait (half the headway)."""
    service = transit.line_service(line_id)
    first = service["firstTrain"]
    key = "sunday" if when.weekday() == 6 else ("monday" if when.weekday() == 0 else "weekday")
    first_h, first_m = (int(x) for x in first.get(key, first.get("weekday", "05:00")).split(":"))
    last_h, last_m = (int(x) for x in service["lastTrain"].split(":"))
    minutes = when.hour * 60 + when.minute
    running = first_h * 60 + first_m <= minutes <= last_h * 60 + last_m
    peak = any(_in_window(when, window) for window in transit.metro()["peakHours"]["windows"]) and when.weekday() < 6
    headway = service["headwayPeak"] if peak else service["headwayOffPeak"]
    return running, headway / 2


def _in_window(when: datetime, window: list[str]) -> bool:
    start, end = ((int(p.split(":")[0]) * 60 + int(p.split(":")[1])) for p in window)
    return start <= when.hour * 60 + when.minute < end


def metro_option(origin: tuple[float, float, str], destination: tuple[float, float, str], when: datetime) -> Option | None:
    (olat, olon, oname), (dlat, dlon, dname) = origin, destination
    straight = haversine_m(olat, olon, dlat, dlon)
    best: Option | None = None
    for board, board_m in transit.nearest_stations(olat, olon, STATIONS_TRIED):
        for alight, alight_m in transit.nearest_stations(dlat, dlon, STATIONS_TRIED):
            if board.name == alight.name:
                continue
            route = metro_route(board, alight)
            if route is None:
                continue
            ride_minutes, ride_km, hops, changes, lines, via = route
            if ride_km * 1_000 < RIDE_SHARE * straight:
                continue
            running, wait = _metro_running(lines[0], when)
            legs = [
                access_leg(oname, board.name, board_m, when),
                Leg("metro", board.name, alight.name, ride_km, STATION_ENTRY_MIN + wait + ride_minutes,
                    transit.metro_fare(hops), line="→".join(dict.fromkeys(lines)), stations=hops, via=via),
                access_leg(alight.name, dname, alight_m, when),
            ]
            ends = {leg.mode for leg in (legs[0], legs[2])}
            how = "walking at both ends" if ends == {"walk"} else "with an auto to or from the station"
            option = Option(f"Metro, {how}", "metro", "metro", legs, running,
                            "" if running else "Trains aren't running then")
            if changes:
                option.note = (option.note + "; " if option.note else "") + f"{changes} change"
            if best is None or option.planned_minutes < best.planned_minutes:
                best = option
    return best


def plan(origin: tuple[float, float, str], destination: tuple[float, float, str], when: datetime) -> list[Option]:
    """Every sensible way from origin to destination at `when`, fastest first."""
    (olat, olon, oname), (dlat, dlon, dname) = origin, destination
    straight = haversine_m(olat, olon, dlat, dlon)
    options: list[Option] = []
    if straight * WALK_DETOUR <= WALKABLE_JOURNEY_M:
        options.append(Option("Walk", "walk", "walk", [walk_leg(oname, dname, straight)]))
    names = {"auto": "Auto", "bikeTaxi": "Bike taxi", "cab": "Cab"}
    for vehicle in ROAD_VEHICLES:
        options.append(Option(f"{names[vehicle]} the whole way", "road", vehicle, [road_leg(vehicle, oname, dname, straight, when)]))
    metro = metro_option(origin, destination, when)
    if metro is not None:
        options.append(metro)
    return sorted(options, key=lambda o: o.planned_minutes)

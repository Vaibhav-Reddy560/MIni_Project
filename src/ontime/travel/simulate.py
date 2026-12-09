"""A simulated semester for one Bengaluru student, in the shape of a PathOS export.

Until a fresh export is copied off the phone, the travel models need data to be built and shown
on. This simulator produces the same tables PathOS writes — the journey log, ride receipts,
travel stretches, departures from home, arrivals at college, the weekly schedule and holidays —
for a student with a synthetic home, a real college location, the real 2026 Karnataka holidays
and real hourly Bengaluru weather from Open-Meteo for the same dates.

How long a trip *really* takes is the simulator's invention, so results on simulated data show the
pipeline working, not how Bengaluru behaves. Every assumption is a named constant below, so it can
be read, questioned and changed. Real exports replace all of this with one command.
"""
from __future__ import annotations

import json
import uuid
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta

import numpy as np
import pandas as pd

from .. import config
from ..data import transit, weather
from ..data.pathos import PathOSExport
from . import planner

# --- The student ------------------------------------------------------------------------------
HOME = (12.978, 77.640, "Home")                   # synthetic: east Bengaluru, near the Purple Line
COLLEGE = (12.941, 77.566, "College")              # the college's public location, Basavanagudi
OTHER_PLACES = [                                   # weekend and event destinations
    (12.935, 77.624, "Koramangala"), (12.975, 77.607, "MG Road"), (12.925, 77.583, "Jayanagar"),
    (12.970, 77.750, "Whitefield"), (12.845, 77.660, "Electronic City"),
]
SEMESTER = (date(2026, 8, 17), date(2026, 11, 21))
EXAM_WEEKS = [(date(2026, 9, 21), date(2026, 9, 26)), (date(2026, 10, 26), date(2026, 10, 31)),
              (date(2026, 11, 16), date(2026, 11, 21))]
# The weekly schedule: Swift weekday (2 = Monday) → (subject, start "HH:MM", end, room)
SCHEDULE = {
    2: [("Deep Learning", "09:00", "09:55", "CR-3"), ("Compiler Design", "09:55", "10:50", "CR-3"),
        ("DL Lab", "11:15", "13:15", "LAB-2"), ("Elective: NLP", "14:00", "14:55", "CR-5"),
        ("Mini Project", "14:55", "16:45", "LAB-4")],
    3: [("Computer Networks", "11:15", "12:10", "CR-3"), ("Deep Learning", "12:10", "13:05", "CR-3"),
        ("CN Lab", "14:00", "16:00", "LAB-1")],
    4: [("Compiler Design", "08:30", "09:25", "CR-2"), ("Elective: NLP", "09:25", "10:20", "CR-5"),
        ("Computer Networks", "10:40", "11:35", "CR-3"), ("Research Methods", "11:35", "12:30", "CR-1"),
        ("Deep Learning", "13:30", "14:25", "CR-3")],
    5: [("Deep Learning", "09:00", "09:55", "CR-3"), ("Compiler Design", "09:55", "10:50", "CR-3"),
        ("CD Lab", "11:15", "13:15", "LAB-3"), ("Environmental Studies", "14:00", "14:55", "CR-6")],
    6: [("Computer Networks", "09:55", "10:50", "CR-3"), ("Elective: NLP", "11:15", "12:10", "CR-5"),
        ("Research Methods", "12:10", "13:05", "CR-1"), ("Mini Project", "14:00", "15:50", "LAB-4")],
    7: [("Compiler Design", "09:00", "09:55", "CR-2"), ("Computer Networks", "09:55", "10:50", "CR-3")],
}
SATURDAY_CLASSES = {1, 3}          # the first and third Saturday of a month have classes

# --- Habits -------------------------------------------------------------------------------------
USUAL_PLANNED_MINUTES = 50         # what the student thinks the trip takes
BUFFER_MINUTES = 12                # added on top, most days
EXAM_BUFFER_MINUTES = 12           # extra on exam days
DEPARTURE_SD = 7.0                 # day-to-day noise in leaving, minutes
OVERSLEEP_P = 0.08                 # mornings that start 15-35 minutes late
FOLLOWED_P = 0.85                  # trips followed in PathOS to the end, so they reach the journey log
BOOKED_BY_APP_P = {"auto": 0.6, "bikeTaxi": 1.0, "cab": 1.0}
MODE_PREFERENCE = {"metro": 0.58, "bikeTaxi": 0.16, "auto": 0.16, "cab": 0.10}

# --- How trips really go --------------------------------------------------------------------------
WALK_PACE = 1.08                   # this student walks a little slower than the planner assumes
PICKUP_WAIT = {"auto": 6.0, "bikeTaxi": 4.0, "cab": 7.0}   # mean minutes until the vehicle arrives
RAIN_WAIT_MULTIPLIER = 2.0
TRAFFIC_SIGMA = 0.16               # spread of road time around its expected ratio
JAM_P, JAM_RANGE = 0.04, (1.4, 1.9)   # the occasional jam
BIKE_TRAFFIC_SHARE = 0.65          # a two-wheeler feels this share of the extra traffic delay
METRO_MISSED_TRAIN_P = 0.15        # crowded peak trains: one goes by
METRO_DISRUPTION_P = 0.01
CAB_SURGE_RAIN, CAB_SURGE_PEAK = 0.35, 0.15
# Extra road time in rain, by how hard it rains (mm in the hour). Light rain barely slows traffic
# (under ~4-5 mm/h, no significant effect: inclement-weather traffic studies, e.g. FHWA's
# "Empirical Studies on Traffic Flow in Inclement Weather"); heavier rain slows it more. Calibrated so
# a rainy evening peak averages about +30%, as measured across Bengaluru commutes in August 2022
# (MoveInSync, reported by The News Minute / Deccan Herald: +30% on average, up to +62% in Bellandur).
RAIN_EXTRA = ((0.3, 0.06), (2.5, 0.22), (7.5, 0.40), (15.0, 0.55))   # (from mm/h, extra share of road time)


def rain_extra(rain_mm: float) -> float:
    """The extra share of road time for this hour's rain (RAIN_EXTRA's bands)."""
    extra = 0.0
    for threshold, value in RAIN_EXTRA:
        if rain_mm >= threshold:
            extra = value
    return extra


def _traffic_ratio(hour: int, weekday: int, rain_mm: float, exam_week: bool, rng: np.random.Generator) -> float:
    """Expected real road time over the planner's, before noise."""
    ratio = 1.0
    if 8 <= hour < 11 or 17 <= hour < 20:
        ratio += 0.18
    elif 11 <= hour < 17:
        ratio += 0.05
    else:
        ratio -= 0.08
    if weekday in (0, 4):           # Monday and Friday
        ratio += 0.06
    if weekday >= 5:
        ratio -= 0.1
    ratio += rain_extra(rain_mm)
    if exam_week:
        ratio += 0.02
    noise = rng.lognormal(0, TRAFFIC_SIGMA)
    if rng.random() < JAM_P:
        noise *= rng.uniform(*JAM_RANGE)
    return ratio * noise


@dataclass
class Trip:
    trip_id: str
    start: datetime
    origin: tuple
    destination: tuple
    option: planner.Option
    purpose: str
    session_start: datetime | None = None


def _leg_actual(leg: planner.Leg, when: datetime, rain_mm: float, exam_week: bool,
                rng: np.random.Generator) -> tuple[float, float, dict]:
    """(minutes waiting before the leg moves, minutes moving, receipt facts) for one leg."""
    if leg.mode == "walk":
        return 0.0, leg.minutes * WALK_PACE * rng.normal(1.0, 0.06), {}
    if leg.mode == "metro":
        service = transit.line_service(leg.line.split("→")[0])
        peak = 8 <= when.hour < 11 or 17 <= when.hour < 20
        headway = service["headwayPeak" if peak else "headwayOffPeak"]
        planned_wait = headway / 2
        ride = leg.minutes - planner.STATION_ENTRY_MIN - planned_wait
        wait = rng.uniform(0, headway)
        if peak and rng.random() < METRO_MISSED_TRAIN_P:
            wait += headway
        if rng.random() < METRO_DISRUPTION_P:
            wait += rng.uniform(10, 25)
        entry = planner.STATION_ENTRY_MIN * rng.normal(1.1, 0.15)
        return entry + wait, ride * rng.normal(1.02, 0.03), {}
    # Road legs: wait for the vehicle, then the traffic.
    mean_wait = PICKUP_WAIT[leg.mode] * (RAIN_WAIT_MULTIPLIER if rain_mm > 0.3 else 1.0)
    wait = rng.gamma(2.0, mean_wait / 2.0)
    ratio = _traffic_ratio(when.hour, when.weekday(), rain_mm, exam_week, rng)
    if leg.mode == "bikeTaxi":
        ratio = 1 + (ratio - 1) * BIKE_TRAFFIC_SHARE
    moving = leg.minutes * max(0.6, ratio)
    surge = 1.0
    if leg.mode == "cab":
        surge = rng.lognormal(np.log(1.05), 0.12) + (CAB_SURGE_RAIN if rain_mm > 0.3 else 0) \
            + (CAB_SURGE_PEAK if 8 <= when.hour < 11 or 17 <= when.hour < 20 else 0)
    elif leg.mode == "bikeTaxi":
        surge = rng.lognormal(np.log(1.03), 0.10) + (0.2 if rain_mm > 0.3 else 0)
    elif leg.mode == "auto":
        surge = rng.lognormal(np.log(1.08), 0.06)   # app convenience fee
    receipt = {"fare": round(leg.fare * surge), "distanceKm": round(leg.km * rng.normal(1.02, 0.05), 1)}
    return wait, moving, receipt


def _choose_mode(rng: np.random.Generator, late_by: float, rain_mm: float, purpose: str) -> str:
    weights = dict(MODE_PREFERENCE)
    if late_by > 10:
        weights.update(metro=0.25, cab=0.3, bikeTaxi=0.3, auto=0.15)
    if rain_mm > 0.3:
        weights["bikeTaxi"] *= 0.3
        weights["cab"] *= 2.0
    if purpose == "outing":
        weights.update(metro=0.45, cab=0.25, auto=0.2, bikeTaxi=0.1)
    modes, p = zip(*weights.items())
    p = np.array(p) / sum(p)
    return str(rng.choice(modes, p=p))


def _option_for(mode: str, origin, destination, when: datetime) -> planner.Option:
    options = planner.plan(origin, destination, when)
    if mode == "metro":
        metro = [o for o in options if o.kind == "metro" and o.available]
        if metro:
            return metro[0]
        mode = "auto"
    return next(o for o in options if o.vehicle == mode)


def _weather(start: date, end: date, rng: np.random.Generator) -> pd.DataFrame:
    try:
        return weather.history(start, end)
    except Exception:  # offline: a plausible monsoon-to-winter pattern instead
        hours = pd.date_range(f"{start} 00:00", f"{end} 23:00", freq="h", tz=config.TIMEZONE)
        month_p = {8: 0.10, 9: 0.12, 10: 0.10, 11: 0.04}
        p = np.array([month_p.get(h.month, 0.05) * (2.0 if 14 <= h.hour <= 20 else 0.6) for h in hours])
        rain = np.where(rng.random(len(hours)) < p, rng.gamma(1.2, 2.0, len(hours)), 0.0)
        return pd.DataFrame({"time": hours, "precipitation": rain, "rain": rain, "temperature": 24.0, "humidity": 70.0})


def simulate(seed: int = config.SEED, semester: tuple[date, date] = SEMESTER) -> tuple[PathOSExport, pd.DataFrame]:
    """Runs the semester. Returns the export PathOS would have written and the full truth table
    (every trip, followed in PathOS or not, with whether it arrived late)."""
    rng = np.random.default_rng(seed)
    start, end = semester
    hourly = _weather(start - timedelta(days=1), end, rng)
    rain_at = hourly.set_index("time")["precipitation"]
    holidays = _holidays(start, end)
    holiday_days = set(holidays["day"])

    trips: list[Trip] = []
    departures: list[dict] = []
    for offset in range((end - start).days + 1):
        day = start + timedelta(days=offset)
        swift_weekday = (day.isoweekday() % 7) + 1          # Swift: 1 = Sunday … 7 = Saturday
        exam = any(a <= day <= b for a, b in EXAM_WEEKS)
        has_classes = swift_weekday in SCHEDULE and day not in holiday_days
        if swift_weekday == 7 and (day.day - 1) // 7 + 1 not in SATURDAY_CLASSES:
            has_classes = False
        if has_classes:
            sessions = SCHEDULE[swift_weekday]
            first = datetime.combine(day, time.fromisoformat(sessions[0][1]))
            last_end = datetime.combine(day, time.fromisoformat(sessions[-1][2]))
            buffer = BUFFER_MINUTES + (EXAM_BUFFER_MINUTES if exam else 0)
            leave = first - timedelta(minutes=USUAL_PLANNED_MINUTES + buffer)
            jitter = rng.normal(0, DEPARTURE_SD) + (rng.uniform(15, 35) if rng.random() < OVERSLEEP_P else 0)
            leave += timedelta(minutes=float(jitter))
            rain = float(_rain(rain_at, leave))
            if rain > 0.3:
                leave -= timedelta(minutes=5)
            mode = _choose_mode(rng, jitter, rain, "college")
            trips.append(Trip(_id(), leave, HOME, COLLEGE, _option_for(mode, HOME, COLLEGE, leave), "college", first))
            departures.append({"placeKindRaw": "home", "date": leave})
            back = last_end + timedelta(minutes=float(rng.uniform(5, 45)))
            back_rain = float(_rain(rain_at, back))
            mode = _choose_mode(rng, 0, back_rain, "home")
            trips.append(Trip(_id(), back, COLLEGE, HOME, _option_for(mode, COLLEGE, HOME, back), "home"))
        elif day.isoweekday() >= 6 and rng.random() < 0.55:
            place = OTHER_PLACES[rng.integers(len(OTHER_PLACES))]
            out = datetime.combine(day, time(int(rng.integers(10, 18)), int(rng.integers(0, 60))))
            mode = _choose_mode(rng, 0, float(_rain(rain_at, out)), "outing")
            trips.append(Trip(_id(), out, HOME, place, _option_for(mode, HOME, place, out), "outing"))
            departures.append({"placeKindRaw": "home", "date": out})
            back = out + timedelta(hours=float(rng.uniform(2, 5)))
            mode = _choose_mode(rng, 0, float(_rain(rain_at, back)), "outing")
            trips.append(Trip(_id(), back, place, HOME, _option_for(mode, place, HOME, back), "home"))

    exam_days = {a + timedelta(days=i) for a, b in EXAM_WEEKS for i in range((b - a).days + 1)}
    truth_rows, commute, rides, stretches, visits = [], [], [], [], []
    for trip in trips:
        clock = trip.start
        rain = float(_rain(rain_at, trip.start))
        exam = trip.start.date() in exam_days
        for leg in trip.option.legs:
            wait, moving, receipt = _leg_actual(leg, clock, rain, exam, rng)
            leg_start = clock + timedelta(minutes=wait)
            leg_end = leg_start + timedelta(minutes=moving)
            stretch = {"id": _id(), "start": leg_start, "end": leg_end, "modeRaw": leg.mode,
                       "distanceMeters": round(leg.km * 1000), "fromName": leg.origin, "toName": leg.destination,
                       "fare": float(leg.fare) if leg.fare else None, "fareIsEstimate": True, "sourceRaw": "followed",
                       "provider": None, "plannedMinutes": round(leg.minutes, 2)}
            if receipt and rng.random() < BOOKED_BY_APP_P[leg.mode]:
                service = {"bikeTaxi": "rapido", "cab": str(rng.choice(["uber", "ola"]))}.get(
                    leg.mode, str(rng.choice(["rapido", "uber", "ola"])))
                ride = {"id": _id(), "serviceRaw": service, "at": leg_start, "fare": receipt["fare"],
                        "distanceKm": receipt["distanceKm"], "minutes": round(moving), "pickup": leg.origin,
                        "drop": leg.destination, "vehicleRaw": leg.mode, "messageID": f"sim-{_id()}",
                        "startedAt": leg_start, "endedAt": leg_end, "requestedAt": clock, "waitMinutes": wait,
                        "plannedRoadKm": leg.km, "tariffFare": leg.fare}
                rides.append(ride)
                stretch.update(fare=receipt["fare"], fareIsEstimate=False, receiptID=ride["id"], provider=service)
            stretches.append(stretch)
            clock = leg_end
        actual = (clock - trip.start).total_seconds() / 60
        planned = trip.option.planned_minutes
        olat, olon, _ = trip.origin
        dlat, dlon, dname = trip.destination
        late_by = (clock - trip.session_start).total_seconds() / 60 if trip.session_start else None
        truth_rows.append({
            "trip_id": trip.trip_id, "at": trip.start, "arrived": clock, "purpose": trip.purpose,
            "fromLatitude": olat, "fromLongitude": olon, "toLatitude": dlat, "toLongitude": dlon, "to": dname,
            "kind": trip.option.kind, "vehicle": trip.option.vehicle, "option": trip.option.name,
            "plannedMinutes": round(planned, 2), "actualMinutes": round(actual, 2),
            "plannedFare": round(trip.option.fare), "sessionStart": trip.session_start,
            "lateMinutes": late_by, "late": (late_by is not None and late_by > 0),
        })
        if rng.random() < FOLLOWED_P and actual >= 3:
            commute.append({"fromLatitude": olat, "fromLongitude": olon, "toLatitude": dlat, "toLongitude": dlon,
                            "kind": trip.option.kind, "at": trip.start, "plannedMinutes": round(planned),
                            "actualMinutes": round(actual)})
        if dname == "College":
            visits.append({"id": _id(), "name": "College", "latitude": dlat, "longitude": dlon, "arrived": clock,
                           "left": None, "placeID": None, "kind": "work"})
        elif dname == "Home":
            visits.append({"id": _id(), "name": "Home", "latitude": dlat, "longitude": dlon, "arrived": clock,
                           "left": None, "placeID": None, "kind": "home"})

    tz = config.TIMEZONE
    sessions = pd.DataFrame([
        {"id": _id(), "subject": s, "weekday": wd, "startMinutes": _minutes(a), "endMinutes": _minutes(b),
         "room": room, "teacher": None, "isActive": True}
        for wd, rows in SCHEDULE.items() for s, a, b, room in rows
    ])
    places = pd.DataFrame([
        {"id": _id(), "name": "Home", "kindRaw": "home", "latitude": HOME[0], "longitude": HOME[1], "radius": 150},
        {"id": _id(), "name": "College", "kindRaw": "work", "latitude": COLLEGE[0], "longitude": COLLEGE[1], "radius": 200},
    ])
    deps = pd.DataFrame(departures)
    deps["date"] = pd.to_datetime(deps["date"]).dt.tz_localize(tz)
    deps["weekday"] = (deps["date"].dt.dayofweek + 1) % 7 + 1
    deps["minutesSinceMidnight"] = deps["date"].dt.hour * 60 + deps["date"].dt.minute
    tables = {
        "places": places, "sessions": sessions, "holidays": holidays.drop(columns=["day"]),
        "departures": deps, "visits": _localize(pd.DataFrame(visits), ["arrived"]),
        "travel": _localize(pd.DataFrame(stretches), ["start", "end"]),
        "rides": _localize(pd.DataFrame(rides), ["at", "startedAt", "endedAt", "requestedAt"]),
        "mail": pd.DataFrame(), "reminders": pd.DataFrame(),
    }
    commute_frame = _localize(pd.DataFrame(commute), ["at"])
    college = {"examWeeks": [[str(a), str(b)] for a, b in EXAM_WEEKS]}
    export = PathOSExport(tables=tables, commute=commute_frame, college=college,
                          created_at=pd.Timestamp(datetime.combine(end, time(22, 0)), tz=tz), source=f"simulated (seed {seed})")
    truth = _localize(pd.DataFrame(truth_rows), ["at", "arrived", "sessionStart"])
    return export, truth


def _holidays(start: date, end: date) -> pd.DataFrame:
    path = config.PATHOS_REPO / "PathOS" / "Resources" / "holidays.json"
    rows = []
    if path.exists():
        for item in json.loads(path.read_text())["holidays"]:
            day = date.fromisoformat(item["date"])
            if start <= day <= end:
                rows.append({"id": _id(), "dayStart": pd.Timestamp(day, tz=config.TIMEZONE), "name": item["name"],
                             "kindRaw": item.get("kind", "karnataka"), "isOff": True, "day": day})
    return pd.DataFrame(rows, columns=["id", "dayStart", "name", "kindRaw", "isOff", "day"])


def _rain(rain_at: pd.Series, when: datetime) -> float:
    key = pd.Timestamp(when, tz=config.TIMEZONE).floor("h")
    return float(rain_at.get(key, 0.0))


def _minutes(hhmm: str) -> int:
    h, m = hhmm.split(":")
    return int(h) * 60 + int(m)


def _id() -> str:
    return str(uuid.uuid4())


def _localize(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    for column in columns:
        if column in frame and len(frame):
            series = pd.to_datetime(frame[column])
            frame[column] = series.dt.tz_localize(config.TIMEZONE) if series.dt.tz is None else series
    return frame


def main(out: str | None = None, seed: int = config.SEED) -> None:
    export, truth = simulate(seed)
    folder = config.INTERIM / "simulated" if out is None else config.Path(out)
    export.save(folder / "export")
    truth.to_parquet(folder / "truth.parquet", index=False)
    print(f"Simulated {len(truth)} trips ({truth['late'].sum()} late arrivals of {truth['sessionStart'].notna().sum()} "
          f"to college), {len(export.commute)} in the journey log, {len(export.rides)} ride receipts → {folder}")

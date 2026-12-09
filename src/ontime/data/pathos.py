"""Reads what PathOS already writes: its backup JSON and the journey log in its preferences.

PathOS is never changed. Its backup (`PathOS-backup-YYYY-MM-DD.json`, written to the app's
Documents folder every few days) holds almost everything; the one thing it leaves out is the
journey log — planned against actual minutes for every trip followed to the end — which the app
keeps in its preferences under `pathos.commute.samples`. Both are copied off the phone first
(`ontime extract`), then read here.

Every table comes out as a pandas DataFrame with times in Asia/Kolkata, so the simulator and a
real export look the same to everything downstream.
"""
from __future__ import annotations

import json
import plistlib
import warnings
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from .. import config
from ..geo import round_coordinate

SUPPORTED_VERSIONS = {1}
COMMUTE_KEY = "pathos.commute.samples"
REFERENCE_DATE = datetime(2001, 1, 1, tzinfo=timezone.utc)  # Foundation's reference date

# Top-level arrays of the backup and the time columns in each.
TABLES: dict[str, tuple[str, ...]] = {
    "places": ("createdAt",),
    "events": ("start", "endsAt", "createdAt"),
    "sessions": ("createdAt",),
    "exceptions": ("dayStart", "createdAt"),
    "trips": ("startDate", "endDate", "createdAt"),
    "legs": ("departure", "arrival"),
    "mail": ("receivedAt", "start", "endsAt", "createdAt"),
    "scans": ("createdAt", "eventStart"),
    "expenses": ("date",),
    "departures": ("date",),
    "days": ("dayStart", "firstSeenAt", "lastSeenAt"),
    "reminders": ("day", "dueAt", "completedAt", "createdAt"),
    "holidays": ("dayStart", "answeredAt"),
    "rides": ("at", "startedAt", "endedAt"),
    "orders": ("firstSeenAt", "updatedAt"),
    "travel": ("start", "end"),
    "payments": ("at",),
    "visits": ("arrived", "left"),
}
REQUIRED = ("version", "createdAt", "places", "sessions", "mail")
DROPPED_COLUMNS = {"photoData", "data"}  # pictures: large, and not needed by any model


class UnsupportedExport(ValueError):
    """The file isn't a PathOS backup this code knows how to read."""


@dataclass
class PathOSExport:
    """Every table one export holds. Missing tables are empty frames, never None."""

    tables: dict[str, pd.DataFrame] = field(default_factory=dict)
    commute: pd.DataFrame = field(default_factory=pd.DataFrame)
    college: dict[str, Any] | None = None
    created_at: pd.Timestamp | None = None
    source: str = "unknown"

    def __getattr__(self, name: str) -> pd.DataFrame:
        tables = self.__dict__.get("tables", {})
        if name in TABLES:
            return tables.get(name, pd.DataFrame())
        raise AttributeError(name)

    def summary(self) -> dict[str, int]:
        counts = {name: len(frame) for name, frame in self.tables.items()}
        counts["commute"] = len(self.commute)
        return counts

    def save(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        for name, frame in {**self.tables, "commute": self.commute}.items():
            if len(frame):
                _parquet_safe(frame).to_parquet(folder / f"{name}.parquet", index=False)
        meta = {"source": self.source, "created_at": str(self.created_at), "college": self.college}
        (folder / "meta.json").write_text(json.dumps(meta, indent=2, default=str))

    @classmethod
    def load(cls, folder: Path) -> "PathOSExport":
        tables = {}
        commute = pd.DataFrame()
        for path in sorted(folder.glob("*.parquet")):
            frame = pd.read_parquet(path)
            if path.stem == "commute":
                commute = frame
            else:
                tables[path.stem] = frame
        meta = json.loads((folder / "meta.json").read_text()) if (folder / "meta.json").exists() else {}
        created = pd.Timestamp(meta["created_at"]) if meta.get("created_at") not in (None, "None") else None
        return cls(tables=tables, commute=commute, college=meta.get("college"), created_at=created,
                   source=meta.get("source", str(folder)))


# ---------------------------------------------------------------------------------------------
# Reading


def read_backup(path: Path) -> PathOSExport:
    """Reads one backup file, checking that it's a format this code understands."""
    try:
        raw = json.loads(Path(path).read_text())
    except json.JSONDecodeError as error:
        raise UnsupportedExport(f"{path} is not JSON: {error}") from error
    if not isinstance(raw, dict) or any(key not in raw for key in REQUIRED):
        raise UnsupportedExport(f"{path} is not a PathOS backup (missing {', '.join(k for k in REQUIRED if k not in raw)})")
    if raw["version"] not in SUPPORTED_VERSIONS:
        raise UnsupportedExport(f"{path} is backup version {raw['version']}; this code reads {sorted(SUPPORTED_VERSIONS)}")

    known = set(TABLES) | set(REQUIRED) | {"appVersion", "settings", "settingLists", "notes", "photos",
                                           "college", "work", "people", "terms", "profile"}
    unknown = sorted(set(raw) - known)
    if unknown:
        warnings.warn(f"Backup has fields this code doesn't use yet: {', '.join(unknown)}", stacklevel=2)

    tables = {name: _frame(raw.get(name) or [], times) for name, times in TABLES.items()}
    return PathOSExport(tables=tables, college=raw.get("college"), created_at=_time(raw["createdAt"]),
                        source=str(path))


def read_commute_samples(plist_path: Path) -> pd.DataFrame:
    """The journey log from PathOS's preferences plist: one row per trip followed to the end."""
    with open(plist_path, "rb") as handle:
        prefs = plistlib.load(handle)
    blob = prefs.get(COMMUTE_KEY)
    if blob is None:
        return pd.DataFrame(columns=_COMMUTE_COLUMNS)
    samples = json.loads(blob if isinstance(blob, (bytes, str)) else bytes(blob))
    return commute_frame(samples)


_COMMUTE_COLUMNS = ["fromLatitude", "fromLongitude", "toLatitude", "toLongitude", "kind", "at",
                    "plannedMinutes", "actualMinutes"]


def commute_frame(samples: list[dict[str, Any]]) -> pd.DataFrame:
    frame = pd.DataFrame(samples, columns=_COMMUTE_COLUMNS)
    if len(frame):
        frame["at"] = frame["at"].map(_time)
        frame["at"] = pd.to_datetime(frame["at"], utc=True).dt.tz_convert(config.TIMEZONE)
    return frame


def read_device_copy(folder: Path = config.DEVICE_COPY) -> PathOSExport:
    """An export from a copy of the app's container: the newest backup plus the journey log."""
    backups = sorted(folder.rglob("PathOS-backup-*.json"))
    if not backups:
        raise FileNotFoundError(f"No PathOS-backup-*.json under {folder}. Run `ontime extract` first.")
    export = read_backup(backups[-1])
    plists = list(folder.rglob(f"{config.PATHOS_BUNDLE_ID}.plist"))
    if plists:
        export.commute = read_commute_samples(plists[0])
    else:
        warnings.warn("No preferences plist in the copy, so there is no journey log.", stacklevel=2)
    export.source = f"device copy ({backups[-1].name})"
    return export


# ---------------------------------------------------------------------------------------------
# Privacy


def anonymise(export: PathOSExport, metres: float = 500.0) -> PathOSExport:
    """Rounds every coordinate to a ~500 m grid. Done before anything is saved or modelled."""
    lat_lon_pairs = [
        ("latitude", "longitude"), ("fromLatitude", "fromLongitude"), ("toLatitude", "toLongitude"),
        ("originLatitude", "originLongitude"), ("destinationLatitude", "destinationLongitude"),
    ]
    frames = dict(export.tables)
    frames["commute"] = export.commute
    for name, frame in frames.items():
        if not len(frame):
            continue
        frame = frame.copy()
        for lat, lon in lat_lon_pairs:
            for column in (lat, lon):
                if column in frame:
                    frame[column] = frame[column].map(lambda v: round_coordinate(v, metres) if pd.notna(v) else v)
        frames[name] = frame
    commute = frames.pop("commute")
    return PathOSExport(tables=frames, commute=commute, college=export.college,
                        created_at=export.created_at, source=export.source)


# ---------------------------------------------------------------------------------------------
# Helpers


def _time(value: Any) -> pd.Timestamp | None:
    """Foundation writes dates either as ISO 8601 strings (the backup) or as seconds since
    1 January 2001 (JSONEncoder's default, used for the journey log)."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    if isinstance(value, (int, float)):
        return pd.Timestamp(REFERENCE_DATE + timedelta(seconds=float(value)))
    return pd.Timestamp(value)


def _frame(records: list[dict[str, Any]], time_columns: tuple[str, ...]) -> pd.DataFrame:
    frame = pd.DataFrame(records)
    if not len(frame):
        return frame
    frame = frame.drop(columns=[c for c in DROPPED_COLUMNS if c in frame], errors="ignore")
    for column in time_columns:
        if column in frame:
            frame[column] = pd.to_datetime(frame[column].map(_time), utc=True).dt.tz_convert(config.TIMEZONE)
    return frame


def _parquet_safe(frame: pd.DataFrame) -> pd.DataFrame:
    """Parquet can't hold Python lists of dicts mixed with None, so nested values go in as JSON."""
    frame = frame.copy()
    for column in frame.columns:
        if frame[column].dtype == object and frame[column].map(lambda v: isinstance(v, (list, dict))).any():
            frame[column] = frame[column].map(lambda v: json.dumps(v, default=str) if isinstance(v, (list, dict)) else v)
    return frame

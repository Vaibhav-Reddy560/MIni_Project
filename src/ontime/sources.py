"""Which data each module runs on: the real PathOS export where it has enough, the simulator where not.

Every result names its source, so a simulated number is never mistaken for a real one.
"""
from __future__ import annotations

from pathlib import Path

from . import config
from .data.pathos import PathOSExport, anonymise, read_backup, read_commute_samples, read_device_copy

REAL = config.INTERIM / "pathos" / "export"
SIMULATED = config.INTERIM / "simulated" / "export"
MIN_JOURNEYS = 60      # fewer real journeys than this and the travel models run on the simulator


def import_backup(backup: Path, prefs: Path | None = None) -> PathOSExport:
    """Reads a backup (and optionally the preferences plist with the journey log), anonymises it,
    and keeps it as the real export."""
    export = read_backup(backup)
    if prefs:
        export.commute = read_commute_samples(prefs)
    export = anonymise(export)
    export.save(REAL)
    return export


def import_device_copy(folder: Path = config.DEVICE_COPY) -> PathOSExport:
    export = anonymise(read_device_copy(folder))
    export.save(REAL)
    return export


def real() -> PathOSExport | None:
    return PathOSExport.load(REAL) if (REAL / "meta.json").exists() else None


def simulated() -> PathOSExport:
    if not (SIMULATED / "meta.json").exists():
        from .travel.simulate import simulate

        export, truth = simulate()
        export.save(SIMULATED)
        truth.to_parquet(SIMULATED.parent / "truth.parquet", index=False)
    return PathOSExport.load(SIMULATED)


def real_journeys() -> int:
    """How many of the student's own trips there are to learn from (journey log + day travel log)."""
    from .travel.features import journeys

    export = real()
    return 0 if export is None else len(journeys(export))


def for_travel(prefer: str = "auto") -> tuple[PathOSExport, str]:
    export = real()
    have = real_journeys() if export is not None else 0
    if prefer != "simulated" and have >= MIN_JOURNEYS:
        return export, f"your real trips ({have} from PathOS)"
    if prefer == "real":
        raise ValueError(f"The real export has {have} trips; at least {MIN_JOURNEYS} are needed.")
    return simulated(), "simulated semester"


def for_mail() -> PathOSExport | None:
    return real()


def weekly_sessions() -> tuple[list[dict], str]:
    """The schedule the student saved from a timetable photo; else PathOS's; else the simulated one."""
    from . import state

    saved = state.schedule()
    if saved is not None:
        return saved
    export = real()
    if export is not None and len(export.sessions):
        frame = export.sessions
        if "isActive" in frame:
            frame = frame[frame["isActive"].fillna(True).astype(bool)]
        return [{"weekday": int(r.weekday), "start": int(r.startMinutes), "end": int(r.endMinutes), "subject": r.subject,
                 "room": r.room if isinstance(r.room, str) else None} for r in frame.itertuples()], "PathOS schedule (from the backup)"
    sim = simulated().sessions
    return [{"weekday": int(r.weekday), "start": int(r.startMinutes), "end": int(r.endMinutes), "subject": r.subject,
             "room": r.room} for r in sim.itertuples()], "simulated schedule"

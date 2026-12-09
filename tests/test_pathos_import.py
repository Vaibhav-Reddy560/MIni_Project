import json
import plistlib

import pandas as pd
import pytest

from ontime.data.pathos import UnsupportedExport, anonymise, read_backup, read_commute_samples


def _backup(tmp_path, **overrides):
    data = {
        "version": 1, "createdAt": "2026-11-20T10:00:00.000Z", "appVersion": "1.0",
        "places": [{"id": "A", "name": "Home", "kindRaw": "home", "latitude": 12.9087321, "longitude": 77.6012345,
                    "radius": 100, "createdAt": "2026-08-01T00:00:00Z"}],
        "sessions": [{"id": "S", "subject": "DL", "weekday": 2, "startMinutes": 540, "endMinutes": 595, "room": "CR-3",
                      "teacher": None, "isActive": True, "createdAt": "2026-08-01T00:00:00Z"}],
        "mail": [{"id": "M", "messageID": "m1", "senderName": "X", "senderAddress": "x@y.z", "subject": "Hi",
                  "receivedAt": "2026-11-19T07:40:46.000Z", "kindRaw": "task", "title": "t", "summary": "s",
                  "isAllDay": False, "usedAI": True, "statusRaw": "added", "createdAt": "2026-11-19T07:41:00Z"}],
    }
    data.update(overrides)
    path = tmp_path / "PathOS-backup-2026-11-20.json"
    path.write_text(json.dumps(data))
    return path


def test_reads_tables_in_ist(tmp_path):
    export = read_backup(_backup(tmp_path))
    assert len(export.places) == 1 and len(export.sessions) == 1 and len(export.mail) == 1
    assert str(export.mail["receivedAt"].iloc[0].tz) == "Asia/Kolkata"
    assert export.mail["receivedAt"].iloc[0].hour == 13          # 07:40 UTC is 13:10 IST
    assert len(export.travel) == 0                               # missing tables are empty, never None


def test_rejects_unknown_versions_and_non_backups(tmp_path):
    with pytest.raises(UnsupportedExport):
        read_backup(_backup(tmp_path, version=99))
    other = tmp_path / "other.json"
    other.write_text(json.dumps({"hello": 1}))
    with pytest.raises(UnsupportedExport):
        read_backup(other)


def test_journey_log_dates_are_seconds_since_2001(tmp_path):
    samples = [{"fromLatitude": 12.97, "fromLongitude": 77.64, "toLatitude": 12.94, "toLongitude": 77.56, "kind": "metro",
                "at": 816_000_000.0, "plannedMinutes": 45, "actualMinutes": 52}]
    plist = tmp_path / "com.vaibhavreddy.pathos.plist"
    with open(plist, "wb") as handle:
        plistlib.dump({"pathos.commute.samples": json.dumps(samples).encode()}, handle)
    frame = read_commute_samples(plist)
    expected = pd.Timestamp("2001-01-01", tz="UTC") + pd.Timedelta(seconds=816_000_000)
    assert frame["at"].iloc[0] == expected.tz_convert("Asia/Kolkata")
    assert expected == pd.Timestamp("2026-11-10 10:40:00", tz="UTC")
    assert frame["actualMinutes"].iloc[0] == 52


def test_anonymise_rounds_coordinates(tmp_path):
    export = anonymise(read_backup(_backup(tmp_path)))
    lat = export.places["latitude"].iloc[0]
    assert lat != 12.9087321 and abs(lat - 12.9087321) < 0.005

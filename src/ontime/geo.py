"""Distances and the rounding that keeps locations from identifying anyone."""
from __future__ import annotations

import math

import numpy as np

EARTH_RADIUS_M = 6_371_000.0


def haversine_m(lat1, lon1, lat2, lon2):
    """Great-circle distance in metres. Works on scalars and on numpy arrays alike."""
    lat1, lon1, lat2, lon2 = (np.radians(np.asarray(v, dtype=float)) for v in (lat1, lon1, lat2, lon2))
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    distance = 2 * EARTH_RADIUS_M * np.arcsin(np.sqrt(np.clip(a, 0, 1)))
    return float(distance) if np.ndim(distance) == 0 else distance


def round_coordinate(value: float, metres: float = 500.0) -> float:
    """Snaps a latitude or longitude to a grid of about `metres`, so a stored point names an area,
    never a doorstep. 500 m is enough to tell routes apart and too coarse to find a house."""
    step = metres / 111_320.0
    return round(round(value / step) * step, 6)


def grid_cell(lat: float, lon: float, metres: float = 500.0) -> str:
    """A short id for the ~500 m square a point falls in: the same place always gets the same id."""
    return f"{round_coordinate(lat, metres):.4f},{round_coordinate(lon, metres):.4f}"


def bearing_deg(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    lat1, lat2 = math.radians(lat1), math.radians(lat2)
    dlon = math.radians(lon2 - lon1)
    x = math.sin(dlon) * math.cos(lat2)
    y = math.cos(lat1) * math.sin(lat2) - math.sin(lat1) * math.cos(lat2) * math.cos(dlon)
    return (math.degrees(math.atan2(x, y)) + 360) % 360

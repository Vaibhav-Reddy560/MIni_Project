"""Paths and settings shared by every module.

Everything the project writes lives under the project root. PathOS is only ever read: its
repository is used for the transit data files and the Swift sources of its timetable reader, and
its exports are copied off the phone before they are read.
"""
from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RAW = DATA / "raw"
INTERIM = DATA / "interim"
PROCESSED = DATA / "processed"
EXTERNAL = DATA / "external"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
METRICS = REPORTS / "metrics"
LABELS = ROOT / "labels"
CONFIGS = ROOT / "configs"

# The PathOS repository, read-only. Override with PATHOS_REPO if it lives elsewhere.
PATHOS_REPO = Path(os.environ.get("PATHOS_REPO", ROOT.parent / "PathOS App"))
PATHOS_BUNDLE_ID = "com.vaibhavreddy.pathos"

# Where a copy of the phone's PathOS data is kept once extracted.
DEVICE_COPY = RAW / "device"

# Bengaluru, for weather and for the simulator. Weather is asked for on a 0.1° grid (about 11 km),
# so no request to Open-Meteo carries a precise personal location.
CITY_LAT, CITY_LON = 12.97, 77.59
TIMEZONE = "Asia/Kolkata"

SEED = 7

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")


def ensure_dirs() -> None:
    for path in (RAW, INTERIM, PROCESSED, EXTERNAL, MODELS, FIGURES, METRICS, LABELS):
        path.mkdir(parents=True, exist_ok=True)


def seed_everything(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
    except ImportError:  # pragma: no cover - torch is a dependency, but keep the data layer light
        pass


def device():
    """The fastest torch device here: Apple's GPU when present, else CUDA, else the CPU."""
    import torch

    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")

"""Experiment tracking with MLflow, kept in a local folder so nothing leaves the machine.

Every training run logs its parameters, metrics and the files it produced, to a SQLite database
in the project folder. `mlflow ui --backend-store-uri sqlite:///mlflow.db` from the project root
shows them side by side.
"""
from __future__ import annotations

import contextlib
import json
from pathlib import Path
from typing import Any, Iterator

from . import config

TRACKING_URI = f"sqlite:///{config.ROOT / 'mlflow.db'}"
ARTIFACTS = config.ROOT / "mlartifacts"


@contextlib.contextmanager
def run(experiment: str, name: str, params: dict[str, Any] | None = None) -> Iterator["Run"]:
    """Opens an MLflow run. If MLflow can't start (a broken install, say), training still runs and
    the metrics still land in reports/metrics; only the tracking is skipped."""
    try:
        import logging

        import mlflow

        logging.getLogger("mlflow").setLevel(logging.WARNING)
        logging.getLogger("alembic").setLevel(logging.WARNING)
        mlflow.set_tracking_uri(TRACKING_URI)
        if mlflow.get_experiment_by_name(experiment) is None:
            ARTIFACTS.mkdir(parents=True, exist_ok=True)
            mlflow.create_experiment(experiment, artifact_location=(ARTIFACTS / experiment).as_uri())
        mlflow.set_experiment(experiment)
        with mlflow.start_run(run_name=name) as active:
            tracker = Run(mlflow)
            if params:
                tracker.params(params)
            yield tracker
            _ = active
    except ImportError:  # pragma: no cover
        yield Run(None)


class Run:
    def __init__(self, mlflow_module) -> None:
        self._mlflow = mlflow_module

    def params(self, values: dict[str, Any]) -> None:
        if self._mlflow:
            flat = {k: (json.dumps(v) if isinstance(v, (list, dict)) else v) for k, v in values.items()}
            self._mlflow.log_params({k: str(v)[:500] for k, v in flat.items()})

    def metrics(self, values: dict[str, float], step: int | None = None) -> None:
        if self._mlflow:
            clean = {k: float(v) for k, v in values.items() if v is not None and _is_number(v)}
            self._mlflow.log_metrics(clean, step=step)

    def artifact(self, path: Path | str) -> None:
        if self._mlflow and Path(path).exists():
            self._mlflow.log_artifact(str(path))


def _is_number(value: Any) -> bool:
    try:
        float(value)
        return True
    except (TypeError, ValueError):
        return False


def save_metrics(name: str, values: dict[str, Any]) -> Path:
    """Writes a module's headline numbers to reports/metrics/<name>.json, for the report and DVC."""
    config.METRICS.mkdir(parents=True, exist_ok=True)
    path = config.METRICS / f"{name}.json"
    path.write_text(json.dumps(values, indent=2, default=_jsonable))
    return path


def _jsonable(value: Any):
    try:
        import numpy as np

        if isinstance(value, np.generic):
            return value.item()
    except ImportError:  # pragma: no cover
        pass
    return str(value)

"""Run and fit tracking for the calibration demo and qualification suite."""

from __future__ import annotations

import logging
import math
import os
from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from numbers import Real
from pathlib import Path

import mlflow
import numpy as np
from mlflow import MlflowClient

DEFAULT_TRACKING_URI = "sqlite:///mlflow.db"
CALIBRATION_EXPERIMENT = "heartbeat-calibration"
METRIC_VERSION = "1"
RUN_KIND_TAG = "heartbeat.run_kind"
METRIC_VERSION_TAG = "heartbeat.metric_version"

logger = logging.getLogger(__name__)


def configure_tracking(tracking_uri: str | None = None) -> MlflowClient:
    """Select the tracking backend for the current CLI invocation."""
    mlflow.set_tracking_uri(tracking_uri or os.getenv("MLFLOW_TRACKING_URI") or DEFAULT_TRACKING_URI)
    return MlflowClient()


def json_data(value):
    """Make fit artifacts JSON compatible, including failed non-finite estimates."""
    if isinstance(value, Mapping):
        return {key: json_data(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [json_data(item) for item in value]
    if isinstance(value, np.generic):
        return json_data(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _numeric_metrics(values: Mapping) -> dict[str, float]:
    return {key: float(value) for key, value in values.items() if isinstance(value, Real) and math.isfinite(value)}


def calibration_metrics(agent, truth: Mapping, *, success: bool) -> dict[str, float]:
    metrics = {
        "calibration_steps": sum(event["kind"] == "run" for event in agent.events),
        "shots_used": agent.device.shots_used,
        "success": int(success),
    }
    for metric, field, scale in (
        ("frequency_error_khz", "f_q", 1e6),
        ("amplitude_error_abs", "amp_pi", 1),
        ("t1_error_us", "t1_us", 1),
        ("t2_error_us", "t2_us", 1),
    ):
        calibrated = agent.state.get(field)
        measured = truth.get(field)
        if calibrated is not None and measured is not None:
            metrics[metric] = abs(calibrated - measured) * scale
    return _numeric_metrics(metrics)


@dataclass
class CalibrationLog:
    run_id: str

    def record(
        self, agent, truth_by_phase: Mapping, *, success: bool, report_path: Path | None = None,
    ) -> dict[str, float]:
        final_truth = truth_by_phase.get("recalibration", truth_by_phase.get("bring-up", {}))
        metrics = calibration_metrics(agent, final_truth, success=success)
        mlflow.log_metrics(metrics, run_id=self.run_id)
        for event in agent.events:
            if event["kind"] != "run":
                continue
            prefix = f"fit.{event['phase']}.{event['node']}"
            fit_values = {
                **event.get("metrics", {}),
                **{f"parameter.{key}": val for key, val in event.get("fit_parameters", {}).items()},
                "residual_std": event.get("fit_residual_std"),
            }
            fit_metrics = {f"{prefix}.{key}": value for key, value in _numeric_metrics(fit_values).items()}
            if fit_metrics:
                mlflow.log_metrics(fit_metrics, step=event["seq"], run_id=self.run_id)
        mlflow.log_dict(json_data({
            "final_state": agent.state,
            "status": agent.status,
            "phases": agent.phase_snapshots,
            "truth_by_phase": truth_by_phase,
            "events": agent.events,
            "metrics": metrics,
        }), "calibration.json", run_id=self.run_id)
        if report_path is not None:
            mlflow.log_artifact(str(report_path), run_id=self.run_id)
        return metrics


@contextmanager
def calibration_run(config: Mapping, *, tracking_uri: str | None = None):
    configure_tracking(tracking_uri)
    experiment = mlflow.set_experiment(CALIBRATION_EXPERIMENT)
    with mlflow.start_run(
        experiment_id=experiment.experiment_id,
        tags={RUN_KIND_TAG: "calibration", METRIC_VERSION_TAG: METRIC_VERSION},
    ) as run:
        mlflow.log_params({key: value for key, value in config.items() if key != "tracking_uri"})
        try:
            yield CalibrationLog(run.info.run_id)
        except Exception as error:
            try:
                mlflow.log_metric("success", 0)
                mlflow.set_tag("heartbeat.failure_type", type(error).__name__)
            except Exception:
                logger.warning("Could not write failure information to the tracking store.")
            raise

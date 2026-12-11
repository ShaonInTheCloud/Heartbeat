"""Compare recent and baseline Heartbeat calibration runs in MLflow."""

from __future__ import annotations

import argparse
import json
import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from math import isclose, isfinite
from pathlib import Path
from statistics import fmean, median
from typing import TYPE_CHECKING

from mlflow import MlflowClient

from .tracking import (
    CALIBRATION_EXPERIMENT,
    DEFAULT_TRACKING_URI,
    METRIC_VERSION,
    METRIC_VERSION_TAG,
    RUN_KIND_TAG,
)

if TYPE_CHECKING:
    from mlflow.entities import Run

DEFAULT_BASELINE_RUNS = 10
DEFAULT_RECENT_RUNS = 5


@dataclass(frozen=True)
class Thresholds:
    frequency_error_khz: float = 10.0
    amplitude_error_abs: float = 0.01
    calibration_steps: float = 2.0
    failure_rate: float = 0.2


def read_runs(client: MlflowClient, limit: int) -> list[Run]:
    experiment = client.get_experiment_by_name(CALIBRATION_EXPERIMENT)
    if experiment is None:
        return []
    return list(
        client.search_runs(
            [experiment.experiment_id],
            filter_string=(
                f"tags.`{RUN_KIND_TAG}` = 'calibration' AND "
                f"tags.`{METRIC_VERSION_TAG}` = '{METRIC_VERSION}' AND "
                "attributes.end_time >= 0 AND attributes.status != 'KILLED'"
            ),
            order_by=["attributes.end_time DESC"],
            max_results=limit,
        )
    )


def _failure_value(run: Run) -> float | None:
    if run.info.status == "FAILED":
        return 1.0
    success = run.data.metrics.get("success")
    return 1.0 - success if success in (0.0, 1.0) else None


def _samples(runs: Sequence[Run], metric: str) -> list[float]:
    values = [
        _failure_value(run) if metric == "failure_rate" else run.data.metrics.get(metric)
        for run in runs
    ]
    return [value for value in values if value is not None and isfinite(value) and value >= 0]


def build_report(
    runs: Sequence[Run],
    baseline_count: int = DEFAULT_BASELINE_RUNS,
    recent_count: int = DEFAULT_RECENT_RUNS,
    thresholds: Thresholds = Thresholds(),
) -> dict:
    """Compare two consecutive windows from a newest-first sequence."""
    if baseline_count < 1 or recent_count < 1:
        raise ValueError("Both run counts must be positive.")
    recent = runs[:recent_count]
    baseline = runs[recent_count:recent_count + baseline_count]
    comparisons: dict[str, dict] = {}
    metrics: dict[str, tuple[Callable[[list[float]], float], str, float]] = {
        "frequency_error_khz": (median, "kHz", thresholds.frequency_error_khz),
        "amplitude_error_abs": (median, "normalized amplitude", thresholds.amplitude_error_abs),
        "calibration_steps": (median, "acquisitions", thresholds.calibration_steps),
        "failure_rate": (fmean, "fraction", thresholds.failure_rate),
    }
    for metric, (aggregate, unit, threshold) in metrics.items():
        if not isfinite(threshold) or threshold < 0 or (metric == "failure_rate" and threshold > 1):
            raise ValueError(f"Invalid threshold for {metric}.")
        previous_values = _samples(baseline, metric)
        recent_values = _samples(recent, metric)
        previous = aggregate(previous_values) if previous_values else None
        current = aggregate(recent_values) if recent_values else None
        status = "insufficient_data"
        increase = None
        if len(previous_values) == baseline_count and len(recent_values) == recent_count:
            increase = current - previous
            exceeds = increase > threshold and not isclose(increase, threshold, abs_tol=1e-12)
            status = "drift" if exceeds else "ok"
        comparisons[metric] = {
            "unit": unit,
            "statistic": "mean" if metric == "failure_rate" else "median",
            "baseline": previous,
            "recent": current,
            "baseline_samples": len(previous_values),
            "recent_samples": len(recent_values),
            "increase": increase,
            "threshold": threshold,
            "status": status,
        }

    statuses = {comparison["status"] for comparison in comparisons.values()}
    if "drift" in statuses:
        overall = "drift"
    elif "insufficient_data" in statuses:
        overall = "insufficient_data"
    else:
        overall = "ok"
    return {
        "experiment": CALIBRATION_EXPERIMENT,
        "metric_version": METRIC_VERSION,
        "status": overall,
        "baseline": {
            "requested": baseline_count,
            "observed": len(baseline),
            "run_ids": [run.info.run_id for run in baseline],
        },
        "recent": {
            "requested": recent_count,
            "observed": len(recent),
            "run_ids": [run.info.run_id for run in recent],
        },
        "metrics": comparisons,
    }


def main(argv: list[str] | None = None) -> int:
    defaults = Thresholds()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tracking-uri", default=os.environ.get("MLFLOW_TRACKING_URI") or DEFAULT_TRACKING_URI)
    parser.add_argument("--baseline-runs", default=DEFAULT_BASELINE_RUNS, type=int)
    parser.add_argument("--recent-runs", default=DEFAULT_RECENT_RUNS, type=int)
    parser.add_argument("--frequency-threshold-khz", default=defaults.frequency_error_khz, type=float)
    parser.add_argument("--amplitude-threshold", default=defaults.amplitude_error_abs, type=float)
    parser.add_argument("--steps-threshold", default=defaults.calibration_steps, type=float)
    parser.add_argument("--failure-rate-threshold", default=defaults.failure_rate, type=float)
    parser.add_argument("--output", type=Path, help="Also write the JSON report to this file.")
    args = parser.parse_args(argv)
    if args.baseline_runs < 1 or args.recent_runs < 1:
        parser.error("--baseline-runs and --recent-runs must be positive.")
    thresholds = Thresholds(
        frequency_error_khz=args.frequency_threshold_khz,
        amplitude_error_abs=args.amplitude_threshold,
        calibration_steps=args.steps_threshold,
        failure_rate=args.failure_rate_threshold,
    )
    try:
        runs = read_runs(MlflowClient(tracking_uri=args.tracking_uri), args.baseline_runs + args.recent_runs)
        report = build_report(runs, args.baseline_runs, args.recent_runs, thresholds)
    except ValueError as exc:
        parser.error(str(exc))
    payload = json.dumps(report, indent=2, allow_nan=False)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload + "\n", encoding="utf-8")
    print(payload)
    return int(report["status"] == "drift")


if __name__ == "__main__":
    raise SystemExit(main())

"""Evaluate planner policies and optionally promote a winning MLflow version."""

from __future__ import annotations

import argparse
import io
import json
from contextlib import redirect_stdout
from dataclasses import asdict, dataclass, field
from pathlib import Path
from statistics import mean

import mlflow
from mlflow.exceptions import MlflowException

from heartbeat.agent import CalibrationAgent
from heartbeat.defaults import DESIGN_VALUES
from heartbeat.device import SimulatedTransmon, TrueParams
from heartbeat.planner import Action, CalibrationPlanner, Planner
from heartbeat.tracking import (
    METRIC_VERSION_TAG,
    RUN_KIND_TAG,
    calibration_metrics,
    configure_tracking,
    json_data,
)

QUALIFICATION_EXPERIMENT = "heartbeat-qualification"
MODEL_NAME = "heartbeat-calibration-planner"
CHAMPION_ALIAS = "champion"
BENCHMARK_VERSION = "1"
MAX_FREQUENCY_ERROR_KHZ = 50.0
MAX_AMPLITUDE_ERROR = 0.02


@dataclass(frozen=True)
class Scenario:
    seed: int
    drift_khz: float
    t1_scale: float
    parameters: dict = field(default_factory=dict)


SCENARIOS = (
    Scenario(1203, 420, 0.8),
    Scenario(2207, -650, 0.95, {"amp_pi": 0.37, "f_q": 5.031, "readout_e0": 0.04}),
    Scenario(3511, 260, 0.7, {"amp_pi": 0.46, "f_q": 5.045, "t2_us": 22.0, "readout_e1": 0.08}),
)


@dataclass(frozen=True)
class Benchmark:
    cases: list[dict]

    @property
    def passed(self) -> bool:
        return all(case["passed"] for case in self.cases)

    @property
    def rank(self) -> tuple[float, float] | None:
        if not self.passed:
            return None
        errors = [
            (case["frequency_error_khz"] / MAX_FREQUENCY_ERROR_KHZ + case["amplitude_error_abs"] / MAX_AMPLITUDE_ERROR) / 2
            for case in self.cases
        ]
        return mean(errors), mean(case["calibration_steps"] for case in self.cases)

    def to_dict(self) -> dict:
        return {"passed": self.passed, "rank": self.rank, "cases": self.cases}


class RegisteredPlanner:
    """Adapt an MLflow planner model to the calibration decision interface."""

    def __init__(self, model_uri: str):
        self.model = mlflow.pyfunc.load_model(model_uri)

    def plan(self, exp, diagnosis: str, p: dict, m: dict) -> Action:
        request = json_data({
            "experiment": exp.name,
            "depends_on": list(exp.depends_on),
            "diagnosis": diagnosis,
            "parameters": p,
            "metrics": m,
        })
        results = self.model.predict([json.dumps(request, allow_nan=False)])
        return Action(**json.loads(results[0]))


def load_planner(model_uri: str, tracking_uri: str | None = None) -> RegisteredPlanner:
    configure_tracking(tracking_uri)
    return RegisteredPlanner(model_uri)


def evaluate(planner: CalibrationPlanner) -> Benchmark:
    cases = []
    for scenario in SCENARIOS:
        device = SimulatedTransmon(TrueParams(**scenario.parameters), seed=scenario.seed)
        agent = CalibrationAgent(device, DESIGN_VALUES, planner=planner, make_plots=False)
        with redirect_stdout(io.StringIO()):
            success = agent.bring_up()
            if success:
                device.advance_time(12, f_q_shift_mhz=scenario.drift_khz / 1e3, t1_scale=scenario.t1_scale)
                success = agent.recalibrate(freq_tolerance_khz=MAX_FREQUENCY_ERROR_KHZ)
        metrics = calibration_metrics(agent, device.true.to_dict(), success=success)
        passed = (
            success
            and metrics.get("frequency_error_khz", float("inf")) <= MAX_FREQUENCY_ERROR_KHZ
            and metrics.get("amplitude_error_abs", float("inf")) <= MAX_AMPLITUDE_ERROR
        )
        cases.append({**asdict(scenario), **metrics, "passed": passed})
    return Benchmark(cases)


def _champion_version(client) -> str | None:
    try:
        model = client.get_registered_model(MODEL_NAME)
    except MlflowException as exc:
        if exc.error_code != "RESOURCE_DOES_NOT_EXIST":
            raise
        return None
    return model.aliases.get(CHAMPION_ALIAS)


def _register_planner() -> str:
    wrapper = Path(__file__).with_name("planner_model.py").resolve()
    planner_source = Path(__file__).with_name("planner.py").resolve()
    example = json.dumps({
        "experiment": "ramsey",
        "depends_on": ["rabi_amplitude"],
        "diagnosis": "undersampled",
        "parameters": {"t_max": 10.0, "detuning_mhz": 4.0, "points": 101},
        "metrics": {},
    })
    logged = mlflow.pyfunc.log_model(
        name="planner",
        python_model=str(wrapper),
        artifacts={"planner_source": str(planner_source)},
        input_example=[example],
        pip_requirements=[f"mlflow=={mlflow.__version__}"],
    )
    return mlflow.register_model(logged.model_uri, MODEL_NAME).version


def _qualification_report(candidate: Benchmark) -> dict:
    return {
        "benchmark_version": BENCHMARK_VERSION,
        "thresholds": {
            "frequency_error_khz": MAX_FREQUENCY_ERROR_KHZ,
            "amplitude_error_abs": MAX_AMPLITUDE_ERROR,
        },
        "candidate": candidate.to_dict(),
        "incumbent": None,
        "promoted": False,
        "decision": "qualification only",
    }


def qualify(*, promote: bool = False, tracking_uri: str | None = None) -> dict:
    if not promote:
        return _qualification_report(evaluate(Planner()))

    client = configure_tracking(tracking_uri)
    experiment = mlflow.set_experiment(QUALIFICATION_EXPERIMENT)
    tags = {RUN_KIND_TAG: "qualification", METRIC_VERSION_TAG: BENCHMARK_VERSION}
    with mlflow.start_run(experiment_id=experiment.experiment_id, tags=tags):
        champion = _champion_version(client)
        candidate = evaluate(Planner())
        report = _qualification_report(candidate)
        incumbent = None
        if champion is not None:
            incumbent = evaluate(RegisteredPlanner(f"models:/{MODEL_NAME}/{champion}"))
            report["incumbent"] = {"version": champion, **incumbent.to_dict()}
        if candidate.rank is None:
            report["decision"] = "candidate failed the tolerance checks"
        elif incumbent and incumbent.rank is not None and candidate.rank >= incumbent.rank:
            report["decision"] = "candidate did not beat the champion"
        elif _champion_version(client) != champion:
            report["decision"] = "champion alias changed during evaluation"
        else:
            version = _register_planner()
            report["registered_version"] = version
            if _champion_version(client) == champion:
                client.set_registered_model_alias(MODEL_NAME, CHAMPION_ALIAS, version)
                report["promoted"] = True
                report["decision"] = "candidate beat the champion" if champion else "qualified first champion"
            else:
                report["decision"] = "champion alias changed during registration"

        mlflow.log_metrics({"passed": int(candidate.passed), "promoted": int(report["promoted"])})
        if candidate.rank is not None:
            mlflow.log_metrics(dict(zip(("mean_scaled_error", "mean_steps"), candidate.rank, strict=True)))
        mlflow.log_dict(report, "qualification.json")
        return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--promote", action="store_true", help="Compare and update the MLflow registry.")
    parser.add_argument("--tracking-uri", help="MLflow tracking URI.")
    parser.add_argument("--report", type=Path, help="Write the JSON report to this path.")
    args = parser.parse_args(argv)
    report = qualify(promote=args.promote, tracking_uri=args.tracking_uri)
    output = json.dumps(report, indent=2, allow_nan=False)
    print(output)
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(output + "\n", encoding="utf-8")
    return 0 if report["candidate"]["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

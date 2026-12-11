import json
from types import SimpleNamespace

import numpy as np
import pytest

from heartbeat import qualification
from heartbeat.experiments import Ramsey
from heartbeat.tracking import (
    CALIBRATION_EXPERIMENT,
    calibration_run,
    configure_tracking,
)


@pytest.fixture
def tracking_store(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    return f"sqlite:///{(tmp_path / 'tracking.db').as_posix()}"


def test_tracking_records_fit_metrics_and_failed_runs(tracking_store, tmp_path):
    device = SimpleNamespace(shots_used=200)
    agent = SimpleNamespace(
        state={"f_q": 5.00002, "amp_pi": 0.43},
        status={"ramsey": "calibrated"},
        phase_snapshots={},
        device=device,
        events=[{
            "phase": "recalibration",
            "kind": "run",
            "node": "ramsey",
            "seq": 1,
            "metrics": {"r2": np.float32(0.9), "unused": np.nan},
            "fit_parameters": {"tau": 20.0},
            "fit_residual_std": 0.01,
        }],
    )
    truth = {"recalibration": {"f_q": 5.0, "amp_pi": 0.42}}
    with calibration_run({"seed": 22, "tracking_uri": tracking_store}, tracking_uri=tracking_store) as log:
        log.record(agent, truth, success=True)
    client = configure_tracking(tracking_store)
    run = client.get_run(log.run_id)
    assert run.info.status == "FINISHED"
    assert run.data.params == {"seed": "22"}
    assert run.data.metrics["frequency_error_khz"] == pytest.approx(20.0)
    assert run.data.metrics["amplitude_error_abs"] == pytest.approx(0.01)
    assert run.data.metrics["fit.recalibration.ramsey.parameter.tau"] == pytest.approx(20.0)
    assert run.data.metrics["calibration_steps"] == 1
    details = client.download_artifacts(log.run_id, "calibration.json", str(tmp_path))
    with open(details, encoding="utf-8") as file:
        assert json.load(file)["events"][0]["metrics"]["unused"] is None

    with pytest.raises(RuntimeError, match="bad run"):
        with calibration_run({"seed": 7}, tracking_uri=tracking_store) as failed:
            raise RuntimeError("bad run")
    experiment = client.get_experiment_by_name(CALIBRATION_EXPERIMENT)
    run = client.get_run(failed.run_id)
    assert run.info.experiment_id == experiment.experiment_id
    assert run.info.status == "FAILED"
    assert run.data.metrics["success"] == 0


def test_registry_loads_frozen_policy_and_retains_champion_on_tie_or_loss(tracking_store, monkeypatch):
    benchmark = qualification.Benchmark([
        {"frequency_error_khz": 1.0, "amplitude_error_abs": 0.001, "calibration_steps": 8, "passed": True},
    ])
    evaluated = []

    def evaluate(planner):
        evaluated.append(type(planner).__name__)
        return benchmark

    monkeypatch.setattr(qualification, "evaluate", evaluate)
    first = qualification.qualify(promote=True, tracking_uri=tracking_store)
    assert first["promoted"]
    version = first["registered_version"]
    model_uri = f"models:/{qualification.MODEL_NAME}@{qualification.CHAMPION_ALIAS}"
    saved = qualification.load_planner(model_uri, tracking_store)
    experiment = Ramsey()
    params = experiment.default_params({})
    expected = qualification.Planner().plan(experiment, "undersampled", params, {})
    assert saved.plan(experiment, "undersampled", params, {}) == expected

    with monkeypatch.context() as patch:
        patch.setattr(qualification.Planner, "plan", lambda *_: qualification.Action("escalate", "changed"))
        reloaded = qualification.load_planner(model_uri, tracking_store)
        assert reloaded.plan(experiment, "undersampled", params, {}) == expected

    tie = qualification.qualify(promote=True, tracking_uri=tracking_store)
    assert tie["decision"] == "candidate did not beat the champion"
    assert evaluated == ["Planner", "Planner", "RegisteredPlanner"]

    def worse(planner):
        if isinstance(planner, qualification.RegisteredPlanner):
            return benchmark
        return qualification.Benchmark([{**benchmark.cases[0], "frequency_error_khz": 10.0}])

    monkeypatch.setattr(qualification, "evaluate", worse)
    loss = qualification.qualify(promote=True, tracking_uri=tracking_store)
    assert loss["decision"] == "candidate did not beat the champion"
    client = configure_tracking(tracking_store)
    current = client.get_model_version_by_alias(qualification.MODEL_NAME, qualification.CHAMPION_ALIAS)
    assert current.version == version
    assert len(client.search_model_versions(f"name = '{qualification.MODEL_NAME}'")) == 1

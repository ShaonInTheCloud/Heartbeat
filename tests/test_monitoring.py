import json
from types import SimpleNamespace

from mlflow import MlflowClient

from heartbeat.monitoring import build_report, main, read_runs
from heartbeat.tracking import CALIBRATION_EXPERIMENT, METRIC_VERSION


def run(run_id, status="FINISHED", **metrics):
    return SimpleNamespace(
        info=SimpleNamespace(run_id=run_id, status=status),
        data=SimpleNamespace(metrics=metrics),
    )


def test_monitoring_compares_nonoverlapping_windows():
    runs = [
        run("r2", frequency_error_khz=25, amplitude_error_abs=0.024, calibration_steps=10, success=0),
        run("r1", frequency_error_khz=21, amplitude_error_abs=0.020, calibration_steps=12, success=1),
        run("b2", frequency_error_khz=5, amplitude_error_abs=0.004, calibration_steps=6, success=1),
        run("b1", frequency_error_khz=3, amplitude_error_abs=0.002, calibration_steps=8, success=1),
    ]

    report = build_report(runs, baseline_count=2, recent_count=2)

    assert report["status"] == "drift"
    assert report["recent"]["run_ids"] == ["r2", "r1"]
    assert report["baseline"]["run_ids"] == ["b2", "b1"]
    assert report["metrics"]["frequency_error_khz"]["recent"] == 23
    assert report["metrics"]["failure_rate"]["recent"] == 0.5
    assert report["metrics"]["failure_rate"]["baseline"] == 0.0
    assert all(metric["status"] == "drift" for metric in report["metrics"].values())


def test_missing_history_and_missing_metrics_are_reported():
    history = [
        run("r1", frequency_error_khz=8, calibration_steps=6, success=1),
        run("b1", frequency_error_khz=5, amplitude_error_abs=0.01, calibration_steps=5, success=1),
    ]

    report = build_report(history, baseline_count=1, recent_count=1)
    assert report["status"] == "insufficient_data"
    assert report["metrics"]["frequency_error_khz"]["status"] == "ok"
    assert report["metrics"]["amplitude_error_abs"]["recent_samples"] == 0
    assert report["metrics"]["amplitude_error_abs"]["increase"] is None

    report = build_report(history[:1], baseline_count=1, recent_count=1)
    assert report["baseline"]["observed"] == 0
    assert report["status"] == "insufficient_data"
    assert all(metric["status"] == "insufficient_data" for metric in report["metrics"].values())


def test_exact_threshold_does_not_flag_drift():
    report = build_report(
        [
            run("r", frequency_error_khz=20, amplitude_error_abs=0.06, calibration_steps=8, success=1),
            run("b", frequency_error_khz=10, amplitude_error_abs=0.05, calibration_steps=6, success=1),
        ],
        baseline_count=1,
        recent_count=1,
    )
    assert report["status"] == "ok"


def test_monitoring_cli_reads_real_mlflow_runs(tmp_path, capsys):
    uri = f"sqlite:///{(tmp_path / 'tracking.db').as_posix()}"
    client = MlflowClient(tracking_uri=uri)
    assert read_runs(client, 2) == []
    experiment = client.create_experiment(CALIBRATION_EXPERIMENT, artifact_location=(tmp_path / "artifacts").as_uri())

    def save(start, end, status=None, kind="calibration", version=METRIC_VERSION):
        created = client.create_run(
            experiment,
            start_time=start,
            tags={"heartbeat.run_kind": kind, "heartbeat.metric_version": version},
        ).info.run_id
        if status == "FINISHED":
            client.log_metric(created, "success", 1)
        if status:
            client.set_terminated(created, status=status, end_time=end)
        return created

    baseline = save(start=20, end=50, status="FINISHED")
    failure = save(start=10, end=60, status="FAILED")
    save(start=64, end=70, status="FINISHED", kind="qualification")
    save(start=65, end=75, status="FINISHED", version="other")
    save(start=66, end=80, status="KILLED")
    save(start=67, end=None)

    output = tmp_path / "reports" / "monitoring.json"
    result = main([
        "--tracking-uri", uri,
        "--baseline-runs", "1",
        "--recent-runs", "1",
        "--output", str(output),
    ])

    report = json.loads(output.read_text(encoding="utf-8"))
    assert result == 1
    assert report["status"] == "drift"
    assert report["recent"]["run_ids"] == [failure]
    assert report["baseline"]["run_ids"] == [baseline]
    assert report["metrics"]["frequency_error_khz"]["status"] == "insufficient_data"
    assert report["metrics"]["failure_rate"]["recent"] == 1
    assert json.loads(capsys.readouterr().out) == report

"""Run the full demo: bring-up from rough design values, then drift + recalibration.

    python run_demo.py                 # default seed
    python run_demo.py --seed 7 --out runs/seed7
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

from heartbeat.agent import CalibrationAgent
from heartbeat.defaults import DESIGN_VALUES as DESIGN_VALUES
from heartbeat.device import SimulatedTransmon
from heartbeat.qualification import load_planner
from heartbeat.report import write_report
from heartbeat.tracking import calibration_run


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out", type=Path, default=Path("runs/latest"))
    ap.add_argument("--drift-khz", type=float, default=420.0, help="qubit frequency drift injected (kHz)")
    ap.add_argument("--t1-scale", type=float, default=0.6, help="T1 multiplier injected with drift")
    ap.add_argument("--freq-tolerance-khz", type=float, default=50.0)
    ap.add_argument("--no-plots", action="store_true", help="skip the plots for a quick run")
    ap.add_argument("--tracking-uri", help="MLflow URL or SQLite URI, overriding MLFLOW_TRACKING_URI")
    ap.add_argument("--planner-model", help="load a planner from the MLflow registry using a models:/ URI")
    args = ap.parse_args(argv)
    if not math.isfinite(args.drift_khz):
        ap.error("--drift-khz must be finite")
    if not math.isfinite(args.t1_scale) or args.t1_scale <= 0:
        ap.error("--t1-scale must be finite and positive")
    if not math.isfinite(args.freq_tolerance_khz) or args.freq_tolerance_khz <= 0:
        ap.error("--freq-tolerance-khz must be finite and positive")
    if args.planner_model and not args.planner_model.startswith("models:/"):
        ap.error("--planner-model must be an MLflow models:/ URI")

    device = SimulatedTransmon(seed=args.seed)
    run_params = {
        "seed": args.seed,
        "drift_khz": args.drift_khz,
        "t1_scale": args.t1_scale,
        "freq_tolerance_khz": args.freq_tolerance_khz,
        "planner_model": args.planner_model or "built-in",
    }

    with calibration_run(run_params, tracking_uri=args.tracking_uri) as run:
        planner = load_planner(args.planner_model, args.tracking_uri) if args.planner_model else None
        agent = CalibrationAgent(device, DESIGN_VALUES, out_dir=args.out, make_plots=not args.no_plots, planner=planner)
        print("=" * 70, "\nPHASE 1: bring-up from design values\n" + "=" * 70)
        truth = {"bring-up": device.true.to_dict()}
        success = agent.bring_up()
        if success:
            print("=" * 70, "\nPHASE 2: 12 hours later, the chip has drifted\n" + "=" * 70)
            device.advance_time(12, f_q_shift_mhz=args.drift_khz / 1e3, t1_scale=args.t1_scale)
            truth["recalibration"] = device.true.to_dict()
            success = agent.recalibrate(freq_tolerance_khz=args.freq_tolerance_khz)

        path = write_report(agent, truth, args.out,
                            drift_info={"f_q_shift_khz": args.drift_khz, "t1_scale": args.t1_scale})
        run.record(agent, truth, success=success, report_path=path)
    print("\nFinal status:", agent.status)
    print("Report written to", path)
    return 0 if success else 1


if __name__ == "__main__":
    raise SystemExit(main())

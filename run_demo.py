"""Run the full demo: bring-up from rough design values, then drift + recalibration.

    python run_demo.py                 # default seed
    python run_demo.py --seed 7 --out runs/seed7
"""

from __future__ import annotations

import argparse
import copy

from heartbeat.agent import CalibrationAgent
from heartbeat.device import SimulatedTransmon
from heartbeat.report import write_report

# Rough "chip design" values the agent starts from. Real bring-up starts like
# this too: the fabricated chip never lands exactly on its design targets.
DESIGN_VALUES = {
    "f_res": 7.100,   # GHz   (true value is ~23 MHz away)
    "f_q": 5.000,     # GHz   (true value is ~37 MHz away)
    "amp_pi": 0.20,   # a.u.  (true value ~0.43)
    "t1_us": 20.0,
    "t2_us": 10.0,
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out", default="runs/latest")
    ap.add_argument("--drift-khz", type=float, default=420.0, help="qubit frequency drift injected (kHz)")
    ap.add_argument("--t1-scale", type=float, default=0.6, help="T1 multiplier injected with drift")
    args = ap.parse_args()

    device = SimulatedTransmon(seed=args.seed)
    agent = CalibrationAgent(device, DESIGN_VALUES, out_dir=args.out)

    print("=" * 70, "\nPHASE 1: bring-up from design values\n" + "=" * 70)
    truth = {"bring-up": copy.deepcopy(device.true.to_dict())}
    agent.bring_up()

    print("=" * 70, "\nPHASE 2: 12 hours later, the chip has drifted\n" + "=" * 70)
    device.advance_time(12, f_q_shift_mhz=args.drift_khz / 1e3, t1_scale=args.t1_scale)
    truth["recalibration"] = copy.deepcopy(device.true.to_dict())
    agent.recalibrate()

    path = write_report(agent, truth, args.out,
                        drift_info={"f_q_shift_khz": args.drift_khz, "t1_scale": args.t1_scale})
    print("\nFinal status:", agent.status)
    print("Report written to", path)


if __name__ == "__main__":
    main()

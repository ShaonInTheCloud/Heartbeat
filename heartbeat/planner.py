"""Planner contract and the rule-based calibration policy."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal, Protocol

MAX_POINTS = 401


@dataclass
class Action:
    kind: Literal["retry", "upstream", "escalate"]
    reason: str
    params: dict | None = None
    target: str | None = None


class Planner:
    """Turns a diagnosis into a concrete next step."""

    def plan(self, exp: ExperimentContext, diagnosis: str, p: dict, m: dict) -> Action:
        p = dict(p)
        name = exp.name

        if diagnosis == "no_feature":
            p["span"] *= 3
            p["points"] = min(MAX_POINTS, int(p["points"] * 2))
            return Action("retry", f"Widening the search window to {p['span'] * 1e3:.0f} MHz "
                                   f"with {p['points']} points.", p)

        if diagnosis == "feature_at_edge":
            p["center"] = m["f0"]
            p["span"] *= 1.5
            return Action("retry", f"Re-centring on {m['f0']:.5f} GHz with a {p['span'] * 1e3:.0f} MHz window.", p)

        if diagnosis == "coarse_resolution":
            p["center"] = m["f0"]
            p["span"] = max(12 * m["fwhm"], 0.004)
            p["points"] = 101
            return Action("retry", f"Fine scan: {p['span'] * 1e3:.1f} MHz around {m['f0']:.5f} GHz.", p)

        if diagnosis == "low_snr":
            key = "averages" if "averages" in p else "nshots"
            p[key] = int(p[key] * 4)
            return Action("retry", f"Increasing {key} 4× to {p[key]} to beat the noise.", p)

        if diagnosis == "poor_fit":
            key = "averages" if "averages" in p else "nshots"
            p[key] = int(p[key] * 2)
            p["points"] = min(MAX_POINTS, int(p["points"] * 1.5))
            return Action("retry", f"Taking more data ({p['points']} points, {key}={p[key]}) for a cleaner fit.", p)

        if diagnosis == "low_contrast":
            return Action("upstream", f"Low contrast points to a bad upstream parameter; "
                                      f"re-running {exp.depends_on[0]}.", target=exp.depends_on[0])

        if diagnosis == "window_too_short":
            if name == "rabi_amplitude":
                if p["max_amp"] >= 1.0:
                    return Action("escalate", "Already at the hardware amplitude limit and still no full "
                                              "oscillation. The drive line may be broken; needs a human.")
                est = m.get("amp_pi", p["max_amp"])
                p["max_amp"] = round(min(1.0, max(2 * p["max_amp"], 2.5 * est)), 3)
                return Action("retry", f"Extending amplitude sweep to {p['max_amp']:.2f}.", p)
            if name == "t1":
                p["t_max"] = round(5 * m["t1_us"], 1)
                return Action("retry", f"Extending delay window to {p['t_max']:.0f} us (≈5× T1 estimate).", p)
            if name == "ramsey":
                p["t_max"] *= 2
                p["points"] = min(MAX_POINTS, int(p["points"] * 2))
                return Action("retry", f"Doubling Ramsey window to {p['t_max']:.0f} us.", p)

        if diagnosis == "undersampled":
            needed = math.ceil(p["t_max"] * p["detuning_mhz"] * 8) + 1
            if needed <= MAX_POINTS:
                p["points"] = needed
                return Action("retry", f"Raising sample count to {needed} (8 points per fringe) "
                                       f"before spending any machine time.", p)
            p["detuning_mhz"] = round((MAX_POINTS - 1) / (8 * p["t_max"]), 2)
            p["points"] = MAX_POINTS
            return Action("retry", f"Lowering detuning to {p['detuning_mhz']} MHz so the fringe can be sampled.", p)

        if diagnosis == "sign_ambiguity":
            p["detuning_mhz"] *= 2
            needed = math.ceil(p["t_max"] * p["detuning_mhz"] * 8) + 1
            p["points"] = min(MAX_POINTS, max(p["points"], needed))
            return Action("retry", f"Doubling the detuning to {p['detuning_mhz']} MHz.", p)

        return Action("escalate", f"No recovery strategy for '{diagnosis}'. Handing over to a human.")


class ExperimentContext(Protocol):
    @property
    def name(self) -> str: ...

    @property
    def depends_on(self) -> tuple[str, ...]: ...


class CalibrationPlanner(Protocol):
    """Select a recovery action using observable measurements and sweep settings."""

    def plan(self, exp: ExperimentContext, diagnosis: str, p: dict, m: dict) -> Action: ...

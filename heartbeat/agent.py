"""The calibration agent.

Loop for every node in the calibration graph:

    plan sweep -> preflight check -> run on hardware -> fit -> INSPECT
         ^                                                     |
         |---- adjust params / go upstream / escalate <--- fail

Every decision is written to a plain-English log so a human can audit why
the agent did what it did.
"""

from __future__ import annotations

import math
from dataclasses import asdict
from pathlib import Path

from . import report
from .experiments import ALL_EXPERIMENTS
from .graph import CalibrationGraph
from .inspector import RuleBasedInspector
from .planner import MAX_POINTS as MAX_POINTS
from .planner import Action as Action
from .planner import CalibrationPlanner
from .planner import Planner as Planner


class CalibrationAgent:
    def __init__(self, device, initial_state: dict, inspector=None, out_dir="runs/latest",
                 max_attempts: int = 6, make_plots: bool = True, *, planner: CalibrationPlanner | None = None):
        self.device = device
        self.state = dict(initial_state)
        self.initial_state = dict(initial_state)
        self.experiments = ALL_EXPERIMENTS
        self.graph = CalibrationGraph(self.experiments)
        self.inspector = inspector or RuleBasedInspector()
        self.planner = planner if planner is not None else Planner()
        self.max_attempts = max_attempts
        self.out_dir = Path(out_dir)
        self.make_plots = make_plots
        self.events: list[dict] = []
        self.status = {n: "uncalibrated" for n in self.experiments}
        self.phase = "bring-up"
        self.phase_snapshots: dict = {}
        self.learned_params: dict = {}   # sweep settings that worked last time, per node

    # ------------------------------------------------------------------ #
    def _record(self, **kw):
        kw.setdefault("phase", self.phase)
        kw["seq"] = len(self.events) + 1
        self.events.append(kw)
        kind = kw.get("kind")
        if kind == "note":
            tag = "NOTE" if kw.get("passed") is not False else "ALERT"
        else:
            tag = "PASS" if kw.get("passed") else ("PRE " if kind == "preflight" else "FAIL")
        line = f"[{kw['phase']}] {kw['node']} #{kw.get('attempt', '-')} {tag}: {kw.get('explanation', '')}"
        if kw.get("action"):
            line += f" -> {kw['action']}"
        print(line)
        return kw

    def note(self, node: str, text: str, **kw):
        return self._record(node=node, kind="note", explanation=text, **kw)

    # ------------------------------------------------------------------ #
    def _starting_params(self, exp) -> dict:
        """Default sweep, improved by whatever settings worked last time.

        The sweep centre always follows the current calibration state.
        """
        p = exp.default_params(self.state)
        learned = self.learned_params.get(exp.name, {})
        p.update({k: v for k, v in learned.items() if k != "center"})
        return p

    def run_node(self, name: str, params: dict | None = None, allow_upstream: bool = True) -> bool:
        exp = self.experiments[name]
        p = dict(params or self._starting_params(exp))
        upstream_used = False

        for attempt in range(1, self.max_attempts + 1):
            # 1. Preflight: catch bad sweep design before using machine time.
            issues = exp.preflight(p)
            if issues:
                diag, msg = issues[0]
                action = self.planner.plan(exp, diag, p, {})
                self._record(node=name, attempt=attempt, kind="preflight", passed=False, diagnosis=diag,
                             explanation=msg, action=action.reason, planned_action=asdict(action), params=p)
                if action.kind != "retry":
                    return self._fail(name, action.reason)
                p = action.params
                continue

            # 2. Measure and analyse.
            x, y = exp.run(self.device, self.state, p)
            analysis = exp.analyze(x, y, p, self.state)
            residual_std = analysis.fit.residual_std
            fit_details = {
                "fit_parameters": dict(analysis.fit.params),
                "fit_residual_std": residual_std if math.isfinite(residual_std) else None,
            }

            # 3. Inspect.
            verdict = self.inspector.inspect(name, analysis.metrics, p)
            plot = None
            if self.make_plots:
                plot = report.save_plot(self.out_dir, len(self.events) + 1, exp, x, y, analysis,
                                        verdict, attempt, self.phase)

            if verdict.passed:
                before = {k: self.state.get(k) for k in exp.updates}
                self.state.update({k: v for k, v in analysis.extracted.items() if v is not None})
                after = {k: self.state.get(k) for k in exp.updates}
                self.status[name] = "calibrated"
                self.learned_params[name] = dict(p)
                self._record(node=name, attempt=attempt, kind="run", passed=True, diagnosis="ok",
                             explanation=verdict.explanation, warnings=verdict.warnings, params=p,
                             metrics=analysis.metrics, plot=plot, before=before, after=after, **fit_details)
                for w in verdict.warnings:
                    print(f"    warning: {w}")
                return True

            # 4. Decide what to do next.
            action = self.planner.plan(exp, verdict.diagnosis, p, analysis.metrics)
            self._record(node=name, attempt=attempt, kind="run", passed=False, diagnosis=verdict.diagnosis,
                         explanation=verdict.explanation, action=action.reason, planned_action=asdict(action), params=p,
                         metrics=analysis.metrics, plot=plot, **fit_details)

            if action.kind == "upstream":
                if not allow_upstream or upstream_used:
                    return self._fail(name, "Upstream fix already tried, still failing.")
                upstream_used = True
                for stale in [action.target] + self.graph.descendants(action.target):
                    if self.status[stale] == "calibrated":
                        self.status[stale] = "stale"
                if not self.run_node(action.target, allow_upstream=False):
                    return self._fail(name, f"Upstream node {action.target} could not be recovered.")
                p = self._starting_params(exp)
                continue
            if action.kind == "escalate":
                return self._fail(name, action.reason)
            p = action.params

        return self._fail(name, f"Gave up after {self.max_attempts} attempts.")

    def _fail(self, name, reason):
        self.status[name] = "failed"
        self.note(name, f"ESCALATING TO HUMAN: {reason}", passed=False)
        return False

    # ------------------------------------------------------------------ #
    def bring_up(self) -> bool:
        """Full calibration from rough design values."""
        self.phase = "bring-up"
        shots0 = self.device.shots_used
        for name in self.graph.order():
            parents = self.experiments[name].depends_on
            if any(self.status[p] == "failed" for p in parents):
                self.status[name] = "skipped"
                self.note(name, "Skipped because a parent node failed.")
                continue
            self.run_node(name)
        self.phase_snapshots["bring-up"] = {"state": dict(self.state), "shots": self.device.shots_used - shots0}
        return all(s == "calibrated" for s in self.status.values())

    def recalibrate(
        self, freq_tolerance_khz: float = 50.0, t1_alarm_drop: float = 0.3, *, max_frequency_checks: int = 3,
    ) -> bool:
        """After drift: cheap health checks first, fix only what moved."""
        if not math.isfinite(freq_tolerance_khz) or freq_tolerance_khz <= 0:
            raise ValueError("Frequency tolerance must be positive and finite.")
        if max_frequency_checks < 1:
            raise ValueError("At least one Ramsey check is required.")
        self.phase = "recalibration"
        shots0 = self.device.shots_used
        prev = dict(self.state)

        for check in range(max_frequency_checks):
            if not self.run_node("ramsey"):
                break
            residual = self.events[-1]["metrics"]["freq_error_khz"]
            if abs(residual) <= freq_tolerance_khz:
                if check == 0:
                    self.note("ramsey", f"Frequency within tolerance ({residual:+.1f} kHz). "
                                        "No further correction needed.")
                else:
                    self.note("ramsey", f"Residual error after correction: {residual:+.1f} kHz (verified).")
                break
            if check + 1 == max_frequency_checks:
                self._fail("ramsey", f"Residual error {residual:+.1f} kHz exceeds "
                                     f"±{freq_tolerance_khz:g} kHz after {max_frequency_checks} checks.")
                break
            self.note("ramsey", f"Measured frequency error {residual:+.1f} kHz exceeds "
                                f"±{freq_tolerance_khz:g} kHz. Measuring again after correction.")

        self.run_node("rabi_amplitude")
        rel = (self.state["amp_pi"] - prev["amp_pi"]) / prev["amp_pi"]
        self.note("rabi_amplitude", f"π-amplitude changed by {rel * 100:+.2f}%.")

        if self.run_node("t1"):
            drop = 1 - self.state["t1_us"] / prev["t1_us"]
            if drop > t1_alarm_drop:
                self.note("t1", f"T1 fell {drop * 100:.0f}% ({prev['t1_us']:.1f} → "
                                f"{self.state['t1_us']:.1f} us). This can't be fixed by recalibration; it "
                                f"often means a defect (TLS) has moved near the qubit. Flagging for a human.",
                          passed=False)
        self.phase_snapshots["recalibration"] = {"state": dict(self.state), "shots": self.device.shots_used - shots0}
        return all(self.status[n] == "calibrated" for n in ("ramsey", "rabi_amplitude", "t1"))

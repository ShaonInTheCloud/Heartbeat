"""Calibration experiments.

Each experiment knows four things:
    1. default_params(state)  - how to set up a sweep from the current calibration
    2. preflight(params)      - sanity checks on the sweep *before* using machine time
    3. run(device, state, p)  - acquire data from the (simulated) hardware
    4. analyze(x, y, p, st)   - fit the data and extract physics + quality metrics

Judging whether a result is good enough is NOT done here: that is the
inspector's job (see inspector.py). Keeping "measure" and "judge" separate
is what lets us swap the rule-based inspector for an LLM/VLM later.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import fitting
from .fitting import FitResult


@dataclass
class Analysis:
    fit: FitResult
    metrics: dict = field(default_factory=dict)
    extracted: dict = field(default_factory=dict)   # values to write into calibration state


class Experiment:
    name = "base"
    title = ""
    depends_on: tuple = ()
    updates: tuple = ()
    x_label = "x"
    y_label = "y"

    def default_params(self, state) -> dict: ...
    def preflight(self, p: dict) -> list[tuple[str, str]]:
        return []
    def sweep(self, p: dict) -> np.ndarray: ...
    def run(self, device, state, p: dict) -> tuple[np.ndarray, np.ndarray]: ...
    def analyze(self, x, y, p: dict, state) -> Analysis: ...


def _spectroscopy_metrics(x, fit: FitResult, height_key: str) -> dict:
    span = x[-1] - x[0]
    step = x[1] - x[0]
    if not fit.ok:
        return {"fit_ok": False, "r2": 0.0, "snr": 0.0}
    f0, fwhm = fit.params["f0"], abs(fit.params["fwhm"])
    margin = min(f0 - x[0], x[-1] - f0) / span
    return {
        "fit_ok": True,
        "r2": fit.r2,
        "snr": abs(fit.params[height_key]) / max(fit.residual_std, 1e-9),
        "f0": f0,
        "fwhm": fwhm,
        "edge_margin": float(margin),           # <0 means outside the window
        "step_over_fwhm": float(step / fwhm),   # >0.5 means the line is barely resolved
        "fwhm_over_span": float(fwhm / span),   # ~1 means we fitted the noise floor
    }


# ---------------------------------------------------------------------- #
class ResonatorSpectroscopy(Experiment):
    name = "resonator_spectroscopy"
    title = "Resonator spectroscopy"
    updates = ("f_res",)
    x_label = "Readout frequency (GHz)"
    y_label = "|S21| (a.u.)"

    def default_params(self, state):
        return {"center": state["f_res"], "span": 0.020, "points": 101, "averages": 100}

    def sweep(self, p):
        return np.linspace(p["center"] - p["span"] / 2, p["center"] + p["span"] / 2, int(p["points"]))

    def run(self, device, state, p):
        x = self.sweep(p)
        return x, device.resonator_spectroscopy(x, p["averages"])

    def analyze(self, x, y, p, state):
        fit = fitting.fit_dip(x, y)
        m = _spectroscopy_metrics(x, fit, "depth")
        return Analysis(fit, m, {"f_res": m.get("f0")})


class QubitSpectroscopy(Experiment):
    name = "qubit_spectroscopy"
    title = "Qubit spectroscopy"
    depends_on = ("resonator_spectroscopy",)
    updates = ("f_q",)
    x_label = "Drive frequency (GHz)"
    y_label = "P(1)"

    def default_params(self, state):
        return {"center": state["f_q"], "span": 0.040, "points": 81, "nshots": 500}

    def sweep(self, p):
        return np.linspace(p["center"] - p["span"] / 2, p["center"] + p["span"] / 2, int(p["points"]))

    def run(self, device, state, p):
        x = self.sweep(p)
        return x, device.qubit_spectroscopy(x, state["f_res"], p["nshots"])

    def analyze(self, x, y, p, state):
        fit = fitting.fit_peak(x, y)
        m = _spectroscopy_metrics(x, fit, "height")
        return Analysis(fit, m, {"f_q": m.get("f0")})


class RabiAmplitude(Experiment):
    name = "rabi_amplitude"
    title = "Rabi amplitude"
    depends_on = ("qubit_spectroscopy",)
    updates = ("amp_pi",)
    x_label = "Drive amplitude (a.u.)"
    y_label = "P(1)"

    def default_params(self, state):
        return {"max_amp": round(min(1.0, 2.5 * state["amp_pi"]), 3), "points": 41, "nshots": 1000}

    def preflight(self, p):
        if p["max_amp"] > 1.0:
            return [("hardware_limit", f"Requested amplitude {p['max_amp']:.2f} exceeds the hardware limit of 1.0.")]
        return []

    def sweep(self, p):
        return np.linspace(0, p["max_amp"], int(p["points"]))

    def run(self, device, state, p):
        x = self.sweep(p)
        return x, device.rabi_amplitude(x, state["f_q"], state["f_res"], p["nshots"])

    def analyze(self, x, y, p, state):
        fit = fitting.fit_rabi(x, y)
        if not fit.ok:
            return Analysis(fit, {"fit_ok": False, "r2": 0.0})
        period = fit.params["period"]
        m = {
            "fit_ok": True,
            "r2": fit.r2,
            "contrast": fit.params["amplitude"],
            "periods_in_window": p["max_amp"] / period,
            "amp_pi": period / 2,
        }
        return Analysis(fit, m, {"amp_pi": period / 2})


class Ramsey(Experiment):
    name = "ramsey"
    title = "Ramsey (fine frequency)"
    depends_on = ("rabi_amplitude",)
    updates = ("f_q", "t2_us")
    x_label = "Delay (us)"
    y_label = "P(1)"

    def default_params(self, state):
        return {"t_max": 10.0, "points": 101, "detuning_mhz": 4.0, "nshots": 500}

    def preflight(self, p):
        dt = p["t_max"] / (p["points"] - 1)
        pts_per_period = 1 / (p["detuning_mhz"] * dt)
        if pts_per_period < 6:
            return [("undersampled",
                     f"Only {pts_per_period:.1f} samples per fringe period at {p['detuning_mhz']} MHz detuning "
                     f"(need >= 6). The fringe would alias and give a wrong frequency.")]
        return []

    def sweep(self, p):
        return np.linspace(0, p["t_max"], int(p["points"]))

    def run(self, device, state, p):
        x = self.sweep(p)
        return x, device.ramsey(x, state["f_q"], p["detuning_mhz"], state["amp_pi"], state["f_res"], p["nshots"])

    def analyze(self, x, y, p, state):
        fit = fitting.fit_ramsey(x, y)
        if not fit.ok:
            return Analysis(fit, {"fit_ok": False, "r2": 0.0})
        fringe = fit.params["freq"]                              # MHz
        error_mhz = fringe - p["detuning_mhz"]                   # = f_drive - f_q
        f_q_new = state["f_q"] - error_mhz * 1e-3
        m = {
            "fit_ok": True,
            "r2": fit.r2,
            "fringe_mhz": fringe,
            "freq_error_khz": error_mhz * 1e3,
            "oscillations": fringe * p["t_max"],
            "contrast": abs(fit.params["amplitude"]) * 2,
            "t2_us": fit.params["tau"],
            "window_over_t2": p["t_max"] / fit.params["tau"],
        }
        return Analysis(fit, m, {"f_q": f_q_new, "t2_us": fit.params["tau"]})


class T1(Experiment):
    name = "t1"
    title = "T1 energy relaxation"
    depends_on = ("rabi_amplitude",)
    updates = ("t1_us",)
    x_label = "Delay (us)"
    y_label = "P(1)"

    def default_params(self, state):
        return {"t_max": round(2 * state["t1_us"], 1), "points": 41, "nshots": 1000}

    def sweep(self, p):
        return np.linspace(0, p["t_max"], int(p["points"]))

    def run(self, device, state, p):
        x = self.sweep(p)
        return x, device.t1_decay(x, state["f_q"], state["amp_pi"], state["f_res"], p["nshots"])

    def analyze(self, x, y, p, state):
        fit = fitting.fit_exp(x, y)
        if not fit.ok:
            return Analysis(fit, {"fit_ok": False, "r2": 0.0})
        tau = fit.params["tau"]
        m = {
            "fit_ok": True,
            "r2": fit.r2,
            "t1_us": tau,
            "window_over_t1": p["t_max"] / tau,
            "contrast": fit.params["amplitude"],
        }
        return Analysis(fit, m, {"t1_us": tau})


ALL_EXPERIMENTS = {e.name: e for e in (ResonatorSpectroscopy(), QubitSpectroscopy(), RabiAmplitude(), Ramsey(), T1())}

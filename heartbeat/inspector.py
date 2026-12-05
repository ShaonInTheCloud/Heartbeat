"""The inspector: looks at an analysed result and decides pass / fail.

This is where a calibration engineer's judgement is written down as explicit
quality gates. Every verdict carries:
    - a diagnosis code   (machine-readable, drives the planner)
    - an explanation     (plain English, for the human-auditable log)

The RuleBasedInspector is deterministic and fully testable. An LLM or VLM
inspector (e.g. NVIDIA Ising Calibration reading the plot image) can be
dropped in later by implementing the same `inspect()` method.
"""

from __future__ import annotations

from dataclasses import dataclass, field

# Quality gates. Kept in one place so they are easy to review and tune.
GATES = {
    "spec_min_r2": 0.85,
    "spec_noise_r2": 0.5,
    "spec_min_snr": 5.0,
    "spec_min_edge_margin": 0.1,
    "spec_max_step_over_fwhm": 0.4,
    "rabi_min_r2": 0.9,
    "rabi_min_contrast": 0.3,
    "rabi_min_periods": 1.0,
    "ramsey_min_r2": 0.8,
    "ramsey_min_contrast": 0.3,
    "ramsey_min_oscillations": 2.0,
    "ramsey_max_error_fraction": 0.8,
    "t1_min_r2": 0.9,
    "t1_min_window": 3.0,
    "t1_max_window": 12.0,
}


@dataclass
class Verdict:
    passed: bool
    diagnosis: str
    explanation: str
    warnings: list = field(default_factory=list)


def _mhz(ghz: float) -> str:
    return f"{ghz * 1e3:.2f} MHz"


class RuleBasedInspector:
    name = "rule-based"

    def __init__(self, gates: dict | None = None):
        self.g = {**GATES, **(gates or {})}

    def inspect(self, exp_name: str, metrics: dict, params: dict) -> Verdict:
        fn = getattr(self, f"_inspect_{exp_name}")
        return fn(metrics, params)

    # -------------------------------------------------------------- #
    def _spectroscopy(self, m, p, what):
        g = self.g
        if (not m.get("fit_ok") or m["r2"] < g["spec_noise_r2"]
                or m["step_over_fwhm"] > 1.0 or m["fwhm_over_span"] > 0.5):
            return Verdict(False, "no_feature",
                           f"I can't see a {what} in this window "
                           f"({_mhz(p['span'])} wide around {p['center']:.4f} GHz). The best fit has "
                           f"R²={m.get('r2', 0):.2f}, which means it is fitting noise, not a real line.")
        if m["edge_margin"] < g["spec_min_edge_margin"]:
            return Verdict(False, "feature_at_edge",
                           f"There is a {what} at {m['f0']:.5f} GHz, but it sits at the edge of the sweep, "
                           f"so the fit can't be trusted. I'll re-centre on it.")
        if m["snr"] < g["spec_min_snr"]:
            return Verdict(False, "low_snr",
                           f"A {what} is visible at {m['f0']:.5f} GHz but the signal-to-noise ratio is only "
                           f"{m['snr']:.1f} (need ≥ {g['spec_min_snr']}). More averaging needed.")
        if m["step_over_fwhm"] > g["spec_max_step_over_fwhm"]:
            return Verdict(False, "coarse_resolution",
                           f"Found the {what} at {m['f0']:.5f} GHz, but the frequency step is "
                           f"{m['step_over_fwhm']:.2f}× the linewidth ({_mhz(m['fwhm'])}), so the centre is "
                           f"poorly resolved. I'll zoom in for a fine scan.")
        if m["r2"] < g["spec_min_r2"]:
            return Verdict(False, "poor_fit",
                           f"The {what} at {m['f0']:.5f} GHz is visible but the Lorentzian fit is weak "
                           f"(R²={m['r2']:.2f}).")
        return Verdict(True, "ok",
                       f"Clean {what} at {m['f0']:.5f} GHz, linewidth {_mhz(m['fwhm'])}, "
                       f"SNR {m['snr']:.0f}, R²={m['r2']:.3f}. Accepting.")

    def _inspect_resonator_spectroscopy(self, m, p):
        return self._spectroscopy(m, p, "resonator dip")

    def _inspect_qubit_spectroscopy(self, m, p):
        return self._spectroscopy(m, p, "qubit peak")

    # -------------------------------------------------------------- #
    def _inspect_rabi_amplitude(self, m, p):
        g = self.g
        if not m.get("fit_ok"):
            return Verdict(False, "poor_fit", "The cosine fit failed to converge on the Rabi data.")
        if m["contrast"] < g["rabi_min_contrast"]:
            return Verdict(False, "low_contrast",
                           f"Rabi oscillations have only {m['contrast']:.2f} contrast (need ≥ "
                           f"{g['rabi_min_contrast']}). The drive is probably off-resonant, so the qubit "
                           f"frequency from spectroscopy is likely wrong. Going back upstream.")
        if m["r2"] < g["rabi_min_r2"]:
            return Verdict(False, "poor_fit", f"Rabi fit quality is low (R²={m['r2']:.2f}).")
        if m["periods_in_window"] < g["rabi_min_periods"]:
            return Verdict(False, "window_too_short",
                           f"Only {m['periods_in_window']:.2f} of a full oscillation is visible up to amplitude "
                           f"{p['max_amp']:.2f}. The π-amplitude estimate ({m['amp_pi']:.3f}) is an "
                           f"extrapolation, so I'll extend the amplitude range.")
        return Verdict(True, "ok",
                       f"{m['periods_in_window']:.1f} clean Rabi periods, contrast {m['contrast']:.2f}, "
                       f"R²={m['r2']:.3f}. π-pulse amplitude = {m['amp_pi']:.4f}.")

    # -------------------------------------------------------------- #
    def _inspect_ramsey(self, m, p):
        g = self.g
        if not m.get("fit_ok"):
            return Verdict(False, "poor_fit", "The damped-cosine fit failed on the Ramsey data.")
        if m["contrast"] < g["ramsey_min_contrast"]:
            return Verdict(False, "low_contrast",
                           f"Ramsey fringe contrast is only {m['contrast']:.2f}. The π/2 pulses are probably "
                           f"miscalibrated, so I'm going back to re-run the Rabi calibration.")
        if m["r2"] < g["ramsey_min_r2"]:
            return Verdict(False, "poor_fit", f"Ramsey fit quality is low (R²={m['r2']:.2f}).")
        if m["oscillations"] < g["ramsey_min_oscillations"]:
            return Verdict(False, "window_too_short",
                           f"Only {m['oscillations']:.1f} fringes in the window: not enough to pin down the "
                           f"frequency. Extending the delay range.")
        if abs(m["freq_error_khz"]) > g["ramsey_max_error_fraction"] * p["detuning_mhz"] * 1e3:
            return Verdict(False, "sign_ambiguity",
                           f"The frequency error ({m['freq_error_khz']:.0f} kHz) is close to the "
                           f"{p['detuning_mhz']} MHz detuning, so its sign is ambiguous. Increasing the detuning.")
        warnings = []
        if m["window_over_t2"] < 0.3:
            warnings.append(f"T2* estimate ({m['t2_us']:.1f} us) is rough: the window covers only "
                            f"{m['window_over_t2']:.2f}× T2*.")
        return Verdict(True, "ok",
                       f"{m['oscillations']:.1f} clean fringes at {m['fringe_mhz']:.4f} MHz. The drive was off by "
                       f"{m['freq_error_khz']:+.1f} kHz, so I'm correcting the qubit frequency. "
                       f"T2* ≈ {m['t2_us']:.1f} us.", warnings)

    # -------------------------------------------------------------- #
    def _inspect_t1(self, m, p):
        g = self.g
        if not m.get("fit_ok"):
            return Verdict(False, "poor_fit", "The exponential fit failed on the T1 data.")
        if m["r2"] < g["t1_min_r2"]:
            return Verdict(False, "poor_fit", f"T1 fit quality is low (R²={m['r2']:.2f}).")
        if m["window_over_t1"] < g["t1_min_window"]:
            return Verdict(False, "window_too_short",
                           f"The window ({p['t_max']:.0f} us) covers only {m['window_over_t1']:.1f}× T1 "
                           f"(need ≥ {g['t1_min_window']}×), so the baseline is not reached and T1 is biased. "
                           f"Extending to about 5× the current estimate ({m['t1_us']:.1f} us).")
        warnings = []
        if m["window_over_t1"] > g["t1_max_window"]:
            warnings.append(f"Window is {m['window_over_t1']:.0f}× T1, most points sit on the baseline. "
                            f"Consider a shorter sweep next time.")
        return Verdict(True, "ok", f"Clean exponential decay, T1 = {m['t1_us']:.1f} us, R²={m['r2']:.3f}.", warnings)

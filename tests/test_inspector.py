"""Quality gates: each failure mode must get the right diagnosis."""

import pytest

from heartbeat.agent import Planner
from heartbeat.experiments import ALL_EXPERIMENTS as E
from heartbeat.inspector import RuleBasedInspector

insp = RuleBasedInspector()
SPEC_P = {"center": 5.0, "span": 0.04, "points": 81, "nshots": 500}
GOOD_SPEC = {"fit_ok": True, "r2": 0.97, "snr": 40, "f0": 5.0, "fwhm": 0.002,
             "edge_margin": 0.5, "step_over_fwhm": 0.25, "fwhm_over_span": 0.05}


def spec(**kw):
    return {**GOOD_SPEC, **kw}


@pytest.mark.parametrize("metrics, expected", [
    (spec(), "ok"),
    (spec(r2=0.05, step_over_fwhm=12), "no_feature"),
    (spec(edge_margin=0.02), "feature_at_edge"),
    (spec(snr=3), "low_snr"),
    (spec(step_over_fwhm=0.7), "coarse_resolution"),
    (spec(r2=0.7), "poor_fit"),
])
def test_spectroscopy_diagnoses(metrics, expected):
    assert insp.inspect("qubit_spectroscopy", metrics, SPEC_P).diagnosis == expected


@pytest.mark.parametrize("metrics, expected", [
    ({"fit_ok": True, "r2": 0.99, "contrast": 0.9, "periods_in_window": 1.2, "amp_pi": 0.43}, "ok"),
    ({"fit_ok": True, "r2": 0.99, "contrast": 0.9, "periods_in_window": 0.4, "amp_pi": 0.43}, "window_too_short"),
    ({"fit_ok": True, "r2": 0.99, "contrast": 0.1, "periods_in_window": 1.2, "amp_pi": 0.43}, "low_contrast"),
])
def test_rabi_diagnoses(metrics, expected):
    assert insp.inspect("rabi_amplitude", metrics, {"max_amp": 0.5}).diagnosis == expected


def test_t1_short_window():
    m = {"fit_ok": True, "r2": 0.99, "t1_us": 42, "window_over_t1": 0.95, "contrast": 0.9}
    assert insp.inspect("t1", m, {"t_max": 40}).diagnosis == "window_too_short"


def test_ramsey_sign_ambiguity():
    m = {"fit_ok": True, "r2": 0.99, "fringe_mhz": 0.6, "freq_error_khz": -3400, "oscillations": 6,
         "contrast": 0.9, "t2_us": 28, "window_over_t2": 0.36}
    assert insp.inspect("ramsey", m, {"detuning_mhz": 4.0}).diagnosis == "sign_ambiguity"


def test_ramsey_preflight_catches_aliasing():
    issues = E["ramsey"].preflight({"t_max": 10, "points": 101, "detuning_mhz": 4.0})
    assert issues and issues[0][0] == "undersampled"


def test_every_verdict_has_an_explanation():
    v = insp.inspect("qubit_spectroscopy", spec(edge_margin=0.02), SPEC_P)
    assert len(v.explanation) > 20 and "edge" in v.explanation


# ---- planner -------------------------------------------------------------
def test_planner_widens_on_no_feature():
    a = Planner().plan(E["qubit_spectroscopy"], "no_feature", SPEC_P, {})
    assert a.kind == "retry" and a.params["span"] == pytest.approx(0.12)


def test_planner_goes_upstream_on_low_contrast():
    a = Planner().plan(E["rabi_amplitude"], "low_contrast", {"max_amp": 0.5}, {})
    assert a.kind == "upstream" and a.target == "qubit_spectroscopy"


def test_planner_escalates_at_hardware_limit():
    a = Planner().plan(E["rabi_amplitude"], "window_too_short", {"max_amp": 1.0}, {"amp_pi": 0.9})
    assert a.kind == "escalate"

"""Fits must recover known parameters from simulated data."""

import numpy as np
import pytest

from heartbeat.device import SimulatedTransmon
from heartbeat.experiments import ALL_EXPERIMENTS as E

TRUE_STATE = {"f_res": 7.1234, "f_q": 5.0371, "amp_pi": 0.43, "t1_us": 42.0, "t2_us": 28.0}


@pytest.fixture
def device():
    return SimulatedTransmon(seed=11)


def run(device, name, **overrides):
    exp = E[name]
    p = {**exp.default_params(TRUE_STATE), **overrides}
    x, y = exp.run(device, TRUE_STATE, p)
    return exp.analyze(x, y, p, TRUE_STATE)


def test_resonator_frequency_recovered(device):
    a = run(device, "resonator_spectroscopy")
    assert a.extracted["f_res"] == pytest.approx(device.true.f_res, abs=100e-6)   # within 100 kHz


def test_qubit_frequency_recovered(device):
    a = run(device, "qubit_spectroscopy")
    assert a.extracted["f_q"] == pytest.approx(device.true.f_q, abs=200e-6)


def test_pi_amplitude_recovered(device):
    a = run(device, "rabi_amplitude", max_amp=1.0)
    assert a.extracted["amp_pi"] == pytest.approx(device.true.amp_pi, rel=0.02)


def test_ramsey_measures_known_detuning(device):
    state = dict(TRUE_STATE, f_q=TRUE_STATE["f_q"] + 300e-6)   # drive 300 kHz too high
    exp = E["ramsey"]
    p = {**exp.default_params(state), "points": 321}
    x, y = exp.run(device, state, p)
    a = exp.analyze(x, y, p, state)
    assert a.metrics["freq_error_khz"] == pytest.approx(300, abs=20)
    assert a.extracted["f_q"] == pytest.approx(device.true.f_q, abs=20e-6)


def test_t1_recovered(device):
    a = run(device, "t1", t_max=200.0)
    assert a.extracted["t1_us"] == pytest.approx(device.true.t1_us, rel=0.1)


def test_off_resonant_readout_kills_contrast(device):
    """Physics check: with readout far from the resonator, Rabi contrast collapses."""
    bad = dict(TRUE_STATE, f_res=TRUE_STATE["f_res"] + 0.01)
    exp = E["rabi_amplitude"]
    p = {**exp.default_params(bad), "max_amp": 1.0}
    x, y = exp.run(device, bad, p)
    assert np.ptp(y) < 0.2

import numpy as np
import pytest

from heartbeat.device import SimulatedTransmon
from heartbeat.experiments import Ramsey
from heartbeat.quantum import rabi_excitation, ramsey_excitation


def test_rabi_square_pulse_includes_drive_detuning():
    pi_amplitude = 0.43
    amps = np.asarray([0.0, pi_amplitude, 2 * pi_amplitude])
    resonant = rabi_excitation(amps, pi_amplitude, 0.0, pulse_ns=40.0)
    detuned = rabi_excitation(amps, pi_amplitude, 0.05, pulse_ns=40.0)

    assert resonant == pytest.approx([0.0, 1.0, 0.0])
    assert detuned[0] == pytest.approx(0.0)
    assert detuned[1] < 0.1


def test_ramsey_dephasing_damps_phase_fringe():
    delays = np.asarray([0.0, 0.5, 1.0])
    measured = ramsey_excitation(delays, fringe_mhz=1.0, t2_us=4.0, pulse_ratio=1.0)

    assert measured == pytest.approx([0.0, (1 + np.exp(-0.125)) / 2, (1 - np.exp(-0.25)) / 2])
    assert ramsey_excitation([0.0], fringe_mhz=1.0, t2_us=4.0, pulse_ratio=0.5) == pytest.approx([0.25])


def test_ramsey_recovers_t2_star_from_shot_noisy_circuit():
    device = SimulatedTransmon(seed=11)
    state = device.true.to_dict()
    state["f_q"] += 300e-6
    exp = Ramsey()
    params = {"t_max": 30.0, "points": 321, "detuning_mhz": 1.5, "nshots": 4096}
    x, y = exp.run(device, state, params)
    analysis = exp.analyze(x, y, params, state)

    assert analysis.metrics["freq_error_khz"] == pytest.approx(300.0, abs=20.0)
    assert analysis.extracted["t2_us"] == pytest.approx(device.true.t2_us, rel=0.10)
    assert device.shots_used == 321 * 4096

"""End-to-end: the agent must calibrate from rough design values and handle drift."""

import pytest

from heartbeat.agent import CalibrationAgent
from heartbeat.device import SimulatedTransmon, TrueParams
from heartbeat.graph import CalibrationGraph
from heartbeat.experiments import ALL_EXPERIMENTS
from run_demo import DESIGN_VALUES


def make_agent(seed=3, **true_overrides):
    dev = SimulatedTransmon(TrueParams(**true_overrides), seed=seed)
    return dev, CalibrationAgent(dev, DESIGN_VALUES, make_plots=False)


def test_graph_order_respects_dependencies():
    order = CalibrationGraph(ALL_EXPERIMENTS).order()
    assert order.index("resonator_spectroscopy") < order.index("qubit_spectroscopy") < order.index("rabi_amplitude")
    assert order.index("rabi_amplitude") < order.index("ramsey")


def test_bring_up_reaches_true_values():
    dev, agent = make_agent()
    assert agent.bring_up()
    s, t = agent.state, dev.true
    assert s["f_res"] == pytest.approx(t.f_res, abs=150e-6)
    assert s["f_q"] == pytest.approx(t.f_q, abs=30e-6)       # Ramsey-level accuracy: 30 kHz
    assert s["amp_pi"] == pytest.approx(t.amp_pi, rel=0.03)
    assert s["t1_us"] == pytest.approx(t.t1_us, rel=0.15)


def test_every_decision_is_logged_in_plain_english():
    _, agent = make_agent()
    agent.bring_up()
    assert agent.events and all(e["explanation"] for e in agent.events)
    assert any(not e.get("passed") for e in agent.events), "rough start should force at least one retry"


def test_recalibration_tracks_frequency_drift():
    dev, agent = make_agent()
    agent.bring_up()
    dev.advance_time(12, f_q_shift_mhz=0.42, t1_scale=1.0)
    assert agent.recalibrate()
    assert agent.state["f_q"] == pytest.approx(dev.true.f_q, abs=30e-6)


def test_t1_drop_raises_alert():
    dev, agent = make_agent()
    agent.bring_up()
    dev.advance_time(12, f_q_shift_mhz=0.0, t1_scale=0.5)
    agent.recalibrate()
    assert any(e["kind"] == "note" and e.get("passed") is False and "T1 fell" in e["explanation"] for e in agent.events)


def test_impossible_device_escalates_instead_of_looping():
    """A qubit that needs more drive than the hardware allows must be handed to a human."""
    _, agent = make_agent(amp_pi=2.0)
    agent.bring_up()
    assert agent.status["rabi_amplitude"] == "failed"
    assert agent.status["ramsey"] == "skipped"
    assert any("ESCALATING TO HUMAN" in e["explanation"] for e in agent.events)

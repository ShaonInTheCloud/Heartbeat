import pytest

from heartbeat.agent import Action, CalibrationAgent
from heartbeat.device import SimulatedTransmon
from run_demo import DESIGN_VALUES


def test_agent_accepts_a_planner_at_its_preflight_boundary():
    class StopPlanner:
        def __init__(self):
            self.calls = []

        def plan(self, exp, diagnosis, params, metrics):
            self.calls.append((exp.name, diagnosis, params["points"], metrics))
            return Action("escalate", "Escalate this preflight failure.")

    planner = StopPlanner()
    device = SimulatedTransmon()
    agent = CalibrationAgent(device, DESIGN_VALUES, make_plots=False, planner=planner)

    assert not agent.run_node("ramsey")
    assert planner.calls == [("ramsey", "undersampled", 101, {})]
    assert agent.events[0]["planned_action"] == {
        "kind": "escalate", "reason": "Escalate this preflight failure.", "params": None, "target": None,
    }
    assert agent.status["ramsey"] == "failed"
    assert device.shots_used == 0


@pytest.mark.parametrize(("residuals", "passed"), [([85, 65, 20], True), ([85, 65, 60], False)])
def test_frequency_verification_uses_bounded_number_of_checks(monkeypatch, residuals, passed):
    agent = CalibrationAgent(SimulatedTransmon(), DESIGN_VALUES, make_plots=False)
    values = iter(residuals)
    calls = []

    def run_node(name):
        calls.append(name)
        agent.status[name] = "calibrated"
        if name == "ramsey":
            agent.events.append({"metrics": {"freq_error_khz": next(values)}})
        return True

    monkeypatch.setattr(agent, "run_node", run_node)
    assert agent.recalibrate(freq_tolerance_khz=50, max_frequency_checks=3) is passed
    assert calls.count("ramsey") == 3
    assert agent.status["ramsey"] == ("calibrated" if passed else "failed")

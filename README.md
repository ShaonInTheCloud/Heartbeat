# Heartbeat: an agentic calibration loop for a simulated superconducting qubit

An agent that calibrates a (simulated) transmon qubit **from rough chip-design values to a fully tuned qubit**, without a human. It runs each experiment, fits the data, judges the result against explicit quality gates, and when something fails it **diagnoses why and decides what to do next**: widen the search, re-centre, take more data, go back upstream, or hand over to a human. Every decision is logged in plain English, so a person can audit it.

> *The name comes from IQM's line "the team that gives quantum a heartbeat". A calibrated qubit is one that's alive and working, and this agent keeps it that way.*

It then handles the day-2 problem too: after the chip **drifts**, it runs cheap health checks, corrects only what moved, verifies the correction, and raises an alert for problems that recalibration can't fix (like a T1 drop).

> **Why this project:** calibration is the quiet bottleneck of quantum computing. In 2026, IQM and NVIDIA demonstrated *agentic calibration* of a 20-qubit superconducting QPU using NVIDIA Ising vision-language models. NVIDIA's open-source Quantum Calibration Agent Blueprint provides the agent machinery but leaves out the concrete calibration content: experiment sequences, quality gates and failure-handling logic. This project builds exactly that layer, end to end, on a simulator anyone can run.

## Results (default demo, `python run_demo.py`)

**Bring-up from design values** (the agent never sees the true values; the simulator uses them only to score it):

| Parameter | Start (design) | Agent | True | Error |
|---|---|---|---|---|
| Resonator frequency | 7.100000 GHz | 7.123395 GHz | 7.123400 GHz | −5.4 kHz |
| Qubit frequency | 5.000000 GHz | 5.037100 GHz | 5.037100 GHz | < 0.1 kHz |
| π-pulse amplitude | 0.200 | 0.4289 | 0.4300 | −0.3 % |
| T1 | 20 µs | 41.2 µs | 42.0 µs | −1.9 % |

**Recalibration after 12 h of drift** (qubit +420 kHz, T1 × 0.6, hidden from the agent): qubit frequency recovered to within **0.2 kHz** and verified by a second Ramsey; the T1 drop was flagged for a human.

**Robustness:** 60 random seeds, 60 successful bring-ups and recalibrations. Worst-case errors: qubit frequency 0.6 kHz, π-amplitude 0.5 %, T1 4.1 %.

## What the agent's log looks like

```
[bring-up] qubit_spectroscopy #1 FAIL: I can't see a qubit peak in this window (40.00 MHz wide around
           5.0000 GHz). The best fit has R²=0.11, which means it is fitting noise, not a real line.
           -> Widening the search window to 120 MHz with 162 points.
[bring-up] qubit_spectroscopy #2 PASS: Clean qubit peak at 5.03706 GHz, linewidth 2.11 MHz, SNR 55.
[bring-up] ramsey #1 PRE : Only 2.5 samples per fringe period at 4.0 MHz detuning (need >= 6). The fringe
           would alias and give a wrong frequency.
           -> Raising sample count to 321 (8 points per fringe) before spending any machine time.
[recalibration] ramsey #- NOTE: Qubit frequency had drifted by +420 kHz (tolerance ±50 kHz).
           Correction applied; verifying with a second Ramsey.
[recalibration] t1 #- ALERT: T1 fell 40% (41.2 → 24.7 us). This can't be fixed by recalibration; it
           often means a defect (TLS) has moved near the qubit. Flagging for a human.
```

The full run report with every plot is in [`runs/latest/report.md`](runs/latest/report.md).

## How it works

```mermaid
graph TD
    resonator_spectroscopy --> qubit_spectroscopy
    qubit_spectroscopy --> rabi_amplitude
    rabi_amplitude --> ramsey
    rabi_amplitude --> t1
```

For every node in the **calibration graph**:

```
plan sweep -> preflight check -> run on hardware -> fit -> INSPECT -> pass: write to calibration state
     ^                                                        |
     +------ adjust params / go upstream / escalate <---- fail (with a diagnosis)
```

| Module | Role |
|---|---|
| `heartbeat/device.py` | Simulated transmon: readout resonator, qubit, decoherence (T1, T2*), readout errors, shot noise, slow drift. Holds the hidden "truth". |
| `heartbeat/experiments.py` | The five experiments: sweep design, preflight checks, acquisition, fitting, extracted physics. |
| `heartbeat/fitting.py` | Lorentzian, cosine, damped-cosine and exponential models with multi-start fitting. |
| `heartbeat/inspector.py` | **The judgement layer.** Quality gates turn fit metrics into a verdict plus diagnosis plus plain-English explanation. |
| `heartbeat/agent.py` | Planner (diagnosis to action) and the agent loop: retries, upstream recovery, escalation, learned sweep settings, recalibration. |
| `heartbeat/graph.py` | Dependency graph: run order, and which nodes go stale when a parent changes. |
| `heartbeat/report.py` | Plots for every attempt, Markdown report, JSON calibration record. |

### Failure modes the agent handles

| Diagnosis | Example cause | Agent's response |
|---|---|---|
| `no_feature` | Resonance outside the sweep window | Widen the window (and add points) |
| `feature_at_edge` | Line found but at the edge | Re-centre on it |
| `low_snr` | Too few averages | 4× averaging |
| `coarse_resolution` | Line found with a coarse step | Zoom in for a fine scan |
| `window_too_short` | Rabi period or T1 longer than the sweep | Extend the window using the current estimate |
| `undersampled` (preflight) | Ramsey sampling would alias | Fix the sweep *before* using machine time |
| `sign_ambiguity` | Frequency error close to the Ramsey detuning | Increase the detuning |
| `low_contrast` | Upstream parameter wrong (e.g. qubit frequency) | Mark downstream nodes stale, re-run the parent, retry |
| Hardware limit or repeated failure | Broken drive line, impossible device | **Escalate to a human** instead of looping |

### The physics in one paragraph per experiment

- **Resonator spectroscopy:** sweep the readout tone; the readout resonator shows up as a dip in transmission. Everything else depends on reading out at this frequency.
- **Qubit spectroscopy:** sweep a drive tone; when it hits the qubit's 0→1 transition, the excited-state population peaks. Gives the qubit frequency to about 100 kHz.
- **Rabi amplitude:** sweep the drive amplitude of a fixed-length pulse; the population oscillates. Half a period is the π pulse (the X gate).
- **Ramsey:** π/2, wait, π/2 with a deliberate detuning. The fringe frequency reveals how far the drive is from the qubit to about 1 kHz, plus the dephasing time T2*.
- **T1:** π pulse, then wait; the excited state decays exponentially. T1 is the energy relaxation time.

## Run it

```bash
pip install -r requirements.txt
python run_demo.py                      # writes runs/latest/report.md + plots
python run_demo.py --seed 7 --drift-khz 800 --t1-scale 0.9 --out runs/seed7
pytest -q                               # 28 tests
```

## Testing

The test suite treats the agent like any other system under test:

- **Fit accuracy:** each fit recovers known parameters from simulated data.
- **Quality gates:** every failure mode gets the right diagnosis (parametrised tests).
- **Planner:** each diagnosis leads to the right action, including upstream recovery and escalation.
- **End to end:** bring-up reaches the true values; drift is tracked; a T1 drop raises an alert; an impossible device escalates instead of looping forever.

CI runs the suite on every push (`.github/workflows/tests.yml`).

## Limitations (honest list)

- Single qubit only; no couplers, two-qubit gates or crosstalk.
- Simplified physics: square pulses, no DRAG or leakage to the second excited state, idealised readout model.
- Single-sign Ramsey: a drift larger than the detuning can alias to a small apparent error. The fix is a two-sign (±detuning) Ramsey (see roadmap).
- The inspector is rule-based. It is deterministic and testable, but it is not yet an LLM or VLM.

## Roadmap

1. **LLM/VLM inspector:** implement the same `inspect()` interface with a vision-language model that reads the saved plot (a hosted LLM API, a fine-tuned open model such as Qwen3-VL, or NVIDIA Ising Calibration), and compare its verdicts against the rule-based gates.
2. **Evaluate on QCalEval:** score the inspector on NVIDIA and IQM's open calibration-plot benchmark.
3. **Two-sign Ramsey** to remove the drift-aliasing blind spot.
4. **Multi-qubit, parallel calibration:** several simulated qubits inspected concurrently, as in IQM's parallel agentic calibration.
5. DRAG calibration, readout optimisation, randomized benchmarking as the final gate-fidelity check.

## References

- IQM: *AI-driven agentic calibration with NVIDIA Ising* (April 2026)
- NVIDIA Ising: Quantum Calibration Agent Blueprint and QCalEval, <https://github.com/NVIDIA/Ising>
- Cao et al., *Agents for self-driving laboratories applied to quantum computing* (k-agents), arXiv:2412.07978
- Pasquale et al., *Qibocal: an open-source framework for calibration of self-hosted quantum devices*, arXiv:2410.00101

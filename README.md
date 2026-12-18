# Heartbeat: an agentic calibration loop for a simulated superconducting qubit

An agent that calibrates a (simulated) transmon qubit **from rough chip-design values to a fully tuned qubit**, without a human. It runs each experiment, fits the data, judges the result against explicit quality gates, and when something fails it **diagnoses why and decides what to do next**: widen the search, re-centre, take more data, go back upstream, or hand over to a human. Every decision is logged in plain English, so a person can audit it.

> *The name comes from IQM's line "the team that gives quantum a heartbeat". A calibrated qubit is one that's alive and working, and this agent keeps it that way.*

**Watch the 2-minute explainer:** [shaoninthecloud.github.io/Heartbeat](https://shaoninthecloud.github.io/Heartbeat/)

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
| T2* | 10 µs | 29.5 µs | 28.0 µs | +5.4 % |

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
| `heartbeat/device.py` | Simulated transmon with readout errors, shot noise, energy relaxation and slow drift. Holds the simulator's hidden reference values. |
| `heartbeat/quantum.py` | Qiskit Rabi statevector and Ramsey density-matrix evolution with dephasing. |
| `heartbeat/experiments.py` | The five experiments: sweep design, preflight checks, acquisition, fitting, extracted physics. |
| `heartbeat/fitting.py` | Lorentzian, cosine, damped-cosine and exponential models with multi-start fitting. |
| `heartbeat/inspector.py` | **The judgement layer.** Quality gates turn fit metrics into a verdict plus diagnosis plus plain-English explanation. |
| `heartbeat/agent.py` | Agent loop, retries, upstream recovery, learned sweep settings and bounded Ramsey verification after drift. |
| `heartbeat/planner.py` | Replaceable decision interface and the default rule-based planner. |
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

## Run a calibration

```bash
python -m pip install -r requirements.txt
python run_demo.py                      # writes runs/latest/report.md and plots
python run_demo.py --seed 7 --drift-khz 800 --t1-scale 0.9 --out runs/seed7
python run_demo.py --no-plots --out runs/quick
python -m pytest -q
```

Every demo run records the inputs, acquisition count, fit parameters and residuals, final errors, and a calibration report in the `heartbeat-calibration` MLflow experiment. The default store is `sqlite:///mlflow.db`. Set `MLFLOW_TRACKING_URI` or pass `--tracking-uri` to use another store.

## Tracking, monitoring and promotion

```mermaid
flowchart LR
    Planner[Planner] --> Agent[Calibration agent]
    Agent --> Sim[Qiskit Rabi and Ramsey simulation]
    Sim --> Fit[SciPy fits and quality checks]
    Fit --> Agent
    Agent --> Runs[(MLflow runs and reports)]
    Runs --> Drift[Drift report]
    Planner --> Bench[Fixed calibration scenarios]
    Registry[(MLflow planner registry)] --> Bench
    Bench -->|Qualified and better than champion| Registry
```

Open the tracking UI in a separate terminal with `mlflow ui --backend-store-uri sqlite:///mlflow.db`. Run the monitor and promotion checks in the project terminal.

```bash
python -m heartbeat.monitoring --output runs/monitoring.json
python -m heartbeat.qualification --report runs/qualification.json
python -m heartbeat.qualification --promote --report runs/promotion.json
python run_demo.py --planner-model 'models:/heartbeat-calibration-planner@champion' --out runs/champion
```

By default, the monitor compares the five latest completed calibrations with the prior ten. It flags increases in median frequency error, amplitude error and acquisition count, and in the failure rate. The default limits are 10 kHz, 0.01 normalized amplitude, two acquisitions and 20 percentage points of failure rate. For a smaller local trial, collect three runs and use `--baseline-runs 2 --recent-runs 1`. The report identifies insufficient data and exits with status 1 when it detects drift.

Qualification runs the candidate and the saved champion on the same simulated scenarios. A candidate must pass the calibration checks and stay within 50 kHz of the expected frequency and 0.02 of the expected normalized amplitude in every scenario. The gate compares mean scaled error first and mean acquisitions second. It keeps the current alias for a tie or regression. The first qualifying policy initializes the `champion` alias. [MLflow registry aliases](https://mlflow.org/docs/latest/ml/model-registry/workflow/)

The default planner passed all three held-out scenarios in the local benchmark. Its worst absolute frequency error was about 0.33 kHz, and its worst normalized amplitude error was 0.00113. Each scenario took 13 acquisitions.

### Run the app and MLflow in Docker

```bash
docker compose up --build --wait mlflow
docker compose run --rm app python run_demo.py --no-plots --out runs/docker
docker compose run --rm app python -m heartbeat.monitoring --output runs/monitoring.json
docker compose run --rm app python -m heartbeat.qualification --promote --report runs/promotion.json
docker compose down
```

The tracking UI listens on [localhost:5000](http://127.0.0.1:5000). The named volumes retain the database, MLflow artifacts and app reports between runs. The server serves artifacts through its HTTP endpoint. [MLflow tracking server](https://mlflow.org/docs/latest/self-hosting/architecture/tracking-server/)

## Testing

The test suite treats the agent like any other system under test:

- **Fit accuracy:** each fit recovers known parameters from simulated data.
- **Quality gates:** every failure mode gets the right diagnosis (parametrised tests).
- **Planner:** each diagnosis leads to the right action, including upstream recovery and escalation.
- **End to end:** bring-up reaches the true values; drift is tracked; a T1 drop raises an alert; an impossible device escalates instead of looping forever.

GitHub Actions runs Ruff, pytest, a tracked calibration, and qualification in a disposable registry on every push. It also checks the app and tracking server in Docker. To enable promotion from `main`, set the GitHub Actions repository variable `MLFLOW_TRACKING_URI` to a persistent tracking server that the runner can reach. If the server requires a bearer token, store it as the `MLFLOW_TRACKING_TOKEN` Actions secret. Shared registry promotion runs after the test and Docker jobs pass. [GitHub Actions](https://github.com/ShaonInTheCloud/Heartbeat/actions)

## Limitations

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

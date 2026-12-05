"""Plots and the human-readable calibration report."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

PASS_C, FAIL_C, DATA_C = "#1a9850", "#d73027", "#4c5a70"


def save_plot(out_dir: Path, seq: int, exp, x, y, analysis, verdict, attempt: int, phase: str) -> str:
    plots = Path(out_dir) / "plots"
    plots.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=110)
    ax.plot(x, y, "o", ms=3, color=DATA_C, alpha=0.75, label="data")
    if analysis.fit.ok:
        xd = np.linspace(x[0], x[-1], 800)
        ax.plot(xd, analysis.fit.curve(xd), "-", lw=2,
                color=PASS_C if verdict.passed else FAIL_C, label=f"fit (R²={analysis.fit.r2:.3f})")
    status = "PASS" if verdict.passed else f"FAIL: {verdict.diagnosis}"
    ax.set_title(f"{exp.title} | {phase}, attempt {attempt} | {status}", fontsize=10,
                 color=PASS_C if verdict.passed else FAIL_C)
    ax.set_xlabel(exp.x_label)
    ax.set_ylabel(exp.y_label)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, loc="best")
    fig.tight_layout()
    name = f"{seq:02d}_{phase}_{exp.name}_try{attempt}.png"
    fig.savefig(plots / name)
    plt.close(fig)
    return f"plots/{name}"


def _fmt(key, v):
    if v is None:
        return "-"
    if key in ("f_res", "f_q"):
        return f"{v:.6f} GHz"
    if key.endswith("_us"):
        return f"{v:.2f} us"
    return f"{v:.4f}"


def _err(key, cal, true):
    if key in ("f_res", "f_q"):
        return f"{(cal - true) * 1e6:+.1f} kHz"
    return f"{(cal - true) / true * 100:+.1f} %"


def write_report(agent, truth_by_phase: dict, out_dir: Path, drift_info: dict | None = None) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    keys = ["f_res", "f_q", "amp_pi", "t1_us", "t2_us"]
    labels = {"f_res": "Resonator frequency", "f_q": "Qubit frequency", "amp_pi": "π-pulse amplitude",
              "t1_us": "T1", "t2_us": "T2*"}

    L = ["# Heartbeat: calibration run report", "",
         f"Inspector: **{agent.inspector.name}** · Max attempts per node: {agent.max_attempts}", "",
         "## Calibration graph", "", "```mermaid", agent.graph.to_mermaid(), "```", ""]

    for phase, snap in agent.phase_snapshots.items():
        truth = truth_by_phase[phase]
        L += [f"## Result: {phase}", "",
              f"Machine time used: **{snap['shots']:,} shots**", "",
              "| Parameter | Starting value | Agent's value | True value (simulator) | Error |",
              "|---|---|---|---|---|"]
        start = agent.initial_state if phase == "bring-up" else agent.phase_snapshots["bring-up"]["state"]
        for k in keys:
            L.append(f"| {labels[k]} | {_fmt(k, start.get(k))} | {_fmt(k, snap['state'][k])} | "
                     f"{_fmt(k, truth[k])} | {_err(k, snap['state'][k], truth[k])} |")
        L.append("")
        if phase == "recalibration" and drift_info:
            L += ["Drift injected before this phase (hidden from the agent): "
                  f"qubit frequency {drift_info['f_q_shift_khz']:+.0f} kHz, T1 × {drift_info['t1_scale']:.2f}.", ""]

    L += ["## Agent decision log", "",
          "Every attempt, what the agent concluded, and what it did next.", ""]
    for e in agent.events:
        icon = "✅" if e.get("passed") else ("📝" if e["kind"] == "note" and e.get("passed") is None
                                             else ("🧪" if e["kind"] == "preflight" else "❌"))
        head = f"**{e['seq']}. [{e['phase']}] {e['node']}**"
        if e.get("attempt"):
            head += f", attempt {e['attempt']}"
        L.append(f"{icon} {head}: {e['explanation']}")
        if e.get("action"):
            L.append(f"  - **Next:** {e['action']}")
        for w in e.get("warnings") or []:
            L.append(f"  - ⚠️ {w}")
        if e.get("plot"):
            L.append(f"\n  ![{e['node']}]({e['plot']})")
        L.append("")

    path = out_dir / "report.md"
    path.write_text("\n".join(L), encoding="utf-8")

    data = {"final_state": agent.state, "status": agent.status, "phases": agent.phase_snapshots,
            "truth": truth_by_phase, "events": agent.events}
    (out_dir / "calibration.json").write_text(json.dumps(data, indent=2, default=float), encoding="utf-8")
    return path

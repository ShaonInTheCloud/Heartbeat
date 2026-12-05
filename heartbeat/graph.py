"""Calibration graph: experiments as nodes, dependencies as edges.

Same idea as graph-based calibration frameworks used in industry: a node can
only run once its parents are calibrated, and when a node's result changes,
everything downstream of it becomes stale.

    resonator_spectroscopy
            |
    qubit_spectroscopy
            |
      rabi_amplitude
         /       \\
     ramsey       t1
"""

from __future__ import annotations

from graphlib import TopologicalSorter


class CalibrationGraph:
    def __init__(self, experiments: dict):
        self.experiments = experiments
        self.parents = {name: tuple(e.depends_on) for name, e in experiments.items()}

    def order(self) -> list[str]:
        return list(TopologicalSorter(self.parents).static_order())

    def children(self, name: str) -> list[str]:
        return [n for n, ps in self.parents.items() if name in ps]

    def descendants(self, name: str) -> list[str]:
        out, stack = [], [name]
        while stack:
            for c in self.children(stack.pop()):
                if c not in out:
                    out.append(c)
                    stack.append(c)
        return [n for n in self.order() if n in out]

    def to_mermaid(self) -> str:
        lines = ["graph TD"]
        for child, ps in self.parents.items():
            for p in ps:
                lines.append(f"    {p} --> {child}")
        return "\n".join(lines)

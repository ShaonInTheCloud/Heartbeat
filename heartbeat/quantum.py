"""Qiskit evolution for the transmon's driven qubit subspace."""

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit.library import RXGate, RZGate
from qiskit.quantum_info import DensityMatrix, Kraus, Statevector

IDENTITY = np.eye(2)
PHASE_FLIP = np.diag([1, -1])


def rabi_excitation(amps, pi_amplitude: float, detuning_ghz: float, pulse_ns: float) -> np.ndarray:
    """Evaluate the same fixed-duration square pulse at each drive amplitude."""
    drive_angles = np.pi * np.asarray(amps) / pi_amplitude
    detuning_angle = 2 * np.pi * detuning_ghz * pulse_ns

    def population(drive_angle: float) -> float:
        # Rotate the XZ-plane drive axis onto Z, evolve, and rotate back.
        axis_angle = np.arctan2(drive_angle, detuning_angle)
        circuit = QuantumCircuit(1)
        circuit.ry(-axis_angle, 0)
        circuit.rz(np.hypot(drive_angle, detuning_angle), 0)
        circuit.ry(axis_angle, 0)
        return Statevector.from_instruction(circuit).probabilities()[1]

    return np.fromiter(
        (population(drive) for drive in drive_angles.flat), dtype=float, count=drive_angles.size
    ).reshape(drive_angles.shape)


def ramsey_excitation(delays_us, fringe_mhz: float, t2_us: float, pulse_ratio: float) -> np.ndarray:
    """Evaluate two π/2 pulses separated by phase accumulation and dephasing."""
    delays = np.asarray(delays_us)
    initial = DensityMatrix.from_label("0").evolve(RXGate(np.pi / 2))
    readout = RXGate(-np.pi / 2)
    # Treat amplitude mismatch as lost visibility. The channel preserves the
    # populations while damping the phase coherence between the two pulses.
    contrast = np.sin(np.pi * pulse_ratio / 2) ** 2
    visibility = contrast * np.exp(-delays / t2_us)

    def population(delay: float, coherent_fraction: float) -> float:
        phase = RZGate(2 * np.pi * fringe_mhz * delay)
        flip = (1 - coherent_fraction) / 2
        dephasing = Kraus([np.sqrt(1 - flip) * IDENTITY, np.sqrt(flip) * PHASE_FLIP])
        return initial.evolve(phase).evolve(dephasing).evolve(readout).probabilities()[1]

    return np.fromiter(
        (population(delay, fraction) for delay, fraction in zip(delays.flat, visibility.flat, strict=True)),
        dtype=float,
        count=delays.size,
    ).reshape(delays.shape)

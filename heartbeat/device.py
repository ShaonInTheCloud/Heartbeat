"""A simulated superconducting transmon qubit.

This stands in for real hardware. It holds the *true* physical parameters
(which the calibration agent is never allowed to read) and returns noisy
measurement data for each experiment, the way a real control stack would.

Units used everywhere in this project:
    frequencies  -> GHz
    Rabi pulses  -> ns
    delays       -> microseconds (us)
    amplitudes   -> arbitrary units in [0, 1] (hardware limit is 1.0)
"""

from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np


@dataclass
class TrueParams:
    """Physical truth of the chip. Hidden from the agent."""

    f_res: float = 7.1234          # readout resonator frequency (GHz)
    kappa: float = 0.0015          # resonator linewidth, FWHM (GHz) = 1.5 MHz
    f_q: float = 5.0371            # qubit 0->1 transition frequency (GHz)
    spec_linewidth: float = 0.002  # power-broadened qubit spectroscopy line (GHz)
    amp_pi: float = 0.43           # drive amplitude that gives a pi pulse
    pulse_ns: float = 40.0         # Rabi pulse duration (ns)
    t1_us: float = 42.0            # energy relaxation time (us)
    t2_us: float = 28.0            # Ramsey dephasing time T2* (us)
    readout_e0: float = 0.03       # P(read 1 | state 0)
    readout_e1: float = 0.06       # P(read 0 | state 1)

    def to_dict(self) -> dict:
        return asdict(self)


class SimulatedTransmon:
    """Noisy single-qubit device with slow parameter drift."""

    MAX_AMPLITUDE = 1.0

    def __init__(self, true: TrueParams | None = None, seed: int = 0):
        self.true = true or TrueParams()
        self.rng = np.random.default_rng(seed)
        self.hours = 0.0
        self.shots_used = 0  # a simple "machine time" counter

    # ------------------------------------------------------------------ #
    # Readout model
    # ------------------------------------------------------------------ #
    def _readout_contrast(self, f_readout: float) -> float:
        """Readout works only near the resonator; contrast falls off as a Lorentzian."""
        d = (f_readout - self.true.f_res) / (self.true.kappa / 2)
        return 1.0 / (1.0 + d**2)

    def _measure(self, p_excited: np.ndarray, nshots: int, f_readout: float) -> np.ndarray:
        """Turn excited-state probability into a noisy measured P(1)."""
        t = self.true
        p1 = t.readout_e0 + (1 - t.readout_e0 - t.readout_e1) * p_excited
        # Badly tuned readout: the two states become indistinguishable -> P(1) -> 0.5
        c = self._readout_contrast(f_readout)
        p1 = 0.5 + c * (p1 - 0.5)
        n = np.size(p_excited) * nshots
        self.shots_used += int(n)
        counts = self.rng.binomial(nshots, np.clip(p1, 0.0, 1.0))
        return counts / nshots

    # ------------------------------------------------------------------ #
    # Experiments (what the control stack can physically do)
    # ------------------------------------------------------------------ #
    def resonator_spectroscopy(self, freqs: np.ndarray, averages: int) -> np.ndarray:
        """Transmission amplitude |S21| vs readout frequency: a dip at f_res."""
        t = self.true
        lorentz = 1.0 / (1.0 + ((freqs - t.f_res) / (t.kappa / 2)) ** 2)
        signal = 1.0 - 0.6 * lorentz
        noise = self.rng.normal(0, 0.03 * np.sqrt(100 / averages), size=freqs.shape)
        self.shots_used += int(freqs.size * averages)
        return signal + noise

    def qubit_spectroscopy(self, freqs: np.ndarray, f_readout: float, nshots: int) -> np.ndarray:
        """Long saturating drive pulse: P(1) peaks when drive hits f_q."""
        t = self.true
        p_e = 0.5 / (1.0 + ((freqs - t.f_q) / (t.spec_linewidth / 2)) ** 2)
        return self._measure(p_e, nshots, f_readout)

    def _rotation_excitation(self, amps, f_drive):
        """Excited population after a square pulse (generalised Rabi formula)."""
        t = self.true
        omega = np.pi / t.pulse_ns * (np.asarray(amps) / t.amp_pi)   # rad/ns
        delta = 2 * np.pi * (f_drive - t.f_q)                          # rad/ns (GHz -> rad/ns)
        omega_eff = np.sqrt(omega**2 + delta**2)
        with np.errstate(invalid="ignore", divide="ignore"):
            p = np.where(omega_eff > 0, (omega / omega_eff) ** 2 * np.sin(omega_eff * t.pulse_ns / 2) ** 2, 0.0)
        return p

    def rabi_amplitude(self, amps: np.ndarray, f_drive: float, f_readout: float, nshots: int) -> np.ndarray:
        amps = np.clip(amps, 0, self.MAX_AMPLITUDE)
        return self._measure(self._rotation_excitation(amps, f_drive), nshots, f_readout)

    def ramsey(self, delays_us: np.ndarray, f_drive: float, detuning_mhz: float,
               amp_pi: float, f_readout: float, nshots: int) -> np.ndarray:
        """pi/2 - wait - pi/2 with a deliberate (virtual) detuning.

        Fringe frequency = detuning_mhz + (f_drive - f_q) in MHz.
        """
        t = self.true
        fringe_mhz = detuning_mhz + (f_drive - t.f_q) * 1e3
        r = amp_pi / t.amp_pi
        contrast = np.sin(np.pi * r / 2) ** 2  # imperfect pi/2 pulses reduce fringe contrast
        p_e = 0.5 * (1 - contrast * np.exp(-delays_us / t.t2_us) * np.cos(2 * np.pi * fringe_mhz * delays_us))
        return self._measure(p_e, nshots, f_readout)

    def t1_decay(self, delays_us: np.ndarray, f_drive: float, amp_pi: float,
                 f_readout: float, nshots: int) -> np.ndarray:
        p0 = float(self._rotation_excitation([amp_pi], f_drive)[0])
        p_e = p0 * np.exp(-delays_us / self.true.t1_us)
        return self._measure(p_e, nshots, f_readout)

    # ------------------------------------------------------------------ #
    # Drift: real qubits wander over hours (two-level-system defects etc.)
    # ------------------------------------------------------------------ #
    def advance_time(self, hours: float, f_q_shift_mhz: float | None = None,
                     t1_scale: float | None = None) -> dict:
        """Let the chip drift. Pass explicit values for reproducible demos."""
        t = self.true
        before = t.to_dict()
        shift = f_q_shift_mhz if f_q_shift_mhz is not None else self.rng.normal(0, 0.15) * np.sqrt(hours)
        t.f_q += shift * 1e-3
        t.f_res += self.rng.normal(0, 0.01) * 1e-3 * np.sqrt(hours)
        scale = t1_scale if t1_scale is not None else float(np.exp(self.rng.normal(0, 0.1)))
        t.t1_us *= scale
        t.amp_pi *= 1 + self.rng.normal(0, 0.005)
        self.hours += hours
        return {"before": before, "after": t.to_dict()}

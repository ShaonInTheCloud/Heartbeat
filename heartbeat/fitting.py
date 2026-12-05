"""Curve models and robust fitting helpers.

Each fit tries several starting guesses and keeps the best one, because a
single bad initial guess is the most common reason calibration fits fail.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import curve_fit


# ---------------------------------------------------------------------- #
# Models
# ---------------------------------------------------------------------- #
def lorentzian_dip(f, base, depth, f0, fwhm):
    return base - depth / (1 + ((f - f0) / (fwhm / 2)) ** 2)


def lorentzian_peak(f, base, height, f0, fwhm):
    return base + height / (1 + ((f - f0) / (fwhm / 2)) ** 2)


def rabi_cosine(a, offset, amplitude, period):
    return offset - amplitude / 2 * np.cos(2 * np.pi * a / period)


def damped_cosine(t, offset, amplitude, freq, phase, tau):
    return offset + amplitude * np.exp(-t / tau) * np.cos(2 * np.pi * freq * t + phase)


def exp_decay(t, offset, amplitude, tau):
    return offset + amplitude * np.exp(-t / tau)


# ---------------------------------------------------------------------- #
@dataclass
class FitResult:
    ok: bool
    params: dict = field(default_factory=dict)
    r2: float = 0.0
    residual_std: float = float("inf")
    model: object = None

    def curve(self, x):
        return self.model(x, *self.params.values())


def _r2(y, yfit):
    ss_res = np.sum((y - yfit) ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)
    return float(1 - ss_res / ss_tot) if ss_tot > 0 else 0.0


def best_fit(model, x, y, names, guesses, bounds=(-np.inf, np.inf)) -> FitResult:
    best = FitResult(ok=False, model=model)
    for p0 in guesses:
        try:
            popt, _ = curve_fit(model, x, y, p0=p0, bounds=bounds, maxfev=20000)
        except (RuntimeError, ValueError):
            continue
        yfit = model(x, *popt)
        r2 = _r2(y, yfit)
        if r2 > best.r2 or not best.ok:
            best = FitResult(ok=True, params=dict(zip(names, map(float, popt))), r2=r2,
                             residual_std=float(np.std(y - yfit)), model=model)
    return best


def dominant_frequency(t, y):
    """Peak of the FFT (ignoring DC) - a starting guess for oscillation frequency."""
    y = y - np.mean(y)
    dt = t[1] - t[0]
    spec = np.abs(np.fft.rfft(y))
    freqs = np.fft.rfftfreq(len(y), dt)
    if len(spec) < 3:
        return 1 / (t[-1] - t[0])
    return float(freqs[1:][np.argmax(spec[1:])])


# ---------------------------------------------------------------------- #
# Fits per experiment type
# ---------------------------------------------------------------------- #
def fit_dip(f, y) -> FitResult:
    span = f[-1] - f[0]
    base = float(np.median(y))
    i = int(np.argmin(y))
    guesses = [[base, base - y[i], f[i], w] for w in (span / 50, span / 15, span / 5)]
    bounds = ([-np.inf, 0, f[0] - span, span / 1000], [np.inf, np.inf, f[-1] + span, 2 * span])
    return best_fit(lorentzian_dip, f, y, ["base", "depth", "f0", "fwhm"], guesses, bounds)


def fit_peak(f, y) -> FitResult:
    span = f[-1] - f[0]
    base = float(np.median(y))
    i = int(np.argmax(y))
    guesses = [[base, y[i] - base, f[i], w] for w in (span / 50, span / 15, span / 5)]
    bounds = ([-np.inf, 0, f[0] - span, span / 1000], [np.inf, np.inf, f[-1] + span, 2 * span])
    return best_fit(lorentzian_peak, f, y, ["base", "height", "f0", "fwhm"], guesses, bounds)


def fit_rabi(a, y) -> FitResult:
    window = a[-1] - a[0]
    lo, hi = float(np.min(y)), float(np.max(y))
    f_guess = dominant_frequency(a, y)
    periods = [1 / f_guess] if f_guess > 0 else []
    periods += [window * k for k in (0.4, 0.7, 1.0, 1.5, 2.5, 4.0)]
    guesses = [[(lo + hi) / 2, hi - lo, p] for p in periods]
    bounds = ([-0.5, 0, window / 50], [1.5, 2.0, window * 20])
    return best_fit(rabi_cosine, a, y, ["offset", "amplitude", "period"], guesses, bounds)


def fit_ramsey(t, y) -> FitResult:
    window = t[-1] - t[0]
    f0 = dominant_frequency(t, y)
    amp = (np.max(y) - np.min(y)) / 2
    guesses = [[np.mean(y), s * amp, f, 0.0, tau]
               for f in (f0, f0 * 0.9, f0 * 1.1)
               for tau in (window / 2, window * 3)
               for s in (-1, 1)]
    bounds = ([-0.5, -1.5, 0, -np.pi, window / 50], [1.5, 1.5, 0.5 / (t[1] - t[0]), np.pi, window * 200])
    return best_fit(damped_cosine, t, y, ["offset", "amplitude", "freq", "phase", "tau"], guesses, bounds)


def fit_exp(t, y) -> FitResult:
    window = t[-1] - t[0]
    guesses = [[float(y[-1]), float(y[0] - y[-1]), tau] for tau in (window / 5, window / 2, window, window * 3)]
    bounds = ([-0.5, 0, window / 100], [1.5, 1.5, window * 100])
    return best_fit(exp_decay, t, y, ["offset", "amplitude", "tau"], guesses, bounds)

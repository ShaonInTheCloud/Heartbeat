# Heartbeat: calibration run report

Inspector: **rule-based** · Max attempts per node: 6

## Calibration graph

```mermaid
graph TD
    resonator_spectroscopy --> qubit_spectroscopy
    qubit_spectroscopy --> rabi_amplitude
    rabi_amplitude --> ramsey
    rabi_amplitude --> t1
```

## Result: bring-up

Machine time used: **476,300 shots**

| Parameter | Starting value | Agent's value | True value (simulator) | Error |
|---|---|---|---|---|
| Resonator frequency | 7.100000 GHz | 7.123395 GHz | 7.123400 GHz | -5.4 kHz |
| Qubit frequency | 5.000000 GHz | 5.037100 GHz | 5.037100 GHz | -0.0 kHz |
| π-pulse amplitude | 0.2000 | 0.4289 | 0.4300 | -0.3 % |
| T1 | 20.00 us | 41.21 us | 42.00 us | -1.9 % |
| T2* | 10.00 us | 29.52 us | 28.00 us | +5.4 % |

## Result: recalibration

Machine time used: **403,000 shots**

| Parameter | Starting value | Agent's value | True value (simulator) | Error |
|---|---|---|---|---|
| Resonator frequency | 7.123395 GHz | 7.123395 GHz | 7.123395 GHz | -0.2 kHz |
| Qubit frequency | 5.037100 GHz | 5.037520 GHz | 5.037520 GHz | -0.2 kHz |
| π-pulse amplitude | 0.4289 | 0.4275 | 0.4277 | -0.1 % |
| T1 | 41.21 us | 24.67 us | 25.20 us | -2.1 % |
| T2* | 29.52 us | 27.86 us | 28.00 us | -0.5 % |

Drift injected before this phase (hidden from the agent): qubit frequency +420 kHz, T1 × 0.60.

## Agent decision log

Every attempt, what the agent concluded, and what it did next.

❌ **1. [bring-up] resonator_spectroscopy**, attempt 1: I can't see a resonator dip in this window (20.00 MHz wide around 7.1000 GHz). The best fit has R²=0.06, which means it is fitting noise, not a real line.
  - **Next:** Widening the search window to 60 MHz with 202 points.

  ![resonator_spectroscopy](plots/01_bring-up_resonator_spectroscopy_try1.png)

✅ **2. [bring-up] resonator_spectroscopy**, attempt 2: Clean resonator dip at 7.12339 GHz, linewidth 1.56 MHz, SNR 18, R²=0.858. Accepting.

  ![resonator_spectroscopy](plots/02_bring-up_resonator_spectroscopy_try2.png)

❌ **3. [bring-up] qubit_spectroscopy**, attempt 1: I can't see a qubit peak in this window (40.00 MHz wide around 5.0000 GHz). The best fit has R²=0.11, which means it is fitting noise, not a real line.
  - **Next:** Widening the search window to 120 MHz with 162 points.

  ![qubit_spectroscopy](plots/03_bring-up_qubit_spectroscopy_try1.png)

✅ **4. [bring-up] qubit_spectroscopy**, attempt 2: Clean qubit peak at 5.03706 GHz, linewidth 2.11 MHz, SNR 55, R²=0.975. Accepting.

  ![qubit_spectroscopy](plots/04_bring-up_qubit_spectroscopy_try2.png)

❌ **5. [bring-up] rabi_amplitude**, attempt 1: Only 0.58 of a full oscillation is visible up to amplitude 0.50. The π-amplitude estimate (0.432) is an extrapolation, so I'll extend the amplitude range.
  - **Next:** Extending amplitude sweep to 1.00.

  ![rabi_amplitude](plots/05_bring-up_rabi_amplitude_try1.png)

✅ **6. [bring-up] rabi_amplitude**, attempt 2: 1.2 clean Rabi periods, contrast 0.91, R²=0.999. π-pulse amplitude = 0.4289.

  ![rabi_amplitude](plots/06_bring-up_rabi_amplitude_try2.png)

🧪 **7. [bring-up] ramsey**, attempt 1: Only 2.5 samples per fringe period at 4.0 MHz detuning (need >= 6). The fringe would alias and give a wrong frequency.
  - **Next:** Raising sample count to 321 (8 points per fringe) before spending any machine time.

✅ **8. [bring-up] ramsey**, attempt 2: 39.6 clean fringes at 3.9578 MHz. The drive was off by -42.2 kHz, so I'm correcting the qubit frequency. T2* ≈ 29.5 us.

  ![ramsey](plots/08_bring-up_ramsey_try2.png)

❌ **9. [bring-up] t1**, attempt 1: The window (40 us) covers only 0.9× T1 (need ≥ 3.0×), so the baseline is not reached and T1 is biased. Extending to about 5× the current estimate (42.7 us).
  - **Next:** Extending delay window to 214 us (≈5× T1 estimate).

  ![t1](plots/09_bring-up_t1_try1.png)

✅ **10. [bring-up] t1**, attempt 2: Clean exponential decay, T1 = 41.2 us, R²=0.998.

  ![t1](plots/10_bring-up_t1_try2.png)

✅ **11. [recalibration] ramsey**, attempt 1: 35.8 clean fringes at 3.5804 MHz. The drive was off by -419.6 kHz, so I'm correcting the qubit frequency. T2* ≈ 27.8 us.

  ![ramsey](plots/11_recalibration_ramsey_try1.png)

📝 **12. [recalibration] ramsey**: Qubit frequency had drifted by +420 kHz (tolerance ±50 kHz). Correction applied; verifying with a second Ramsey.

✅ **13. [recalibration] ramsey**, attempt 1: 40.0 clean fringes at 3.9998 MHz. The drive was off by -0.2 kHz, so I'm correcting the qubit frequency. T2* ≈ 27.9 us.

  ![ramsey](plots/13_recalibration_ramsey_try1.png)

📝 **14. [recalibration] ramsey**: Residual error after correction: -0.2 kHz (verified).

✅ **15. [recalibration] rabi_amplitude**, attempt 1: 1.2 clean Rabi periods, contrast 0.91, R²=0.999. π-pulse amplitude = 0.4275.

  ![rabi_amplitude](plots/15_recalibration_rabi_amplitude_try1.png)

📝 **16. [recalibration] rabi_amplitude**: π-amplitude changed by -0.33%.

✅ **17. [recalibration] t1**, attempt 1: Clean exponential decay, T1 = 24.7 us, R²=0.998.

  ![t1](plots/17_recalibration_t1_try1.png)

❌ **18. [recalibration] t1**: T1 fell 40% (41.2 → 24.7 us). This can't be fixed by recalibration; it often means a defect (TLS) has moved near the qubit. Flagging for a human.

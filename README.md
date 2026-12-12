# Turbofan Predictive Maintenance & RUL MRO Dashboard

A pure-Python (`NumPy`) aerospace predictive maintenance pipeline that models gas-path sensor degradation across a 75-engine turbofan fleet (60 run-to-failure training units + 15 active in-service fleet engines), predicts **Remaining Useful Life (RUL)** using nonlinear Ridge Regression, and generates a zero-dependency interactive **Aviation MRO Fleet Health Dashboard**.

**[Launch Live Interactive MRO Fleet Dashboard](https://mohammadalameweb.github.io/turbofan-rul-predictive-maintenance/engine_mro_dashboard.html)**

<img src="mro_dashboard_preview.png" alt="Turbofan Predictive Maintenance & RUL MRO Dashboard" width="100%">

## Verified Model Performance (15-Engine Active Fleet)
| Metric | Value |
| :--- | :--- |
| Model Architecture | Nonlinear Ridge Regression (21 rolling gas-path features + quadratic basis) |
| Training / Active Fleet | `60` run-to-failure units / `15` monitored in-service turbofans |
| Test RMSE | `7.46 cycles` |
| Test MAE | `5.91 cycles` |
| Test $R^2$ | `0.9584` |
| NASA PHM08 Asymmetric Score | `13.1` |
| Fleet Health Breakdown | `2` Critical (AOG) · `5` Warning · `8` Healthy (`54.2%` mean fleet health) |

## Top Flagged MRO Queue Engines
| Engine ID | Predicted RUL | Actual RUL | EGT Margin | Status |
| :--- | :--- | :--- | :--- | :--- |
| `CFM56-04` | `10.3 cyc` | `9.0 cyc` | `12.0 °C` | CRITICAL |
| `CFM56-06` | `13.7 cyc` | `16.0 cyc` | `23.0 °C` | CRITICAL |
| `CFM56-08` | `27.6 cyc` | `23.0 cyc` | `29.9 °C` | WARNING |
| `CFM56-07` | `37.7 cyc` | `32.0 cyc` | `34.1 °C` | WARNING |
| `CFM56-14` | `43.4 cyc` | `49.0 cyc` | `36.5 °C` | WARNING |

## Engineering Pipeline
- **Gas-Path Sensor Simulation:** Models 6 core turbofan channels (`T24` LPC temp, `T30` HPC temp, `T50` LPT/EGT proxy, `P30` HPC pressure, `Nc` core RPM, `BPR` bypass ratio) with exponential wear trajectories and piecewise-linear RUL capping at `125` cycles.
- **Temporal Feature Engineering:** Computes 21 features per cycle (raw channels, 10-cycle rolling means, 10-cycle volatility on `T30`/`T50`/`P30`, and baseline-referenced thermal/pressure drift).
- **Interactive MRO Operations UI:** Click any engine in the urgency-sorted queue to inspect its Health Index vs. EGT wear trend, automated MRO work-order recommendation, and fleet-wide predicted-vs-actual parity calibration.

## Quick Start
Install `numpy` and run the pipeline locally:

    pip install numpy
    python engine_rul_pipeline.py

Outputs `fleet_rul_report.json` and `engine_mro_dashboard.html`.

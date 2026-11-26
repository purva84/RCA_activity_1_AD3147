# Predicting Data Centre Energy Consumption with Multiple Linear Regression

Regression modeling and diagnostic analysis (`RCA Activity 1 / CIE 1`) to explain and forecast hourly data centre electricity usage (`total_energy_consumption_kwh`) from 14 numeric operating and environmental measurements.

## Repository Contents

| File | Description |
|---|---|
| [`rca_cie_1.ipynb`](rca_cie_1.ipynb) | End-to-end analysis notebook: EDA, preprocessing, baseline/simple/multiple linear regression, manual normal-equation verification, residual diagnostics, VIF multicollinearity analysis, and standardized feature importance. |
| [`data_center_energy_dataset.csv`](data_center_energy_dataset.csv) | AI-generated dataset containing 12,000 hourly data centre records across 20 columns. |
| [`README.md`](README.md) | Project documentation, methodology, results, and usage instructions. |

## Problem Statement

A data centre planning team needs to forecast electricity consumption (`total_energy_consumption_kwh`) so power supply and cooling capacity can be planned ahead.

- **Target (`y`):** `total_energy_consumption_kwh` (kWh per record)
- **Inputs (`X`):** 14 numeric operating and environmental measurements
- **Success criteria:** Outperform a naive mean-prediction baseline and keep typical error (RMSE) small relative to the spread of energy consumption.

## Dataset Overview

- **Size:** 12,000 rows × 20 columns (0 duplicate rows)
- **Missing values:** Present in 5 columns, all under 1.5% (`gpu_utilization_pct`: 157, `cooling_temperature_c`: 134, `network_traffic_gbps`: 117, `storage_utilization_pct`: 103, `power_usage_effectiveness`: 90).
- **Columns not used as regression inputs:** `record_id`, `timestamp`, `data_center_id`, `day_type`, `cooling_system_type` (identifiers/labels/non-numeric columns).

### Input Features (14)

| Feature | Description |
|---|---|
| `active_servers` | Number of active servers running |
| `cpu_utilization_pct` | CPU utilization (%) |
| `gpu_utilization_pct` | GPU utilization (%) |
| `ram_utilization_pct` | RAM utilization (%) |
| `storage_utilization_pct` | Storage utilization (%) |
| `network_traffic_gbps` | Network traffic (Gbps) |
| `requests_per_second` | Incoming requests per second |
| `server_temperature_c` | Server temperature (°C) |
| `cooling_temperature_c` | Cooling set temperature (°C) |
| `outside_temperature_c` | Outside ambient temperature (°C) |
| `cooling_system_load_pct` | Cooling system load (%) |
| `power_usage_effectiveness` | Ratio of total facility power to IT equipment power (PUE) |
| `operating_hours` | Operating time (scaled around 1.0) |
| `peak_load_flag` | Binary peak-load indicator (`1` = peak load, `0` = normal) |

## Methodology

1. **Data Quality & Outlier Review:** Verified percentage columns stay within `0–100` and energy values are strictly positive. Retained extreme values (including 304 high-energy target rows, ~2.5%) because they represent genuine peak-demand events.
2. **Train/Test Split & Imputation:** Performed an 80:20 split (`random_state=42`: 9,600 train / 2,400 test rows). Fitted a median `SimpleImputer` strictly on `X_train` and applied it to `X_test` to avoid data leakage.
3. **Exploratory Data Analysis:** Inspected target distribution, correlation heatmap, and feature-vs-target scatter plots.
4. **Baseline & Simple Regression:** Built a `DummyRegressor(strategy="mean")` baseline and a Simple Linear Regression using the strongest correlated feature (`active_servers`, *r* = 0.63).
5. **Manual Normal-Equation Verification:** Solved $(X^T X)\beta = X^T y$ step-by-step via Gauss–Jordan elimination on a 5-row, 2-feature sample and verified exact agreement with `scikit-learn`'s `LinearRegression`.
6. **Multiple Linear Regression & Diagnostics:** Fitted OLS across all 14 features, evaluated test metrics, analyzed residual plots, checked Variance Inflation Factor (VIF), and computed standardized regression coefficients on training data.

## Model Results (Test Set, *n* = 2,400)

| Metric | Mean Baseline | Simple Linear Regression (`active_servers`) | Multiple Linear Regression (All 14 Features) |
|---|---:|---:|---:|
| **MAE (kWh)** | 38.2082 | 29.9068 | **19.8124** |
| **MSE** | 2494.4869 | 1529.2349 | **679.7448** |
| **RMSE (kWh)** | 49.9448 | 39.1054 | **26.0719** |
| **R²** | -0.0001 | 0.3869 | **0.7275** |
| **Adjusted R²** | — | 0.3866 | **0.7259** |

- The 14-feature model reduces RMSE by **~48%** vs. the mean baseline and **~33%** vs. the single-feature model.
- Sample inference check (650 active servers, 60% CPU, 40% GPU, `peak_load_flag = 1`, remaining features at training medians) predicts **159.97 kWh**.

## Key Findings & Limitations

- **Top drivers (standardized coefficients):** `active_servers` (`0.486`), `operating_hours` (`0.397`), `cooling_system_load_pct` (`0.170`), and `power_usage_effectiveness` (`0.167`).
- **Multicollinearity:** `requests_per_second` (VIF `24.83`) and `network_traffic_gbps` (VIF `24.35`) are strongly collinear (*r* = 0.98). Dropping `network_traffic_gbps` barely changes test R² (`0.7275` → `0.7273`), so predictive accuracy is unaffected, though individual coefficients of this pair should not be interpreted separately.
- **Heteroscedasticity & peak under-prediction:** Residuals fan out at higher predicted values, and the linear model systematically under-predicts extreme peaks above ~250 kWh.
- **Pre-forecast caveat:** `power_usage_effectiveness` depends on total energy in practice, so it would not be known ahead of time for true pre-forecasting without an estimate.

## Environment & Dependencies

Notebook outputs were recorded with Python and:
- `pandas` `2.2.3`
- `numpy` `2.4.6`
- `scikit-learn` `1.6.1`
- `statsmodels` `0.15.0`
- `matplotlib` `3.10.0`
- `seaborn` `0.13.2`

## How to Run

### Option 1: Google Colab
1. Upload `rca_cie_1.ipynb` to Google Colab.
2. Upload `data_center_energy_dataset.csv` to `/content/data_center_energy_dataset.csv` (the path currently used in the notebook).
3. Run all cells in order.

### Option 2: Local Jupyter
1. Clone this repository and install the required packages:
   ```bash
   pip install pandas numpy scikit-learn statsmodels matplotlib seaborn jupyter
   ```
2. Update the CSV path in the data-loading cell of `rca_cie_1.ipynb` from `"/content/data_center_energy_dataset.csv"` to `"data_center_energy_dataset.csv"`.
3. Launch Jupyter and run all cells:
   ```bash
   jupyter notebook rca_cie_1.ipynb
   ```

**Submission GitHub ID:** [complexiota](https://github.com/complexiota)

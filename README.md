# Household Electricity Demand Forecasting

Forecasting the next 24 hours of household electricity use with benchmark models, SARIMA, SARIMAX, XGBoost and the Chronos-Bolt foundation model.

## Dataset

[UCI Individual Household Electric Power Consumption](https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption): one-minute readings from one house in France (Dec 2006 – Nov 2010). The notebook downloads the data automatically.

## How to run

1. Open `household_electricity_forecasting.ipynb` in Google Colab (File → Open notebook → GitHub tab, or upload the file).
2. Click **Runtime → Run all**. A standard CPU runtime is enough.
3. It takes about 20–30 minutes. The SARIMA grid search (Part 4) is the slowest step.
4. All figures and results tables are saved to the `outputs/` folder in Colab.

## Run as a script

```
pip install -r requirements.txt
python pipeline.py          # full run with SARIMA grid search
python pipeline.py --fast   # skips the grid search, uses SARIMA(6,0,5)(1,1,1,24)
```

Results are saved in `outputs/`.

## What the notebook covers

| Part | Content |
|---|---|
| 1 | Data download, cleaning, hourly resampling, EDA plots, ADF/KPSS tests, ACF/PACF, differencing |
| 2 | Forecasting problem: target, 24-hour horizon, last 14 days as test set, metrics |
| 3 | Benchmarks: mean, naive, daily and weekly seasonal naive, drift |
| 4 | SARIMA: AIC grid search over p = 0–6, d = 0–2, q = 0–6, residual checks, 95% intervals |
| 5 | SARIMAX with Global_reactive_power, Voltage, Global_intensity and time features |
| 6 | XGBoost with time, lag, rolling and measured-variable features |
| 7 | Chronos-Bolt (small) foundation model |
| 8 | Comparison of all models: metrics table, forecast plots, error diagnostics |
| 9 | Answers to the report questions |

## Main results (RMSE over the 14-day test period)

| Model | RMSE (kW) |
|---|---|
| Chronos-Bolt (small) | 0.627 |
| XGBoost: time only | 0.639 |
| SARIMA(6,0,5)(1,1,1,24) | 0.655 |
| Weekly seasonal naive (best benchmark) | 0.833 |

## Files

- `household_electricity_forecasting.ipynb` – full analysis notebook with all outputs
- `pipeline.py` – runnable script that reproduces the forecasts and results table
- `requirements.txt` – Python packages needed

## Requirements

Python 3 with pandas, numpy, matplotlib, statsmodels, xgboost, torch and chronos-forecasting (see `requirements.txt`).

## Author

Venkatesh Parimi – MSc Data Science, University of Hertfordshire

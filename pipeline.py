"""
Household electricity demand forecasting - runnable pipeline.

Runs the same workflow as the notebook from the command line:
  1. download + prepare the UCI data (hourly, missing values filled)
  2. rolling 24-hour forecasts over the last 14 days for:
     benchmarks, SARIMA, SARIMAX (lagged exog), XGBoost, Chronos-Bolt
  3. saves the results table, forecasts and a comparison plot to outputs/

Usage:
    python pipeline.py            # full run (SARIMA grid search, ~10 min)
    python pipeline.py --fast     # skip the grid search, use the chosen orders
"""
import argparse
import itertools
import os
import urllib.request
import warnings
import zipfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX
from xgboost import XGBRegressor

warnings.filterwarnings("ignore")

DATA_URL = ("https://archive.ics.uci.edu/static/public/235/"
            "individual+household+electric+power+consumption.zip")
RAW_FILE = "household_power_consumption.txt"
OUT_DIR = "outputs"
H = 24             # forecast horizon (hours)
TEST_DAYS = 14     # test period (days)
SARIMA_WINDOW = 24 * 42                  # SARIMA is fitted on the last 6 weeks
DEFAULT_ORDER, DEFAULT_SORDER = (6, 0, 5), (1, 1, 1, 24)
MEASURED = ["Global_reactive_power", "Voltage", "Global_intensity"]


# ----------------------------------------------------------------- data
def download_data():
    """Download and unzip the UCI file if it is not already present."""
    if not os.path.exists(RAW_FILE):
        urllib.request.urlretrieve(DATA_URL, "power.zip")
        with zipfile.ZipFile("power.zip") as z:
            z.extractall(".")


def load_hourly():
    """Load minute data, resample to hourly means, keep full days, fill gaps."""
    df = pd.read_csv(RAW_FILE, sep=";", na_values="?", low_memory=False)
    df["datetime"] = pd.to_datetime(df["Date"] + " " + df["Time"],
                                    format="%d/%m/%Y %H:%M:%S")
    df = df.drop(columns=["Date", "Time"]).set_index("datetime").sort_index()

    dfh = df.resample("h").mean()
    start = dfh.index.min().normalize() + pd.Timedelta(days=1)
    end = dfh.index.max().normalize() - pd.Timedelta(hours=1)
    dfh = dfh.loc[start:end]

    for _ in range(3):                       # same hour one week earlier
        dfh = dfh.fillna(dfh.shift(168))
    return dfh.interpolate(limit_direction="both")


def split(y):
    """Return train, test and the 14 forecast origins (midnights)."""
    test_start = y.index[-TEST_DAYS * H]
    y_train = y[:test_start - pd.Timedelta(hours=1)]
    y_test = y[test_start:]
    origins = pd.date_range(test_start, periods=TEST_DAYS, freq="D")
    return y_train, y_test, origins


# -------------------------------------------------------------- metrics
def metrics(actual, pred):
    e = actual - pred
    return {"RMSE": np.sqrt(np.mean(e ** 2)),
            "MAE": np.mean(np.abs(e)),
            "MAPE %": np.mean(np.abs(e / actual)) * 100}


def results_table(forecasts, y_test):
    rows = {n: metrics(y_test, f.reindex(y_test.index)) for n, f in forecasts.items()}
    return pd.DataFrame(rows).T.sort_values("RMSE").round(4)


# ----------------------------------------------------------- benchmarks
def benchmark_forecasts(history):
    """Mean, naive, seasonal naive (daily, weekly) and drift for 24 hours."""
    last = history.iloc[-1]
    slope = (history.iloc[-1] - history.iloc[0]) / (len(history) - 1)
    return {
        "Mean": np.repeat(history.mean(), H),
        "Naive": np.repeat(last, H),
        "Seasonal naive (daily)": history.iloc[-24:].values,
        "Seasonal naive (weekly)": history.iloc[-168:-144].values,
        "Drift": last + slope * np.arange(1, H + 1),
    }


def run_benchmarks(y, origins):
    out = {}
    for o in origins:
        hist = y[:o - pd.Timedelta(hours=1)]
        idx = pd.date_range(o, periods=H, freq="h")
        for name, f in benchmark_forecasts(hist).items():
            out.setdefault(name, []).append(pd.Series(f, index=idx))
    return {name: pd.concat(parts) for name, parts in out.items()}


# --------------------------------------------------------------- SARIMA
def sarima_grid(y_win):
    """AIC grid over p=0-6, d=0-2, q=0-6, then P,Q in {0,1}."""
    grid = []
    for p, d, q in itertools.product(range(7), range(3), range(7)):
        try:
            m = SARIMAX(y_win, order=(p, d, q), seasonal_order=(0, 1, 0, 24),
                        simple_differencing=True).fit(disp=False, maxiter=50)
            grid.append((p, d, q, m.aic))
        except Exception:
            continue
    grid_df = pd.DataFrame(grid, columns=["p", "d", "q", "AIC"]).sort_values("AIC")
    grid_df.to_csv(f"{OUT_DIR}/sarima_grid_aic.csv", index=False)
    order = tuple(grid_df.iloc[0][["p", "d", "q"]].astype(int))

    best = None
    for P, Q in itertools.product([0, 1], [0, 1]):
        m = SARIMAX(y_win, order=order, seasonal_order=(P, 1, Q, 24)).fit(disp=False, maxiter=100)
        if best is None or m.aic < best[0]:
            best = (m.aic, (P, 1, Q, 24))
    return order, best[1]


def rolling_sarimax(res, origins, y_test, exog=None):
    """24-hour forecasts at each origin; parameters fixed, new day appended."""
    preds = []
    for o in origins:
        idx = pd.date_range(o, periods=H, freq="h")
        ex = None if exog is None else exog.loc[idx]
        fc = res.get_forecast(H, exog=ex)
        preds.append(pd.Series(fc.predicted_mean.values, index=idx))
        res = res.append(y_test.loc[idx], exog=ex)
    return pd.concat(preds)


def run_sarima(y_train, y_test, origins, dfh, fast):
    y_win = y_train.iloc[-SARIMA_WINDOW:]
    order, sorder = (DEFAULT_ORDER, DEFAULT_SORDER) if fast else sarima_grid(y_win)
    print("SARIMA order:", order, sorder)

    sarima = SARIMAX(y_win, order=order, seasonal_order=sorder).fit(disp=False, maxiter=200)

    exog = pd.DataFrame(index=dfh.index)
    for col in MEASURED:                     # values from 24 h ago (known at origin)
        exog[f"{col}_lag24"] = dfh[col].shift(24)
    exog["weekend"] = (exog.index.dayofweek >= 5).astype(int)
    sarimax = SARIMAX(y_win, exog=exog.loc[y_win.index], order=order,
                      seasonal_order=sorder).fit(disp=False, maxiter=200)

    return {"SARIMA": rolling_sarimax(sarima, origins, y_test),
            "SARIMAX (lagged exog)": rolling_sarimax(sarimax, origins, y_test, exog)}


# -------------------------------------------------------------- XGBoost
def make_features(y, dfh):
    """Time, lag, rolling and lagged measured features (all >= 24 h old)."""
    X = pd.DataFrame(index=y.index)
    X["hour"] = X.index.hour
    X["dayofweek"] = X.index.dayofweek
    X["weekend"] = (X.index.dayofweek >= 5).astype(int)
    X["month"] = X.index.month
    for lag in (24, 48, 168):
        X[f"lag{lag}"] = y.shift(lag)
    X["roll24_mean"] = y.shift(24).rolling(24).mean()
    X["roll24_std"] = y.shift(24).rolling(24).std()
    X["roll168_mean"] = y.shift(24).rolling(168).mean()
    for col in MEASURED + ["Sub_metering_1", "Sub_metering_2", "Sub_metering_3"]:
        X[f"{col}_lag24"] = dfh[col].shift(24)
    return X.dropna()


def run_xgboost(y, y_train, y_test, dfh):
    X = make_features(y, dfh)
    groups = {
        "time": ["hour", "dayofweek", "weekend", "month"],
        "lags": ["lag24", "lag48", "lag168"],
        "rolling": ["roll24_mean", "roll24_std", "roll168_mean"],
    }
    groups["measured"] = [c for c in X.columns if c.endswith("_lag24") and c != "lag24"]
    feature_sets = {
        "XGB: time only": groups["time"],
        "XGB: time + lags": groups["time"] + groups["lags"],
        "XGB: time + lags + rolling": groups["time"] + groups["lags"] + groups["rolling"],
        "XGB: all features": sum(groups.values(), []),
    }
    X_train, X_test = X.loc[:y_train.index.max()], X.loc[y_test.index]
    out = {}
    for name, cols in feature_sets.items():
        model = XGBRegressor(n_estimators=400, learning_rate=0.05, max_depth=6,
                             subsample=0.8, colsample_bytree=0.8, random_state=42)
        model.fit(X_train[cols], y.loc[X_train.index])
        out[name] = pd.Series(model.predict(X_test[cols]), index=X_test.index)
    return out


# -------------------------------------------------------------- Chronos
def run_chronos(y, y_test, origins, context=512):
    """Chronos-Bolt (small) median forecast; skipped if not installed."""
    try:
        import torch
        from chronos import BaseChronosPipeline
    except ImportError:
        print("chronos-forecasting not installed - skipping Chronos")
        return {}
    pipe = BaseChronosPipeline.from_pretrained("amazon/chronos-bolt-small",
                                               device_map="cpu", torch_dtype=torch.float32)
    ctx = [torch.tensor(y[:o - pd.Timedelta(hours=1)].iloc[-context:].values,
                        dtype=torch.float32) for o in origins]
    q, _ = pipe.predict_quantiles(ctx, prediction_length=H, quantile_levels=[0.1, 0.5, 0.9])
    return {"Chronos-Bolt (small)": pd.Series(q.numpy()[:, :, 1].ravel(), index=y_test.index)}


# ----------------------------------------------------------------- main
def plot_comparison(forecasts, y_test, names, path):
    last3 = y_test.index[-72:]
    plt.figure(figsize=(14, 5))
    plt.plot(last3, y_test[last3], "k", lw=2.5, label="Actual")
    for n in names:
        if n in forecasts:
            plt.plot(last3, forecasts[n][last3], lw=1.2, label=n)
    plt.legend(ncol=3); plt.ylabel("kW"); plt.title("Model comparison - last 3 test days")
    plt.tight_layout(); plt.savefig(path, dpi=120); plt.close()


def main(fast=False):
    os.makedirs(OUT_DIR, exist_ok=True)
    download_data()
    dfh = load_hourly()
    y = dfh["Global_active_power"]
    y_train, y_test, origins = split(y)

    forecasts = {}
    forecasts.update(run_benchmarks(y, origins))
    forecasts.update(run_sarima(y_train, y_test, origins, dfh, fast))
    forecasts.update(run_xgboost(y, y_train, y_test, dfh))
    forecasts.update(run_chronos(y, y_test, origins))

    res = results_table(forecasts, y_test)
    bench = ["Mean", "Naive", "Seasonal naive (daily)", "Seasonal naive (weekly)", "Drift"]
    best_bench = res.loc[bench, "RMSE"].idxmin()
    res[f"Skill vs {best_bench} (%)"] = ((1 - res["RMSE"] / res.loc[best_bench, "RMSE"]) * 100).round(1)

    res.to_csv(f"{OUT_DIR}/results_table.csv")
    pd.DataFrame(forecasts).assign(Actual=y_test).to_csv(f"{OUT_DIR}/all_forecasts.csv")
    plot_comparison(forecasts, y_test,
                    [best_bench, "SARIMA", "XGB: time only", "Chronos-Bolt (small)"],
                    f"{OUT_DIR}/model_comparison.png")
    print(res)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fast", action="store_true",
                        help="skip the SARIMA grid search and use the chosen orders")
    main(fast=parser.parse_args().fast)

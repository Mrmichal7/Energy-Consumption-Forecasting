"""Naive forecast, SARIMAX, and global and local LightGBM models (skforecast).

Two feature variants:
  "recent"  load from the last 24 hours, 48 h and 168 h ago, plus rolling means;
            forecasts are recursive (each hour uses the previous forecasts)
  "older"   only load at least one forecast horizon older than the forecast hour
"""
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from skforecast.model_selection import (
    TimeSeriesFold,
    backtesting_forecaster,
    backtesting_forecaster_multiseries,
)
from skforecast.preprocessing import RollingFeatures
from skforecast.recursive import ForecasterRecursive, ForecasterRecursiveMultiSeries
from statsmodels.tsa.statespace.sarimax import SARIMAX

from src import config
from src.evaluate import period_end

RECENT_LAGS = list(range(1, 25)) + [48, 168]
OLDER_LAGS = {24: [24, 48, 168], 168: [168, 336]}


def naive(load: pd.DataFrame, start: pd.Timestamp) -> pd.DataFrame:
    """Repeat the load from the same hour one week earlier."""
    return load.shift(config.SEASON).loc[start:period_end(start)]


def make_forecaster(mode: str, variant: str, horizon: int):
    """mode: "global", "global_raw" (no scaling per building) or "local"."""
    leaves, trees = config.MODEL_SIZE["local" if mode == "local" else "global"]
    settings = {
        "estimator": lgb.LGBMRegressor(
            n_estimators=trees, learning_rate=0.05, num_leaves=leaves,
            min_child_samples=30, subsample=0.8, subsample_freq=1,
            colsample_bytree=0.8, random_state=config.SEED, verbose=-1,
        ),
        "lags": RECENT_LAGS if variant == "recent" else OLDER_LAGS[horizon],
        "window_features": (
            RollingFeatures(stats=["mean", "mean"], window_sizes=[24, 168])
            if variant == "recent" else None
        ),
    }
    if mode == "local":
        return ForecasterRecursive(transformer_y=StandardScaler(), **settings)
    return ForecasterRecursiveMultiSeries(
        encoding="ordinal",
        transformer_series=StandardScaler() if mode == "global" else None, **settings,
    )


def backtest(load, inputs, mode, variant, start=config.TEST_START,
             history=config.YEAR, horizon=24) -> pd.DataFrame:
    """Train once on `history` hours before `start`, then forecast 4 weeks.

    A new forecast is issued every `horizon` hours, using readings up to then.
    history=None means all available data.
    """
    first = start - pd.Timedelta(hours=history) if history else load.index[0]
    load, inputs = (x.loc[first:period_end(start)] for x in (load, inputs))
    folds = TimeSeriesFold(steps=horizon, initial_train_size=int((load.index < start).sum()),
                           refit=False, verbose=False)
    common = {"exog": inputs, "cv": folds, "metric": "mean_absolute_error",
              "show_progress": False}
    if mode == "local":
        return pd.DataFrame({
            building: backtesting_forecaster(
                make_forecaster(mode, variant, horizon), y=load[building], **common
            )[1]["pred"]
            for building in load.columns
        })
    _, forecast = backtesting_forecaster_multiseries(
        make_forecaster(mode, variant, horizon), series=load, suppress_warnings=True, **common
    )
    forecast = forecast.reset_index()
    return forecast.pivot(index=forecast.columns[0], columns="level", values="pred")


def sarimax(load, inputs, start=config.TEST_START, horizon=24, weeks=8) -> pd.DataFrame:
    """SARIMAX(1,1,1) with Fourier terms, fitted per building on the last 8 weeks.

    After each forecast the new readings are added; parameters stay the same.
    """
    hour = pd.Timedelta(hours=1)
    train = slice(start - pd.Timedelta(weeks=weeks), start - hour)
    out = {}
    for building, y in load.items():
        model = SARIMAX(y[train], exog=inputs[train], order=(1, 1, 1), trend="n")
        result = model.fit(disp=False, maxiter=100)
        parts, now = [], start
        while now <= period_end(start):
            hours = pd.date_range(now, periods=horizon, freq="h")
            values = result.forecast(steps=horizon, exog=inputs.loc[hours])
            parts.append(pd.Series(np.asarray(values), index=hours))
            result = result.extend(y.loc[hours], exog=inputs.loc[hours])
            now += horizon * hour
        out[building] = pd.concat(parts)
    return pd.DataFrame(out)

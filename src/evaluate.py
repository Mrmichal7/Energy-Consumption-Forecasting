"""Error metrics per building."""
import numpy as np
import pandas as pd

from src import config


def period_end(start: pd.Timestamp) -> pd.Timestamp:
    return start + config.PERIOD - pd.Timedelta(hours=1)


def mase_scale(load: pd.DataFrame, start: pd.Timestamp) -> pd.Series:
    """Mean weekly naive error in the 52 weeks before the evaluated period."""
    past = load[(load.index < start) & (load.index >= start - pd.Timedelta(weeks=52))]
    return (past - past.shift(config.SEASON)).abs().mean()


def score(forecast: pd.DataFrame, load: pd.DataFrame, start: pd.Timestamp) -> pd.DataFrame:
    """MAE, RMSE and MASE for each building. MASE makes buildings comparable."""
    error = forecast[load.columns] - load.loc[start:period_end(start)]
    mae = error.abs().mean()
    return pd.DataFrame({
        "MAE": mae,
        "RMSE": np.sqrt((error ** 2).mean()),
        "MASE": mae / mase_scale(load, start),
    })

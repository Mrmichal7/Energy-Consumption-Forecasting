"""Model inputs other than past load: weather, calendar and Fourier terms."""
import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar


def _is_holiday(index: pd.DatetimeIndex) -> np.ndarray:
    holidays = USFederalHolidayCalendar().holidays(index.min().normalize(), index.max())
    return index.normalize().isin(holidays).astype(int)


def calendar_weather(temperature: pd.Series) -> pd.DataFrame:
    """Inputs of the LightGBM models."""
    index = temperature.index
    return pd.DataFrame({
        "temperature": temperature,
        "hour": index.hour,
        "dayofweek": index.dayofweek,
        "month": index.month,
        "is_weekend": (index.dayofweek >= 5).astype(int),
        "is_holiday": _is_holiday(index),
    }, index=index)


def fourier_weather(temperature: pd.Series) -> pd.DataFrame:
    """Inputs of SARIMAX: daily and weekly Fourier terms, heating and cooling."""
    index = temperature.index
    hour = index.hour.to_numpy()
    hour_of_week = (index.dayofweek * 24 + index.hour).to_numpy()
    out = pd.DataFrame(index=index)
    for k in range(1, 4):
        for period, position in ((24, hour), (168, hour_of_week)):
            angle = 2 * np.pi * k * position / period
            out[f"sin{period}_{k}"], out[f"cos{period}_{k}"] = np.sin(angle), np.cos(angle)
    out["cooling"] = np.maximum(temperature - 18, 0)
    out["heating"] = np.maximum(10 - temperature, 0)
    out["is_holiday"] = _is_holiday(index)
    out["weekend_day"] = (
        (index.dayofweek >= 5) & (index.hour >= 7) & (index.hour <= 19)
    ).astype(int)
    return out

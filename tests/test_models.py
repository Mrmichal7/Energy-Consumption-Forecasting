"""Leakage and shape checks on small synthetic data."""
import numpy as np
import pandas as pd
import pytest

from src import config, features, models

START = pd.Timestamp("2017-03-06")


@pytest.fixture(autouse=True)
def small_models(monkeypatch):
    monkeypatch.setattr(config, "MODEL_SIZE", {"global": (7, 20), "local": (7, 20)})


@pytest.fixture
def example():
    index = pd.date_range("2017-01-02", periods=24 * 7 * 14, freq="h")
    rng = np.random.default_rng(0)
    wave = np.sin(2 * np.pi * index.hour.to_numpy() / 24)
    load = pd.DataFrame({
        "A": 100 + 20 * wave + rng.normal(size=len(index)),
        "B": 10 + 2 * wave + rng.normal(scale=0.1, size=len(index)),
    }, index=index)
    load.index.name = "timestamp"
    temperature = pd.Series(10 + 5 * wave, index=index, name="temperature")
    return load, features.calendar_weather(temperature)


@pytest.mark.parametrize("mode", ["global", "local"])
@pytest.mark.parametrize("variant", ["recent", "older"])
def test_first_forecast_ignores_later_load(example, mode, variant):
    """Changing load after the forecast is issued must not change the forecast."""
    load, inputs = example
    changed = load.copy()
    changed.loc[START:] *= 50
    settings = {"mode": mode, "variant": variant, "start": START, "history": 24 * 7 * 8}
    before = models.backtest(load, inputs, **settings).iloc[:24]
    after = models.backtest(changed, inputs, **settings).iloc[:24]
    assert len(before) == 24
    pd.testing.assert_frame_equal(before, after)


def test_backtest_covers_four_weeks_for_every_building(example):
    load, inputs = example
    result = models.backtest(load, inputs, "global", "older", START, 24 * 7 * 8)
    assert result.shape == (24 * 28, 2)
    assert result.notna().all().all()


def test_naive_repeats_last_week(example):
    load, _ = example
    forecast = models.naive(load, START)
    expected = load.loc[START - pd.Timedelta(weeks=1)]
    pd.testing.assert_series_equal(forecast.loc[START], expected, check_names=False)

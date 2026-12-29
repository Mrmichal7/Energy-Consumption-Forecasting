import numpy as np
import pandas as pd
import pytest

from src import config, evaluate

START = pd.Timestamp("2017-01-30")


@pytest.fixture
def load():
    """Load that grows by 1 every week, so the weekly naive error is exactly 1."""
    index = pd.date_range("2017-01-02", periods=24 * 7 * 8, freq="h")
    return pd.DataFrame({"A": np.arange(len(index)) // 168 + 10.0}, index=index)


def test_mase_scale_is_the_weekly_naive_error(load):
    assert evaluate.mase_scale(load, START)["A"] == pytest.approx(1)


def test_mase_scale_ignores_the_test_period(load):
    changed = load.copy()
    changed.loc[START:] *= 1000
    assert evaluate.mase_scale(changed, START)["A"] == pytest.approx(1)


def test_score_of_a_constant_error(load):
    result = evaluate.score(load.loc[START:] + 2, load, START).loc["A"]
    assert result.tolist() == pytest.approx([2, 2, 2])   # MAE, RMSE, MASE


def test_periods_are_four_weeks_long():
    assert evaluate.period_end(START) - START == pd.Timedelta(days=28, hours=-1)


def test_full_year_covers_52_weeks_without_overlap():
    starts = config.YEAR_STARTS
    assert (starts[1:] - starts[:-1] == config.PERIOD).all()
    assert starts[-1] + config.PERIOD - starts[0] == pd.Timedelta(weeks=52)

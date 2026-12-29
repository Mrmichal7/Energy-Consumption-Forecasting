"""Settings of the study."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
DOCS_DIR = ROOT / "docs"

# All buildings come from one site, so they share the same weather.
SITE = "Rat"
QUOTA = {
    "Education": 6,
    "Office": 5,
    "Public services": 5,
    "Entertainment/public assembly": 4,
}
SEED = 42

# Validation period (model size) and test period (final results): 4 weeks each.
VAL_START = pd.Timestamp("2017-09-25")
TEST_START = pd.Timestamp("2017-10-23")
PERIOD = pd.Timedelta(days=28)

# Longer check: 13 consecutive 4-week periods = 52 weeks of forecasts.
YEAR_STARTS = pd.date_range("2017-01-02", periods=13, freq="28D")

SEASON = 168                 # one week: naive forecast and MASE scale
WEEK = 24 * 7
YEAR = WEEK * 52
HORIZONS = {"24 h": 24, "1 week": WEEK}
HISTORIES = {"4 weeks": WEEK * 4, "3 months": WEEK * 13, "1 year": YEAR, "~22 months": None}

# (num_leaves, n_estimators), chosen on the validation period: python -m src.run --tune
CANDIDATE_SIZES = [(31, 500), (127, 1000)]
MODEL_SIZE = {"global": (127, 1000), "local": (31, 500)}

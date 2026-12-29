"""Charts used in the README and the notebook."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from src import config, models

INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
TITLES = {"recent": "Recent features (lags 1-24, 48, 168 h)",
          "older": "Older features (lags 24, 48, 168 h)"}

STYLE = {
    "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": MUTED,
    "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
    "axes.titlelocation": "left", "axes.titlesize": 11, "axes.titleweight": "bold",
    "legend.frameon": False,
}


def _save(fig, name: str) -> None:
    fig.savefig(config.DOCS_DIR / name, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


@plt.rc_context(STYLE)
def forecast(load, forecasts, scores, days: int = 14) -> None:
    """Two test weeks for the building with a median global error."""
    mase = scores.loc["Global LightGBM", "MASE"]
    building = mase.sort_values().index[len(mase) // 2]
    window = slice(config.TEST_START,
                   config.TEST_START + pd.Timedelta(days=days) - pd.Timedelta(hours=1))
    fig, ax = plt.subplots(figsize=(10, 3.8))
    ax.plot(load.loc[window, building], color=INK, lw=1.6, label="Actual")
    ax.plot(forecasts["Global LightGBM"].loc[window, building], color=BLUE, lw=2,
            label="Global LightGBM")
    ax.set_title(f"Day-ahead forecast vs actual load, {building}", pad=26)
    ax.set_ylabel("Electricity use (kWh per hour)")
    ax.set_ylim(bottom=0)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_xticks(pd.date_range(window.start, periods=days // 2, freq="2D"))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    ax.legend(ncol=2, loc="lower left", bbox_to_anchor=(-0.01, 1.0))
    _save(fig, "forecast.png")


@plt.rc_context(STYLE)
def history_length(table: pd.DataFrame, naive_mase: float) -> None:
    """Mean MASE by length of training history, for both feature variants."""
    series = [("local", "Local (20 models)", ORANGE, "D"),
              ("global_raw", "Global, no scaling per building", AQUA, "s"),
              ("global", "Global (1 model)", BLUE, "o")]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    for ax, variant in zip(axes, TITLES):
        part = table[table["features"] == variant]
        for column, label, color, marker in series:
            ax.plot(part["history"], part[column], color=color, marker=marker, lw=2,
                    ms=7, markeredgecolor="white", label=label)
        ax.axhline(naive_mase, color=MUTED, ls="--", lw=1.2, label="Naive (last week)")
        ax.set_title(TITLES[variant])
        ax.set_xlabel("Training history")
        ax.set_ylim(0.4, 0.85)
        ax.grid(axis="y", color=GRID, lw=0.8)
    axes[0].set_ylabel("Mean MASE (lower is better)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=4, loc="lower center", bbox_to_anchor=(0.5, 0.97))
    fig.tight_layout()
    _save(fig, "history_length.png")


@plt.rc_context(STYLE)
def full_year(table: pd.DataFrame) -> None:
    """Mean MASE in each 4-week period of 2017, for both feature variants."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, variant in zip(axes, TITLES):
        part = table[table["features"] == variant]
        ax.plot(part["start"], part["naive"], color=MUTED, ls="--", lw=1.2,
                label="Naive (last week)")
        ax.plot(part["start"], part["local"], color=ORANGE, marker="D", lw=2, ms=6,
                markeredgecolor="white", label="Local (20 models)")
        ax.plot(part["start"], part["global"], color=BLUE, marker="o", lw=2, ms=7,
                markeredgecolor="white", label="Global (1 model)")
        ax.set_title(TITLES[variant])
        ax.set_xlabel("Start of the 4-week test period, 2017")
        ax.set_ylim(bottom=0)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
        ax.grid(axis="y", color=GRID, lw=0.8)
    axes[0].set_ylabel("Mean MASE (lower is better)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 0.97))
    fig.tight_layout()
    _save(fig, "full_year.png")


@plt.rc_context(STYLE)
def shap_importance(load, inputs, sample: int = 3000) -> None:
    """Mean absolute SHAP values of the global model, for both feature variants."""
    train = slice(config.TEST_START - pd.Timedelta(weeks=52),
                  config.TEST_START - pd.Timedelta(hours=1))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, variant in zip(axes, TITLES):
        forecaster = models.make_forecaster("global", variant, 24)
        settings = {"series": load.loc[train], "exog": inputs.loc[train],
                    "suppress_warnings": True}
        forecaster.fit(**settings)
        rows = forecaster.create_train_X_y(**settings)[0].sample(
            sample, random_state=config.SEED)
        values = shap.TreeExplainer(forecaster.estimator).shap_values(rows)
        top = pd.Series(np.abs(values).mean(axis=0), index=rows.columns).nlargest(10)[::-1]
        top = top.rename({"_level_skforecast": "building"})
        ax.barh(top.index, top.to_numpy(), color=BLUE, height=0.65)
        ax.set_title(TITLES[variant])
        ax.set_xlabel("Mean |SHAP value|")
        ax.grid(axis="x", color=GRID, lw=0.8)
    fig.tight_layout()
    _save(fig, "shap_importance.png")

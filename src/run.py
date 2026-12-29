"""Run the study.

python -m src.run --download   download the data
python -m src.run              run all experiments, save results and charts
python -m src.run --tune       compare model sizes on the validation period
"""
import argparse
import warnings

import pandas as pd

from src import config, data, evaluate, features, models, plots

MODES = ["local", "global_raw", "global"]


def tune(load, inputs) -> pd.DataFrame:
    """Validation error of each model size (28 days before the test period)."""
    rows = []
    for mode in ("global", "local"):
        chosen = config.MODEL_SIZE[mode]
        for size in config.CANDIDATE_SIZES:
            config.MODEL_SIZE[mode] = size
            forecast = models.backtest(load, inputs, mode, "recent", start=config.VAL_START)
            error = evaluate.score(forecast, load, config.VAL_START)["MASE"].mean()
            rows.append({"mode": mode, "num_leaves": size[0], "trees": size[1], "MASE": error})
        config.MODEL_SIZE[mode] = chosen
    return pd.DataFrame(rows)


def main_comparison(load, inputs, temperature):
    """All models: 24 h ahead, recent features, one year of history."""
    fourier = features.fourier_weather(temperature)
    forecasts = {
        "Naive": models.naive(load, config.TEST_START),
        "SARIMAX": models.sarimax(load, fourier),
        "Local LightGBM": models.backtest(load, inputs, "local", "recent"),
        "Global LightGBM": models.backtest(load, inputs, "global", "recent"),
    }
    scores = pd.concat(
        {name: evaluate.score(f, load, config.TEST_START) for name, f in forecasts.items()},
        names=["model", "building"],
    )
    return forecasts, scores


def compare(load, inputs, variant, history, horizon, modes, start=config.TEST_START) -> dict:
    """Mean MASE per mode, and in how many buildings the global model wins."""
    mase = {
        mode: evaluate.score(
            models.backtest(load, inputs, mode, variant, start, history, horizon),
            load, start)["MASE"]
        for mode in modes
    }
    row = {mode: values.mean() for mode, values in mase.items()}
    row["global_wins"] = int((mase["global"] < mase["local"]).sum())
    row["global_gain_%"] = (1 - row["global"] / row["local"]) * 100
    return row


def history_experiment(load, inputs) -> pd.DataFrame:
    """Does the global model help when there is little data per building?"""
    rows = []
    for variant in ("recent", "older"):
        for label, history in config.HISTORIES.items():
            print(f"  {variant} features, {label}", flush=True)
            rows.append({"features": variant, "history": label,
                         **compare(load, inputs, variant, history, 24, MODES)})
    return pd.DataFrame(rows)


def horizon_experiment(load, inputs) -> pd.DataFrame:
    """One day ahead vs one week ahead."""
    rows = []
    for label, horizon in config.HORIZONS.items():
        for variant in ("recent", "older"):
            for history in ("4 weeks", "1 year"):
                print(f"  {label}, {variant} features, {history}", flush=True)
                rows.append({"horizon": label, "features": variant, "history": history,
                             **compare(load, inputs, variant, config.HISTORIES[history],
                                       horizon, ["local", "global"])})
    return pd.DataFrame(rows)


def year_experiment(load, inputs) -> pd.DataFrame:
    """Repeat the 24 h comparison for 13 periods to cover a full year."""
    rows = []
    for start in config.YEAR_STARTS:
        print(f"  {start:%Y-%m-%d}", flush=True)
        naive = evaluate.score(models.naive(load, start), load, start)["MASE"].mean()
        for variant in ("recent", "older"):
            rows.append({"start": start, "features": variant, "naive": naive,
                         **compare(load, inputs, variant, config.YEAR, 24,
                                   ["local", "global"], start)})
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--download", action="store_true", help="only download the data")
    parser.add_argument("--tune", action="store_true", help="only compare model sizes")
    args = parser.parse_args()
    warnings.filterwarnings("ignore")

    if args.download:
        data.download()
        return
    load, temperature, _ = data.load()
    inputs = features.calendar_weather(temperature)
    if args.tune:
        print(tune(load, inputs).round(3).to_string(index=False))
        return

    config.RESULTS_DIR.mkdir(exist_ok=True)
    config.DOCS_DIR.mkdir(exist_ok=True)

    print("Main comparison...", flush=True)
    forecasts, scores = main_comparison(load, inputs, temperature)
    summary = scores.groupby("model", sort=False).mean()
    scores.round(4).to_csv(config.RESULTS_DIR / "main_by_building.csv")
    summary.round(3).to_csv(config.RESULTS_DIR / "main.csv")
    print(summary.round(3).to_string())
    plots.forecast(load, forecasts, scores)

    print("History length...", flush=True)
    history = history_experiment(load, inputs)
    history.round(3).to_csv(config.RESULTS_DIR / "history_length.csv", index=False)
    print(history.round(3).to_string(index=False))
    plots.history_length(history, summary.loc["Naive", "MASE"])

    print("Horizon...", flush=True)
    horizon = horizon_experiment(load, inputs)
    horizon.round(3).to_csv(config.RESULTS_DIR / "horizon.csv", index=False)
    print(horizon.round(3).to_string(index=False))

    print("Full year...", flush=True)
    year = year_experiment(load, inputs)
    year.round(3).to_csv(config.RESULTS_DIR / "full_year.csv", index=False)
    print(year.round(3).to_string(index=False))
    plots.full_year(year)

    print("SHAP...", flush=True)
    plots.shap_importance(load, inputs)


if __name__ == "__main__":
    main()

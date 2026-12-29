"""Download the Building Data Genome 2 data and prepare the 20 buildings."""
import urllib.request

import pandas as pd

from src import config

BASE_URL = (
    "https://media.githubusercontent.com/media/buds-lab/"
    "building-data-genome-project-2/master/data/"
)
FILES = {
    "electricity_cleaned.csv": "meters/cleaned/electricity_cleaned.csv",
    "metadata.csv": "metadata/metadata.csv",
    "weather.csv": "weather/weather.csv",
}


def download() -> None:
    """Download the source files (about 195 MB), skipping existing ones."""
    config.DATA_DIR.mkdir(exist_ok=True)
    for name, path in FILES.items():
        target = config.DATA_DIR / name
        if target.exists():
            print(f"{name}: already there")
            continue
        print(f"{name}: downloading...")
        partial = target.with_suffix(".part")
        urllib.request.urlretrieve(BASE_URL + path, partial)
        partial.rename(target)


def read_site(site: str = config.SITE):
    """Return hourly electricity, building metadata and temperature for one site."""
    missing = [name for name in FILES if not (config.DATA_DIR / name).exists()]
    if missing:
        raise FileNotFoundError(f"Missing {missing}. Run: python -m src.run --download")

    path = config.DATA_DIR / "electricity_cleaned.csv"
    columns = [c for c in pd.read_csv(path, nrows=0).columns if c.startswith(site + "_")]
    electricity = (
        pd.read_csv(path, usecols=["timestamp"] + columns, parse_dates=["timestamp"])
        .set_index("timestamp").asfreq("h")
    )
    metadata = pd.read_csv(config.DATA_DIR / "metadata.csv").set_index("building_id")
    weather = pd.read_csv(config.DATA_DIR / "weather.csv", parse_dates=["timestamp"])
    temperature = (
        weather[weather["site_id"] == site].drop_duplicates("timestamp")
        .set_index("timestamp")["airTemperature"].reindex(electricity.index)
    )
    return electricity, metadata, temperature


def select_buildings(electricity: pd.DataFrame, metadata: pd.DataFrame) -> pd.DataFrame:
    """Sample 20 buildings by type from those with good quality data."""
    quality = pd.DataFrame({
        "completeness": electricity.notna().mean(),
        "zero_share": (electricity == 0).mean(),
        "mean_kwh": electricity.mean(),
    })
    quality["type"] = metadata.reindex(quality.index)["primaryspaceusage"]
    good = quality[(quality["completeness"] > 0.98) & (quality["zero_share"] < 0.01)
                   & (quality["mean_kwh"] > 5)]
    return pd.concat([
        good[good["type"] == kind].sample(n, random_state=config.SEED)
        for kind, n in config.QUOTA.items()
    ])


def load():
    """Return load (one column per building), temperature and building info."""
    electricity, metadata, temperature = read_site()
    buildings = select_buildings(electricity, metadata)
    # Gaps are small: 0.46% of load and 0.06% of temperature readings.
    load_filled = electricity[buildings.index].interpolate(limit_direction="both")
    return load_filled, temperature.interpolate(limit_direction="both"), buildings

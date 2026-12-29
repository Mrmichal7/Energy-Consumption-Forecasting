# Energy Consumption Forecasting: Global vs Local Models

Should you train one model for many buildings, or a separate model for each?
We compared both approaches on hourly electricity data from 20 buildings.

![Day-ahead forecast vs actual load](docs/forecast.png)

## Key results

**24 hours ahead, 4-week test (23 Oct - 19 Nov 2017), 1 year of training data**

| Model | MASE |
|---|---|
| Local LightGBM (20 models) | **0.506** |
| Global LightGBM (1 model) | **0.509** |
| Naive (same hour last week) | 0.784 |
| SARIMAX with Fourier terms | 0.910 |

- **Both LightGBM approaches cut the naive error by 35%.** One global model matches 20 local ones.
- **With a simpler feature set (only lags of 24, 48 and 168 hours), the global model is
  9-12% better** than the local ones, for every length of training history.
- **Over a full year (13 test periods) this gain is smaller: 6% on average**, with the
  global model ahead in 12 of 13 periods. With all lags, local models are 2.5% better.

![MASE by length of training history](docs/history_length.png)

The full story is in [`notebooks/global_vs_local.ipynb`](notebooks/global_vs_local.ipynb).

## Method

- **Data:** [Building Data Genome 2](https://github.com/buds-lab/building-data-genome-project-2),
  hourly readings from 2016-2017, 20 buildings from one site.
- **Models:** LightGBM through skforecast, SARIMAX, naive baseline.
- **Features:** lagged load, rolling means, temperature, calendar, US holidays.
- **Evaluation:** model size chosen on a separate 4-week validation period. MASE divides
  the error by the weekly naive error in the previous 52 weeks.
- **Leakage tests:** changing load after the forecast is issued does not change the forecast.

## How to run

```bash
git clone https://github.com/Mrmichal7/energy-consumption-forecasting.git
cd energy-consumption-forecasting
python -m venv .venv
source .venv/bin/activate      
pip install -r requirements.txt

python -m src.run --download     
python -m src.run             
python -m pytest
```

## Project structure

```
src/config.py      buildings, periods, model sizes
src/data.py        download, building selection, gap filling
src/features.py    calendar, weather and Fourier features
src/models.py      naive, SARIMAX, global and local LightGBM
src/evaluate.py    MAE, RMSE, MASE
src/plots.py       charts
src/run.py         all experiments
results/           metrics behind every number above
tests/             metric and leakage tests
```

## Limitations

- Models use **measured** temperature. With a real weather forecast, errors would be higher.
- All buildings come from one site, so results may differ elsewhere.
- Model size was chosen on autumn 2017 data, so the full-year check is not fully independent.
- SARIMAX was fitted on 8 weeks of data with one setup for all buildings.

## Authors

Michał Jurczak, Filip Adamczyk, Szymon Barański

Team project for the course *Advanced Machine Learning and Data Analytics*,
MSc in Applied Computer Science, Cracow University of Technology.

Data: Miller et al. (2020), *Scientific Data* 7, 368, licensed under CC BY-SA 4.0.

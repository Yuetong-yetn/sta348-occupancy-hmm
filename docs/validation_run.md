# STA348 Room Occupancy Prediction

Estimate room occupancy from temperature, light, and CO2. The models use 6,129 fitting records and are scored on the same 2,011 validation timestamps.

| Method | Readings used | Validation Brier score |
| --- | --- | ---: |
| IID (Gaussian discriminant analysis) | Current reading | 0.029283 |
| HMM filtering | Current and previous readings | 0.030925 |
| HMM smoothing (lag 3) | Readings through three observations after the target | 0.029935 |

Lower Brier scores are better. The [timeline](../figures/validation_probability_timeline.png) aligns the observed labels and predictions by target time. Lag-3 predictions become available three readings later.

## Files

| File | Purpose |
| --- | --- |
| [practice_standardization.py](../src/practice_standardization.py) | Fits the models and prints validation scores. |
| [plot_validation_timeline.py](../src/plot_validation_timeline.py) | Plots the first entry event with ten readings on each side. |
| [datatraining_fit.csv](../data/datatraining_fit.csv) | Data used to fit model parameters. |
| [datatraining_validation.csv](../data/datatraining_validation.csv) | Data used to score predictions and draw the timeline. |
| [validation_data_manifest.json](../data/validation_data_manifest.json) | Data source, time split, and checksums. |

## Run

From the project root, run with Python 3.10 or later. Install Matplotlib if needed for the plot.

```powershell
py src/practice_standardization.py
py -m pip install matplotlib
py src/plot_validation_timeline.py
```

On macOS or Linux, use `python3` in place of `py`.

Data from Luis Candanedo (2016), [UCI Occupancy Detection](https://doi.org/10.24432/C5X01N), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

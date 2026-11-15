# Is Anyone in the Room? Occupancy Detection with Hidden Markov Models

STA348 (Introduction to Stochastic Processes) group project, Fall 2026.

We estimate, minute by minute, whether an office is occupied using only temperature, light and CO₂ readings. The main question is a trade-off: **decide right away, or wait a few minutes for more readings before deciding?**

## Motivation

A ventilation system can save energy by turning the air down when a room is empty, and should keep the air fresh when people are there. Many buildings already have temperature and CO₂ sensors but no direct way to tell if anyone is present. We want to know how well these readings can answer that question, and how much it helps to wait a few minutes before deciding.

## Approach

The model combines two simple clues:

1. **Rooms don't change state every minute.** If the room was occupied a minute ago, it is very likely still occupied.
2. **Each state has typical readings.** An occupied room is usually brighter, a little warmer, and has more CO₂.

A hidden Markov model (HMM) puts these clues together. The room's true state is hidden; we only see the readings and estimate the probability that the room is occupied.

We compare three methods on exactly the same minutes:

| Method | What it uses |
| --- | --- |
| Current reading only (IID) | This minute's readings |
| Decide now (filtering) | This minute's readings plus the previous minute's belief |
| Wait L minutes (fixed-lag smoothing) | All of the above plus the next L minutes of readings |

Each method is run with all three sensors and with temperature and CO₂ only. Methods are scored by the Brier score (average squared gap between the predicted probability and the true label; lower is better) and by their mistakes just after people arrive or leave.

## Data

[UCI Occupancy Detection](https://archive.ics.uci.edu/dataset/357/occupancy+detection): one office in Belgium, February 2015, about 20,560 one-minute readings, with occupancy labels from time-stamped photos.

| Split | Source | Rows | Period |
| --- | --- | ---: | --- |
| Fit | `datatraining.txt`, before the cutoff | 6,129 | 2015-02-04 17:51 to 2015-02-08 23:58 |
| Validation | `datatraining.txt`, from the cutoff | 2,014 | 2015-02-09 00:00 to 2015-02-10 09:33 |
| Final test | `datatest.txt`, `datatest2.txt` | not used yet | |

Details of the split and file checksums are in [`Data/validation_data_manifest.json`](Data/validation_data_manifest.json).

## Project structure

```
.
├── README.md                          Project overview (this file)
├── midterm_presentation.md            Midterm progress: model, theory, results, next steps
└── Data/
    ├── README.md                      Details of the validation run
    ├── practice_standardization.py    Fits the models and prints validation scores
    ├── plot_validation_timeline.py    Plots predictions around the first arrival
    ├── verify_inference.py            Checks the inference code and analyses errors
    ├── plot_departure.py              Plots the largest error (a departure)
    ├── validation_probability_timeline.png
    ├── departure_error.png
    ├── validation_data_manifest.json  Data source, split and checksums
    └── Prepared/
        ├── datatraining_fit.csv
        └── datatraining_validation.csv
```

## Getting started

Requires Python 3.10 or later. The model scripts use only the standard library; the plots need Matplotlib.

```bash
python -m pip install matplotlib

python Data/practice_standardization.py   # fit models, print validation scores
python Data/plot_validation_timeline.py   # arrival timeline figure
python Data/verify_inference.py           # code checks, error breakdown, lag sweep
python Data/plot_departure.py              # departure error figure
```

Run the commands from the project root. On Windows, use `py` in place of `python`.

## Results so far

Validation results with temperature, light and CO₂ (2,011 shared minutes):

| Method | Brier score |
| --- | ---: |
| Current reading only | 0.029283 |
| Decide now | 0.030925 |
| Wait 3 minutes | 0.029935 |

- **The inference code is correct.** On a small example it matches a full listing of all 256 possible state sequences to within 1.7 × 10⁻¹⁶.
- **Waiting helps up to about 5 minutes,** then stops improving (lag 0 → 0.0310, lag 5 → 0.0300, lag 10 → 0.0300).
- **Waiting helps most when people arrive.** One minute after an arrival, deciding now gives 5%; waiting 3 minutes gives 69%.
- **The largest error is a departure.** After people leave and switch off the lights, CO₂ stays high, and every method says "occupied" for 52 minutes.

See [`midterm_presentation.md`](midterm_presentation.md) for details.

## Status

- [x] Data split, standardisation and model fitting
- [x] Current-reading, decide-now and wait-3-minutes methods
- [x] Verification of the inference code
- [x] Error analysis and first figures
- [ ] Temperature + CO₂ only comparison
- [ ] Full comparison over L = 0, 1, 3, 5, 10 and around arrivals and departures
- [ ] Ventilation rule: switch on fast, switch off after waiting
- [ ] Final results on the two test files
- [ ] Report (R Markdown) and presentation

## References

1. L. R. Rabiner, "A tutorial on hidden Markov models and selected applications in speech recognition," *Proceedings of the IEEE*, vol. 77, no. 2, pp. 257–286, Feb. 1989, doi: 10.1109/5.18626.
2. L. M. Candanedo and V. Feldheim, "Accurate occupancy detection of an office room from light, temperature, humidity and CO₂ measurements using statistical learning models," *Energy and Buildings*, vol. 112, pp. 28–39, Jan. 2016, doi: 10.1016/j.enbuild.2015.11.071.
3. L. M. Candanedo, V. Feldheim, and D. Deramaix, "A methodology based on hidden Markov models for occupancy detection and a case study in a low energy residential building," *Energy and Buildings*, vol. 148, pp. 327–341, Aug. 2017, doi: 10.1016/j.enbuild.2017.05.031.

## License

Data from Luis Candanedo (2016), [UCI Occupancy Detection](https://doi.org/10.24432/C5X01N), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

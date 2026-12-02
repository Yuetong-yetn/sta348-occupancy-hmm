"""Reproduce the STA348 validation and later-test comparison."""

import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path
import sys
from urllib.request import urlopen
from zipfile import ZipFile

import matplotlib
import numpy as np
import pandas as pd

import hmm_occupancy as hmm

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt


PROJECT = Path(__file__).resolve().parents[1]
DATA = PROJECT / "data"
UCI_URL = "https://archive.ics.uci.edu/static/public/357/occupancy+detection.zip"
UCI_SHA256 = "4ae3f46aa98eedff564a9f6924d1635173e2fd2c816004342a9be93076d3a81a"
UCI_COLUMNS = ["row_id", "date", "Temperature", "Humidity", "Light", "CO2", "HumidityRatio", "Occupancy"]
FEATURE_SETS = {
    "with_light": ["Temperature", "Light", "CO2"],
    "no_light": ["Temperature", "CO2"],
}
LAGS = (1, 3, 5, 10)
METHODS = ("GDA", "Filtering", *(f"Lag {lag}" for lag in LAGS), "Full smoothing")
THRESHOLD = 0.5
TRANSITION_RADIUS = 5
PLOT_RADIUS = 10
IDENTIFIERS = ["row_id", "date"]
COLORS = {"GDA": "#146da0", "Filtering": "#b45118", "Lag 3": "#08785b"}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def open_uci_archive(local_zip):
    if local_zip is None:
        with urlopen(UCI_URL, timeout=60) as response:
            content = response.read()
    else:
        content = local_zip.read_bytes()
    if hashlib.sha256(content).hexdigest() != UCI_SHA256:
        raise ValueError("The UCI Occupancy Detection ZIP failed its SHA-256 check.")
    return ZipFile(BytesIO(content))


def read_uci(archive, filename, columns):
    # The release header omits the row ID present in the first field of each record.
    with archive.open(filename) as contents:
        return pd.read_csv(contents, skiprows=1, names=UCI_COLUMNS, usecols=columns, parse_dates=["date"])


def validate_sequence(frame, rows, labelled):
    assert len(frame) == rows and labelled == ("Occupancy" in frame)
    assert frame["row_id"].is_unique and not frame.isna().any().any()
    assert frame["date"].diff().dropna().dt.total_seconds().between(59, 61).all()
    assert np.isfinite(frame[FEATURE_SETS["with_light"]].to_numpy()).all()
    if labelled:
        assert set(frame["Occupancy"]) == {0, 1}
    return frame


def predict(hmm, fit, evaluation):
    assert "Occupancy" not in evaluation
    forecasts, parameters = {}, {}
    for condition, features in FEATURE_SETS.items():
        model = hmm.Model(fit, features)
        likelihoods = model.loglik(evaluation)
        iid, filtered, emissions = hmm.infer(model, likelihoods)
        n = len(evaluation)
        fixed = {
            f"Lag {lag}": hmm.fixed_lag(model, filtered, emissions, lag, n - lag)
            for lag in LAGS
        }
        offline = hmm.full_smooth(model, filtered, emissions)
        target = n // 2
        # Check that later observations cannot alter estimates already available.
        for lag in (0, *LAGS):
            stop = target + lag + 1
            _, prefix_filter, prefix_e = hmm.infer(model, likelihoods[:stop])
            if lag == 0:
                np.testing.assert_allclose(filtered[target], prefix_filter[target], atol=1e-14)
            else:
                prefix = hmm.fixed_lag(model, prefix_filter, prefix_e, lag, target + 1)
                np.testing.assert_allclose(fixed[f"Lag {lag}"][target], prefix[target], atol=1e-14)
        np.testing.assert_allclose(hmm.fixed_lag(model, filtered, emissions, 0, n), filtered, atol=1e-14)
        np.testing.assert_allclose(offline[-1], filtered[-1], atol=1e-14)
        np.testing.assert_allclose(model.A.sum(axis=1), 1, atol=1e-14)
        for posterior in (iid, filtered, *fixed.values(), offline):
            assert np.isfinite(posterior).all() and ((0 <= posterior) & (posterior <= 1)).all()
            np.testing.assert_allclose(posterior.sum(axis=1), 1, atol=1e-14)
        result = {"GDA": iid, "Filtering": filtered, **fixed, "Full smoothing": offline}
        forecasts[condition] = {name: posterior[:, 1] for name, posterior in result.items()}
        parameters[condition] = {
            "features": features,
            "train_mean": model.m.tolist(),
            "train_sample_sd": model.s.tolist(),
            "initial_prior": model.prior.tolist(),
            "transition_counts": model.N.astype(int).tolist(),
            "transition_matrix": model.A.tolist(),
            "gaussian_means": [mu.tolist() for mu in model.mu],
            "gaussian_covariances": [cov.tolist() for cov in model.cov],
        }
    return forecasts, parameters


def scores(hmm, probability, labels):
    if len(labels) == 0:
        return {key: np.nan for key in ("brier", "accuracy", "balanced_accuracy", "fn_rate", "fp_rate")} | {
            "n": 0, "occupied": 0, "vacant": 0, "fn": 0, "fp": 0,
        }
    score = hmm.score(probability, labels)
    occupied = int(labels.sum())
    vacant = len(labels) - occupied
    fn_rate = score["miss"] / occupied if occupied else np.nan
    fp_rate = score["fa"] / vacant if vacant else np.nan
    return {
        "n": score["n"], "occupied": occupied, "vacant": vacant,
        "brier": score["brier"], "accuracy": score["correct"] / len(labels),
        "balanced_accuracy": 1 - (fn_rate + fp_rate) / 2,
        "fn_rate": fn_rate, "fp_rate": fp_rate, "fn": score["miss"], "fp": score["fa"],
    }


def evaluate(hmm, data, forecasts):
    n = len(data) - max(LAGS)
    labels = data["Occupancy"].to_numpy(dtype=int)
    switches = np.flatnonzero(labels[1:] != labels[:-1]) + 1
    near = np.zeros(n, dtype=bool)
    for switch in switches:
        near[max(0, switch - TRANSITION_RADIUS):min(n, switch + TRANSITION_RADIUS + 1)] = True
    labels = labels[:n]
    rows, window_rows = [], []
    for condition, estimates in forecasts.items():
        filter_brier = scores(hmm, estimates["Filtering"][:n], labels)["brier"]
        gda_brier = scores(hmm, estimates["GDA"][:n], labels)["brier"]
        for method, values in estimates.items():
            values = values[:n]
            overall = scores(hmm, values, labels)
            rows.append({
                "sensor_set": condition, "method": method, **overall,
                "brier_gain_vs_filtering": filter_brier - overall["brier"],
                "brier_gain_vs_gda": gda_brier - overall["brier"],
            })
            for location, mask in (("near_change", near), ("elsewhere", ~near)):
                window_rows.append({
                    "sensor_set": condition, "method": method, "window": location,
                    **scores(hmm, values[mask], labels[mask]),
                })
    return pd.DataFrame(rows), pd.DataFrame(window_rows), switches, near


def build_predictions(data, forecasts):
    columns = data[IDENTIFIERS + ["Occupancy"]].copy()
    common_n = len(data) - max(LAGS)
    columns["common_target"] = np.arange(len(data)) < common_n
    columns["available_at_immediate"] = data["date"]
    delays = {}
    for lag in LAGS:
        due = data["date"].shift(-lag)
        columns[f"available_at_lag_{lag}"] = due
        elapsed = (due - data["date"]).dt.total_seconds().iloc[:common_n]
        delays[str(lag)] = {"min_seconds": int(elapsed.min()), "max_seconds": int(elapsed.max())}
    columns["available_at_full_smoothing"] = data["date"].iloc[-1]
    for condition, estimates in forecasts.items():
        for method, probability in estimates.items():
            columns[f"{condition}_{method.lower().replace(' ', '_')}"] = pd.Series(probability)
    return columns, delays


def plot_brier(test, validation, output):
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.4), layout="constrained")
    fig.suptitle("Waiting versus Brier score", fontsize=17, fontweight="bold")
    hmm_methods = ["Filtering", *(f"Lag {lag}" for lag in LAGS)]
    for column, (set_name, title) in enumerate((("with_light", "Temperature, light and CO₂"), ("no_light", "Temperature and CO₂"))):
        for row, (scores_frame, period) in enumerate(((validation, "Development validation"), (test, "Later test"))):
            ax = axes[row, column]
            scores = scores_frame.loc[scores_frame.sensor_set == set_name].set_index("method")
            axis_lags = [0, *LAGS]
            ax.plot(axis_lags, scores.loc[hmm_methods, "brier"], "o-", color="#08785b", label="HMM")
            ax.axhline(scores.at["GDA", "brier"], color=COLORS["GDA"], linestyle="--", label="GDA")
            ax.axhline(scores.at["Full smoothing", "brier"], color="#555f6b", linestyle=":", label="Full smoothing")
            ax.set_title(f"{period} · {title}", fontsize=10, loc="left")
            ax.set(xticks=axis_lags, xlabel="Readings waited (0 = filtering)", ylabel="Brier score")
            ax.grid(axis="y", color="#d9e1ea", linewidth=0.7)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=3, frameon=False)
    fig.savefig(output / "fig_brier.png", dpi=180)
    plt.close(fig)


def plot_windows(data, forecasts, switches, output):
    events = {}
    for name, state in (("arrival", 1), ("departure", 0)):
        center = next(int(i) for i in switches if PLOT_RADIUS <= i < len(data) - max(LAGS) - PLOT_RADIUS and data["Occupancy"].iloc[i] == state)
        window = slice(center - PLOT_RADIUS, center + PLOT_RADIUS + 1)
        frame = data.iloc[window]
        events[name] = {"target": str(data["date"].iloc[center]), "row_id": int(data["row_id"].iloc[center])}
        fig, axes = plt.subplots(4, 1, figsize=(9.5, 7), sharex=True, layout="constrained", height_ratios=(1, 1, 1, 2))
        fig.suptitle(f"Later test · First {name} with a complete window · {events[name]['target']}", fontsize=13, fontweight="bold")
        for ax, (feature, label) in zip(axes, (("Temperature", "Temp. (°C)"), ("Light", "Light (lux)"), ("CO2", "CO₂ (ppm)"))):
            ax.plot(frame["date"], frame[feature], color="#293e54", linewidth=1.4, marker=".")
            ax.set_ylabel(label)
        axes[-1].step(frame["date"], frame["Occupancy"], where="post", linewidth=2.6, color="#7c8692", label="True state")
        for method, linestyle in (("GDA", "--"), ("Filtering", "-."), ("Lag 3", "-")):
            axes[-1].plot(frame["date"], forecasts["with_light"][method][window], linestyle, color=COLORS[method], linewidth=1.8, label=method)
        for ax in axes:
            ax.axvline(data["date"].iloc[center], color="#727b86", linestyle=":", linewidth=1)
            ax.grid(axis="y", color="#d9e1ea", linewidth=0.7)
        axes[-1].axhline(0.5, color="#727b86", linestyle=":", linewidth=1)
        axes[-1].set(ylabel="P(occupied)", ylim=(-0.05, 1.05), xlabel="Target time · lag 3 is available three readings later")
        axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
        axes[-1].legend(ncols=4, loc="upper center", bbox_to_anchor=(0.5, -0.35), frameon=False)
        fig.savefig(output / f"fig_test_{name}.png", dpi=180)
        plt.close(fig)
    return events


def main(output, uci_zip):
    assert hmm.RIDGE == 1e-4 and hmm.PSEUDO == 0.5
    assert hmm.score(np.array([THRESHOLD]), np.array([1]))["correct"] == 1
    brute_error = hmm.brute_check()
    assert brute_error < 1e-12

    fit_csv = DATA / "datatraining_fit.csv"
    val_csv = DATA / "datatraining_validation.csv"
    development_fit = validate_sequence(pd.read_csv(fit_csv, parse_dates=["date"]), 6129, labelled=True)
    validation = validate_sequence(pd.read_csv(val_csv, parse_dates=["date"]), 2014, labelled=True)
    with open_uci_archive(uci_zip) as archive:
        full_fit = validate_sequence(read_uci(archive, "datatraining.txt", UCI_COLUMNS), 8143, labelled=True)
        pd.testing.assert_frame_equal(full_fit, pd.concat([development_fit, validation], ignore_index=True))
        features = validate_sequence(read_uci(archive, "datatest2.txt", UCI_COLUMNS[:-1]), 9752, labelled=False)
        assert full_fit["date"].iloc[-1] < features["date"].iloc[0]
        test_forecasts, parameters = predict(hmm, full_fit, features)
        val_forecasts, _ = predict(hmm, development_fit, validation.drop(columns="Occupancy"))

        # Test labels enter only after all probability sequences have been computed.
        labels = read_uci(archive, "datatest2.txt", IDENTIFIERS + ["Occupancy"])
    pd.testing.assert_frame_equal(features[IDENTIFIERS], labels[IDENTIFIERS])
    assert set(labels["Occupancy"]) == {0, 1}
    test = features.assign(Occupancy=labels["Occupancy"])
    test_metrics, boundary, switches, near = evaluate(hmm, test, test_forecasts)
    val_metrics, _, _, _ = evaluate(hmm, validation, val_forecasts)
    predictions, delays = build_predictions(test, test_forecasts)
    assert len(test_metrics) == len(val_metrics) == 14 and len(boundary) == 28
    assert (test_metrics.n == 9742).all() and (val_metrics.n == 2004).all()
    output.mkdir(parents=True, exist_ok=True)
    test_metrics.to_csv(output / "test_metrics.csv", index=False)
    val_metrics.to_csv(output / "validation_metrics.csv", index=False)
    boundary.to_csv(output / "test_switch_windows.csv", index=False)
    predictions.to_csv(output / "test_predictions.csv", index=False)
    plot_brier(test_metrics, val_metrics, PROJECT / "figures")
    events = plot_windows(test, test_forecasts, switches, PROJECT / "figures")

    meta = {
        "uci_archive": {"url": UCI_URL, "sha256": UCI_SHA256},
        "input_sha256": {path.relative_to(PROJECT).as_posix(): sha256(path) for path in (fit_csv, val_csv)},
        "hmm_occupancy_py_sha256": sha256(PROJECT / "src" / "hmm_occupancy.py"),
        "runtime": {"python": sys.version.split()[0], "numpy": np.__version__, "pandas": pd.__version__, "matplotlib": matplotlib.__version__},
        "forecasting_uses_test_labels": False, "evaluated_methods": METHODS,
        "threshold": THRESHOLD, "train_rows": len(full_fit), "test_rows": len(test), "common_test_targets": 9742,
        "common_target_occupied": int(predictions.loc[predictions.common_target, "Occupancy"].sum()),
        "test_start": str(test["date"].iloc[0]), "test_end": str(test["date"].iloc[-1]),
        "last_common_target": str(test["date"].iloc[9741]), "test_state_changes": len(switches),
        "near_change_radius_rows": TRANSITION_RADIUS, "near_change_targets": int(near.sum()),
        "lag_elapsed_times": delays, "plotted_events": events, "brute_force_max_error": brute_error,
        "model_parameters": parameters,
    }
    (output / "run_metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(test_metrics[["sensor_set", "method", "brier", "balanced_accuracy", "fn", "fp"]].to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=PROJECT / "results_final")
    parser.add_argument("--uci-zip", type=Path, help="Optional local UCI Occupancy Detection ZIP; SHA-256 is checked.")
    options = parser.parse_args()
    main(options.output, options.uci_zip)

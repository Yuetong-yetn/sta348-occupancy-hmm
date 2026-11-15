import csv
from itertools import pairwise
from math import exp, log, pi, sqrt
from pathlib import Path
from statistics import covariance, mean, stdev

prepared_dir = Path(__file__).resolve().parent / "Prepared"
features = ["Temperature", "Light", "CO2"]

with (prepared_dir / "datatraining_fit.csv").open(encoding="utf-8", newline="") as file:
    fit_rows = list(csv.DictReader(file))

fit_values = {feature: [] for feature in features}
for row in fit_rows:
    for feature in features:
        fit_values[feature].append(float(row[feature]))

fit_means = {feature: mean(fit_values[feature]) for feature in features}
fit_stds = {feature: stdev(fit_values[feature]) for feature in features}


def standardize(raw_value, feature):
    return (float(raw_value) - fit_means[feature]) / fit_stds[feature]


def gaussian_log_density(vector, center, matrix):
    d0, d1, d2 = [value - average for value, average in zip(vector, center)]
    l00 = sqrt(matrix[0][0])
    l10 = matrix[1][0] / l00
    l20 = matrix[2][0] / l00
    l11 = sqrt(matrix[1][1] - l10 ** 2)
    l21 = (matrix[2][1] - l20 * l10) / l11
    l22 = sqrt(matrix[2][2] - l20 ** 2 - l21 ** 2)

    z0 = d0 / l00
    z1 = (d1 - l10 * z0) / l11
    z2 = (d2 - l20 * z0 - l21 * z1) / l22
    distance_squared = z0 ** 2 + z1 ** 2 + z2 ** 2
    log_det = 2 * (log(l00) + log(l11) + log(l22))
    return -0.5 * (3 * log(2 * pi) + log_det + distance_squared)


def normalize(weights):
    total = sum(weights)
    return [weight / total for weight in weights]


def fixed_lag_posterior(target, lag, filtered, likelihoods, transition_matrix):
    backward = [1.0, 1.0]
    for future in range(target + lag, target, -1):
        future_evidence = [
            likelihoods[future][state] * backward[state] for state in (0, 1)
        ]
        backward = normalize([
            sum(transition * evidence for transition, evidence in zip(row, future_evidence))
            for row in transition_matrix
        ])

    return normalize([
        probability * evidence for probability, evidence in zip(filtered[target], backward)
    ])


print("Standardization parameters from the fitting data:")
for feature in features:
    print(f"{feature}: mean={fit_means[feature]:.4f}, std={fit_stds[feature]:.4f}")

with (prepared_dir / "datatraining_validation.csv").open(encoding="utf-8", newline="") as file:
    validation_rows = list(csv.DictReader(file))

first_validation_row = validation_rows[0]
print("\nFirst validation row:")
for feature in features:
    raw_value = float(first_validation_row[feature])
    z_score = standardize(raw_value, feature)
    print(f"{feature}: raw={raw_value:.4f}, z={z_score:.4f}")

values_by_label = {
    0: {feature: [] for feature in features},
    1: {feature: [] for feature in features},
}

for row in fit_rows:
    label = int(row["Occupancy"])
    for feature in features:
        z_score = standardize(row[feature], feature)
        values_by_label[label][feature].append(z_score)

print("\nFeature order:", ", ".join(features))
covariance_ridge = 1e-4
fitted_classes = []

for label in (0, 1):
    class_values = values_by_label[label]
    row_count = len(class_values[features[0]])
    mean_vector = [mean(class_values[feature]) for feature in features]
    covariance_matrix = []

    for first_feature in features:
        matrix_row = []
        for second_feature in features:
            entry = covariance(class_values[first_feature], class_values[second_feature])
            if first_feature == second_feature:
                entry += covariance_ridge
            matrix_row.append(entry)
        covariance_matrix.append(matrix_row)

    prior = row_count / len(fit_rows)
    fitted_classes.append((prior, mean_vector, covariance_matrix))

    print(f"\nOccupancy {label}: {row_count} fitting rows")
    print("Mean vector:", "  ".join(f"{value: .6f}" for value in mean_vector))
    print("Covariance matrix (with diagonal regularization):")
    for matrix_row in covariance_matrix:
        print("  ".join(f"{value: .6f}" for value in matrix_row))

fit_states = [int(row["Occupancy"]) for row in fit_rows]
transition_counts = [[0, 0], [0, 0]]
for current_state, next_state in pairwise(fit_states):
    transition_counts[current_state][next_state] += 1

pseudocount = 0.5
transition_matrix = [
    normalize([count + pseudocount for count in row]) for row in transition_counts
]
initial_prior = [prior for prior, _, _ in fitted_classes]
prior = initial_prior
likelihoods = []
iid_probabilities = []
filtered = []

confusion = [[0, 0], [0, 0]]
squared_errors = []

for row in validation_rows:
    vector = [standardize(row[feature], feature) for feature in features]
    log_likelihoods = [
        gaussian_log_density(vector, center, matrix) for _, center, matrix in fitted_classes
    ]
    anchor = max(log_likelihoods)
    relative = [exp(value - anchor) for value in log_likelihoods]
    likelihoods.append(relative)

    iid_posterior = normalize([initial_prior[state] * relative[state] for state in (0, 1)])
    iid_probabilities.append(iid_posterior[1])
    posterior = normalize([prior[state] * relative[state] for state in (0, 1)])
    filtered.append(posterior)

    prior = [
        sum(posterior[state] * transition_matrix[state][next_state] for state in (0, 1))
        for next_state in (0, 1)
    ]

    prediction = int(iid_posterior[1] >= 0.5)
    actual = int(row["Occupancy"])
    confusion[actual][prediction] += 1
    squared_errors.append((iid_posterior[1] - actual) ** 2)

print(f"\nFirst validation row probability of occupancy: {iid_probabilities[0]:.6e}")

(true_negatives, false_positives), (false_negatives, true_positives) = confusion
total = len(squared_errors)
accuracy = (true_negatives + true_positives) / total
unoccupied_recall = true_negatives / (true_negatives + false_positives)
occupied_recall = true_positives / (true_positives + false_negatives)
balanced_accuracy = (unoccupied_recall + occupied_recall) / 2

print("\nThree-feature IID baseline on the validation data:")
print("Validation rows:", total)
print("Confusion matrix (actual rows, predicted columns):", confusion)
print(f"Accuracy: {accuracy:.2%}")
print(f"Balanced accuracy: {balanced_accuracy:.2%}")
print(f"Brier score: {mean(squared_errors):.6f}")
print("False negatives:", false_negatives)

lag = 3
target_count = len(validation_rows) - lag
lag_probabilities = []
errors = {"IID": [], "Filtering": [], "Lag 3": []}

for target in range(target_count):
    smoothed = fixed_lag_posterior(target, lag, filtered, likelihoods, transition_matrix)
    lag_probabilities.append(smoothed[1])
    actual = int(validation_rows[target]["Occupancy"])
    errors["IID"].append((iid_probabilities[target] - actual) ** 2)
    errors["Filtering"].append((filtered[target][1] - actual) ** 2)
    errors["Lag 3"].append((smoothed[1] - actual) ** 2)

print("\nFixed-lag comparison on shared validation targets:")
print("Transition counts:", transition_counts)
print("First target time:", validation_rows[0]["date"])
print("First lag-3 available time:", validation_rows[lag]["date"])
print(f"First lag-3 occupancy probability: {lag_probabilities[0]:.6e}")
print("Shared target rows:", target_count)
for method, method_errors in errors.items():
    print(f"{method} Brier score: {mean(method_errors):.6f}")

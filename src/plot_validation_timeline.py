from datetime import datetime

import matplotlib.dates as mdates
import matplotlib.pyplot as plt

from practice_standardization import (
    filtered,
    iid_probabilities,
    lag_probabilities,
    prepared_dir,
    validation_rows,
)

radius = 10
shared_count = len(lag_probabilities)
labels = [int(row["Occupancy"]) for row in validation_rows[:shared_count]]

# Select the first entry event with a complete window of shared target times.
entry_index = next(
    index for index in range(radius, shared_count - radius)
    if labels[index - 1] == 0 and labels[index] == 1
)
window = slice(entry_index - radius, entry_index + radius + 1)
times = [datetime.fromisoformat(row["date"]) for row in validation_rows[window]]

fig, ax = plt.subplots(figsize=(10, 4.8), layout="constrained")
fig.suptitle(f"Room occupancy around the first validation entry | {times[radius]:%Y-%m-%d}")
ax.step(times, labels[window], where="post", color="#202830", linewidth=2.4,
        label="True label", alpha=0.70)
ax.plot(times, iid_probabilities[window], color="#0072B2", linestyle="--", label="IID")
ax.plot(times, [posterior[1] for posterior in filtered[window]], color="#D55E00",
        linestyle="-.", label="Filtering")
ax.plot(times, lag_probabilities[window], color="#007A5E", marker="o", markersize=3.5,
        label="Lag = 3")

ax.axvline(times[radius], color="#66727D", linestyle=":", linewidth=1)
ax.axhline(0.5, color="#66727D", linestyle=":", linewidth=1)
ax.set(xlabel="Target time (lag = 3 uses the next three readings)",
       ylabel="Occupied probability / label", ylim=(-0.06, 1.06))
ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncols=4, frameon=False)

output = prepared_dir.parent / "figures" / "validation_probability_timeline.png"
fig.savefig(output, dpi=220)
plt.close(fig)
print(f"Entry time: {times[radius]:%Y-%m-%d %H:%M:%S}")
print(f"Saved: {output}")

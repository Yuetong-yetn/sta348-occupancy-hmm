import json, subprocess, sys, numpy as np, pandas as pd, matplotlib
from pathlib import Path
PROJECT = Path(__file__).resolve().parents[1]
DATA, FIGURES, RESULTS = PROJECT / "data", PROJECT / "figures", PROJECT / "results_val"
matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.dates as mdates
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#E3E6EA", "grid.linewidth": 0.6,
                     "axes.edgecolor": "#8A929C", "xtick.color": "#4A5568", "ytick.color": "#4A5568"})
C = {"IID": "#0072B2", "Filtering": "#D55E00", "Lag 3": "#007A5E"}
LS = {"IID": "--", "Filtering": "-.", "Lag 3": "-"}
if not (RESULTS / "results.json").exists():
    subprocess.run([sys.executable, str(PROJECT / "src" / "hmm_occupancy.py"), str(DATA / "datatraining_fit.csv"),
                    str(DATA / "datatraining_validation.csv"), str(RESULTS)], check=True)
P = pd.read_csv(RESULTS / "probabilities.csv", parse_dates=["date"])
R = json.load(open(RESULTS / "results.json"))
y = P["y"].to_numpy()

# Figure 1: first arrival window
i0 = next(i for i in range(10, len(y)) if y[i-1] == 0 and y[i] == 1)
w = slice(i0 - 10, i0 + 11); t = P["date"][w]
fig, ax = plt.subplots(figsize=(7.2, 3.0), layout="constrained")
ax.step(t, y[w], where="post", color="#9AA3AD", lw=3, label="True state")
for k in ["IID", "Filtering", "Lag 3"]:
    ax.plot(t, P[f"TLC|{k}"][w], LS[k], color=C[k], lw=2, marker="o", ms=4, label=k)
ax.axhline(0.5, color="#8A929C", lw=0.8, ls=":")
ax.set_ylabel("P(occupied)"); ax.set_ylim(-0.05, 1.05)
ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
ax.set_xlabel("Target minute on 9 Feb 2015 (lag 3 is known three readings later)")
ax.legend(ncols=4, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False)
fig.savefig(FIGURES / "fig_validation_arrival.png", dpi=220); plt.close(fig)

# Figure 2: lag sweep, small multiples
keys = ["Filtering", "Lag 1", "Lag 2", "Lag 3", "Lag 5", "Lag 10", "Full smoothing"]
xl = ["0", "1", "2", "3", "5", "10", "all"]
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.8), layout="constrained")
for ax, s, title in [(axs[0], "TLC", "Temperature, light, CO$_2$"), (axs[1], "TC", "Temperature, CO$_2$ (no light)")]:
    b = [R["sets"][s]["sweep"][k]["brier"] for k in keys]
    ax.plot(range(len(keys)), b, "-", color=C["Lag 3"], lw=2, marker="o", ms=5, label="HMM, lag L")
    iid = R["sets"][s]["sweep"]["IID"]["brier"]
    ax.axhline(iid, color=C["IID"], ls="--", lw=1.6, label="IID (GDA)")
    ax.text(len(keys) - 0.9, iid, "IID", va="bottom", ha="left", color="#1F2937", fontsize=9)
    ax.set_xticks(range(len(keys)), xl); ax.set_xlabel("Readings waited, L")
    ax.set_title(title, fontsize=10, loc="left"); ax.set_xlim(-0.3, len(keys) - 0.3 + 0.6)
axs[0].set_ylabel("Brier score (lower is better)")
axs[0].legend(frameon=False, loc="upper right", fontsize=8.5)
fig.savefig(FIGURES / "fig_lag_sweep.png", dpi=220); plt.close(fig)

# Figure 3: departure, three stacked panels sharing time
ev = pd.read_csv(DATA / "datatraining_validation.csv", parse_dates=["date"])
m = (ev["date"] >= "2015-02-09 17:30") & (ev["date"] <= "2015-02-09 19:30")
mp = (P["date"] >= "2015-02-09 17:30") & (P["date"] <= "2015-02-09 19:30")
fig, axs = plt.subplots(3, 1, figsize=(7.2, 3.9), sharex=True, layout="constrained",
                        gridspec_kw={"height_ratios": [1, 0.8, 1.2]})
occ = ev.loc[m]
def shade(ax):
    on = occ["date"][occ["Occupancy"] == 1]
    ax.axvspan(on.min(), on.max(), color="#E7EAEE", lw=0, zorder=0)
shade(axs[0]); axs[0].plot(occ["date"], occ["CO2"], color="#14213D", lw=1.8); axs[0].set_ylabel("CO$_2$ (ppm)")
shade(axs[1]); axs[1].plot(occ["date"], occ["Light"], color="#14213D", lw=1.8); axs[1].set_ylabel("Light (lux)")
shade(axs[2])
for k in ["IID", "Filtering", "Lag 3"]:
    axs[2].plot(P["date"][mp], P[f"TLC|{k}"][mp], LS[k], color=C[k], lw=1.8, label=k)
axs[2].axhline(0.5, color="#8A929C", lw=0.8, ls=":"); axs[2].set_ylabel("P(occupied)"); axs[2].set_ylim(-0.05, 1.05)
axs[2].legend(ncols=3, frameon=False, loc="center left", bbox_to_anchor=(0.25, 0.3), fontsize=8.5)
axs[0].text(occ["date"].iloc[3], occ["CO2"].min() + 20, "shaded: truly occupied", fontsize=8.5, color="#4A5568")
axs[2].xaxis.set_major_formatter(mdates.DateFormatter("%H:%M")); axs[2].set_xlabel("9 Feb 2015 (validation data)")
fig.savefig(FIGURES / "fig_validation_departure.png", dpi=220); plt.close(fig)
print("ok")

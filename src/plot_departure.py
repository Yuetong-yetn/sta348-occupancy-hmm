"""Figure: the departure error on 2015-02-09. Run from the src/ folder of the team package."""
import sys, io, contextlib
from datetime import datetime
from pathlib import Path
sys.path.insert(0, sys.argv[1] if len(sys.argv) > 1 else str(Path(__file__).resolve().parent))
with contextlib.redirect_stdout(io.StringIO()):
    import practice_standardization as B
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.dates as mdates
rows = B.validation_rows; m = len(B.lag_probabilities)
t = [datetime.fromisoformat(r["date"]) for r in rows]
lo, hi = datetime(2015,2,9,17,30), datetime(2015,2,9,19,30)
idx = [i for i in range(m) if lo <= t[i] < hi]
win = [i for i in range(m) if datetime(2015,2,9,18,4) <= t[i] <= datetime(2015,2,9,18,56)]
for name, p in [("IID", B.iid_probabilities), ("Filter", [x[1] for x in B.filtered]), ("Lag3", B.lag_probabilities)]:
    print(name, "FP in 18:04-18:56:", sum(p[i] >= .5 and rows[i]["Occupancy"] == "0" for i in win), "of", len(win))
dep = next(i for i in idx if rows[i-1]["Occupancy"] == "1" and rows[i]["Occupancy"] == "0")
print("departure at", rows[dep]["date"], "CO2", rows[dep]["CO2"], "Light", rows[dep]["Light"])
end = win[-1]; print("end", rows[end]["date"], "CO2", rows[end]["CO2"], "next", rows[end+1]["date"], rows[end+1]["CO2"], "IID", round(B.iid_probabilities[end+1],2))
fig, (a1, a2) = plt.subplots(2, 1, figsize=(9, 5.2), sharex=True, layout="constrained")
tt = [t[i] for i in idx]; lab = [int(rows[i]["Occupancy"]) for i in idx]
for ax in (a1, a2):
    ax.fill_between(tt, 0, 1, where=[l == 1 for l in lab], step="post", color="0.88", transform=ax.get_xaxis_transform(), label="Truly occupied" if ax is a2 else None)
a1.plot(tt, [float(rows[i]["CO2"]) for i in idx], color="#202830", lw=1.6, label="CO$_2$ (ppm)")
a1b = a1.twinx(); a1b.plot(tt, [float(rows[i]["Light"]) for i in idx], color="#E69F00", lw=1.4, ls="--", label="Light (lux)")
a1.set_ylabel("CO$_2$ (ppm)"); a1b.set_ylabel("Light (lux)", color="#B07A00")
a1.legend(handles=[a1.lines[0], a1b.lines[0]], loc="upper right", frameon=False, fontsize=9)
a2.plot(tt, [B.iid_probabilities[i] for i in idx], color="#0072B2", ls="--", label="IID")
a2.plot(tt, [B.filtered[i][1] for i in idx], color="#D55E00", ls="-.", label="Filtering")
a2.plot(tt, [B.lag_probabilities[i] for i in idx], color="#007A5E", lw=1.6, label="Lag = 3")
a2.axhline(.5, color="0.5", ls=":", lw=1); a2.set_ylim(-.05, 1.05); a2.set_ylabel("P(occupied)")
a2.legend(loc="center right", frameon=False, fontsize=9, ncols=1)
a2.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M")); a2.set_xlabel("2015-02-09 (validation data)")
fig.suptitle("After people leave, CO$_2$ stays high: every method keeps saying 'occupied' for about 50 minutes", fontsize=11)
fig.savefig(Path(__file__).resolve().parents[1] / "figures" / "departure_error.png", dpi=200)

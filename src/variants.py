"""Exploratory variants on validation (same 2,004 targets): dCO2 feature, weaker persistence, tempered emissions."""
import json, numpy as np
from pathlib import Path
PROJECT = Path(__file__).resolve().parents[1]
DATA, FIGURES, RESULTS = PROJECT / "data", PROJECT / "figures", PROJECT / "results_val"
from hmm_occupancy import *
fit, ev = load(DATA / "datatraining_fit.csv"), load(DATA / "datatraining_validation.csv")
fit = add_dco2(fit); ev = add_dco2(ev, fit["CO2"].iloc[-1])
y = ev["Occupancy"].to_numpy(int); n = len(y); M = n - 10
def run(feats, g=1.0, w=1.0):
    m = Model(fit, feats)
    m.A = g * m.A + (1 - g) * np.outer(np.ones(2), m.prior)
    iid, a, E = infer(m, w * m.loglik(ev)); l3 = fixed_lag(m, a, E, 3, n - 3)[:, 1]
    return {k: score(p[:M], y[:M]) for k, p in [("IID", iid[:, 1]), ("Filtering", a[:, 1]), ("Lag 3", l3)]}
base = {"light": ["Temperature", "Light", "CO2"], "nolight": ["Temperature", "CO2"]}
out = {}
for s, f in base.items():
    out[s] = {"baseline": run(f), "dCO2": run(f + ["dCO2"]), "weak_g0.1": run(f, g=0.1), "temper_w0.3": run(f, w=0.3)}
RESULTS.mkdir(exist_ok=True)
json.dump(out, open(RESULTS / "variants.json", "w"), indent=1)
for s in out:
    for v, r in out[s].items():
        print(s, v, " | ".join(f"{k} {r[k]['brier']:.4f} ({r[k]['correct']})" for k in r))

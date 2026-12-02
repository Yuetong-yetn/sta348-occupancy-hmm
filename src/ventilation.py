"""Ventilation decision rules from occupancy probabilities (scenario application).
Cost per minute: c_FN for an occupied minute with ventilation off, c_FP for a vacant minute with it on.
Bayes rule: ventilate iff p > tau = c_FP / (c_FP + c_FN)."""
import json, sys, numpy as np
from pathlib import Path
PROJECT = Path(__file__).resolve().parents[1]
DATA, FIGURES, RESULTS = PROJECT / "data", PROJECT / "figures", PROJECT / "results_val"
from hmm_occupancy import *

def policies(iid, filt, E, model, tau, L, n):
    """Return on/off sequences (length n) for each rule; all rules use only data available at time t."""
    on_iid = iid > tau
    on_filt = filt[:, 1] > tau
    # fast on, slow off: turn on when filtered p > tau; when on, turn off only if the filtered p < tau
    # AND the lag-L estimate of minute t-L (available now) is also < tau
    lagp = np.full(n, np.nan)
    lagp[:n - L] = fixed_lag(model, filt, E, L, n - L)[:, 1]   # lagp[s] is known at time s+L
    on_hyst = np.zeros(n, bool); state = False
    for t in range(n):
        if not state:
            state = filt[t, 1] > tau
        else:
            s = t - L
            confirmed_vacant = s >= 0 and lagp[s] < tau
            state = not (filt[t, 1] < tau and confirmed_vacant)
        on_hyst[t] = state
    return {"IID": on_iid, "Filtering": on_filt, f"Fast on, slow off (L={L})": on_hyst}

def evaluate(on, y, cfn, cfp):
    unvent = int(((~on) & (y == 1)).sum()); waste = int((on & (y == 0)).sum())
    switches = int((on[1:] != on[:-1]).sum())
    return dict(unventilated=unvent, wasted=waste, switches=switches, cost=cfn * unvent + cfp * waste)

def run(fit, ev, feats, ratios=(1, 4, 10), L=3):
    m = Model(fit, feats); iid, filt, E = infer(m, m.loglik(ev))
    y = ev["Occupancy"].to_numpy(int); n = len(y)
    out = {}
    for r in ratios:      # r = c_FN / c_FP, with c_FP = 1
        tau = 1 / (1 + r)
        P = policies(iid[:, 1], filt, E, m, tau, L, n)
        out[str(r)] = {"tau": tau, **{k: evaluate(v, y, r, 1) for k, v in P.items()}}
    oracle_switches = int((y[1:] != y[:-1]).sum())
    return out, oracle_switches, n

if __name__ == "__main__":
    fit, ev = load(DATA / "datatraining_fit.csv"), load(DATA / "datatraining_validation.csv")
    RESULTS.mkdir(exist_ok=True)
    res = {}
    for name, feats in [("TLC", ["Temperature", "Light", "CO2"]), ("TC", ["Temperature", "CO2"])]:
        for L in (3, 10):
            r, osw, n = run(fit, ev, feats, L=L); res[f"{name}_L{L}"] = r
            print(f"== {name} L={L} (n={n}, true switches={osw})")
            for ratio, d in r.items():
                print(f"  ratio {ratio} tau={d['tau']:.3f}")
                for k, v in d.items():
                    if k != "tau": print(f"    {k:28s} {v}")
    res["true_switches"] = osw
    json.dump(res, open(RESULTS / "ventilation.json", "w"), indent=1)

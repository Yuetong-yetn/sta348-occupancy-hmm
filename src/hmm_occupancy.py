"""Two-state HMM occupancy analysis: GDA (IID), filtering, fixed-lag and full smoothing.
Usage: python hmm_occupancy.py FIT.csv EVAL.csv [OUTDIR]"""
import sys, json, itertools
import numpy as np, pandas as pd

RIDGE, PSEUDO = 1e-4, 0.5

def load(path):
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"])
    return df.sort_values("date").reset_index(drop=True)

def add_dco2(df, prev_co2=None):
    d = df["CO2"].diff()
    d.iloc[0] = 0.0 if prev_co2 is None else df["CO2"].iloc[0] - prev_co2
    df = df.copy(); df["dCO2"] = d.values
    return df

class Model:
    def __init__(self, fit, feats):
        self.feats = feats
        X = fit[feats].to_numpy(float)
        self.m, self.s = X.mean(0), X.std(0, ddof=1)
        Z = (X - self.m) / self.s
        y = fit["Occupancy"].to_numpy(int)
        self.prior = np.array([(y == 0).mean(), (y == 1).mean()])
        self.mu, self.cov = [], []
        for c in (0, 1):
            Zc = Z[y == c]
            self.mu.append(Zc.mean(0))
            self.cov.append(np.cov(Zc, rowvar=False, ddof=1) + RIDGE * np.eye(len(feats)))
        N = np.zeros((2, 2))
        for a, b in zip(y[:-1], y[1:]): N[a, b] += 1
        self.N = N
        self.A = (N + PSEUDO) / (N + PSEUDO).sum(1, keepdims=True)

    def loglik(self, df):
        Z = (df[self.feats].to_numpy(float) - self.m) / self.s
        out = np.empty((len(Z), 2))
        for c in (0, 1):
            L = np.linalg.cholesky(self.cov[c])
            sol = np.linalg.solve(L, (Z - self.mu[c]).T)
            d2 = (sol ** 2).sum(0)
            out[:, c] = -0.5 * (len(self.feats) * np.log(2 * np.pi) + 2 * np.log(np.diag(L)).sum() + d2)
        return out

def norm(v): return v / v.sum(-1, keepdims=True)

def infer(model, ll):
    """Return IID, filtered posteriors and scaled emission likelihoods."""
    E = np.exp(ll - ll.max(1, keepdims=True))
    iid = norm(model.prior * E)
    n = len(E); alpha = np.empty((n, 2)); q = model.prior
    for t in range(n):
        alpha[t] = norm(q * E[t]); q = alpha[t] @ model.A
    return iid, alpha, E

def fixed_lag(model, alpha, E, L, targets):
    out = np.empty((targets, 2))
    for t in range(targets):
        beta = np.ones(2)
        for s in range(t + L, t, -1):
            beta = norm(model.A @ (E[s] * beta))
        out[t] = norm(alpha[t] * beta)
    return out

def full_smooth(model, alpha, E):
    n = len(E); beta = np.ones((n, 2))
    for t in range(n - 2, -1, -1):
        beta[t] = norm(model.A @ (E[t + 1] * beta[t + 1]))
    return norm(alpha * beta)

def score(p, y):
    yhat = (p >= 0.5).astype(int)
    return dict(brier=float(np.mean((p - y) ** 2)), correct=int((yhat == y).sum()),
                miss=int(((yhat == 0) & (y == 1)).sum()), fa=int(((yhat == 1) & (y == 0)).sum()),
                n=int(len(y)))

def delays(p, y, L, times):
    """For each label change, minutes from the true change until the estimate is first on the
    correct side of 0.5 at the changed minute or later (target delay), plus L for when it is known."""
    res = []
    ch = [i for i in range(1, len(y)) if y[i] != y[i - 1]]
    for k, c in enumerate(ch):
        end = ch[k + 1] if k + 1 < len(ch) else len(y)
        new = y[c]
        hit = next((i for i in range(c, end) if (p[i] >= 0.5) == bool(new)), None)
        res.append(dict(time=str(times[c]), kind="arrival" if new == 1 else "departure",
                        spell=end - c, target_delay=None if hit is None else hit - c,
                        decision_delay=None if hit is None else hit - c + L))
    return res

def brute_check(seed=1, n=8):
    rng = np.random.default_rng(seed)
    A = np.array([[0.9, 0.1], [0.2, 0.8]]); pi0 = np.array([2 / 3, 1 / 3])
    E = rng.uniform(0.1, 1, (n, 2))
    class M: pass
    m = M(); m.A = A; m.prior = pi0
    alpha = np.empty((n, 2)); q = pi0
    for t in range(n): alpha[t] = norm(q * E[t]); q = alpha[t] @ A
    err = 0.0
    for L in (0, 1, 3, 5):
        fl = fixed_lag(m, alpha, E, L, n - L)
        for t in range(n - L):
            w = np.zeros(2)
            for path in itertools.product((0, 1), repeat=t + L + 1):
                pr = pi0[path[0]] * E[0, path[0]]
                for s in range(1, t + L + 1): pr *= A[path[s - 1], path[s]] * E[s, path[s]]
                w[path[t]] += pr
            err = max(err, abs(fl[t, 1] - w[1] / w.sum()))
    return err

if __name__ == "__main__":
    fit, ev = load(sys.argv[1]), load(sys.argv[2])
    out = sys.argv[3] if len(sys.argv) > 3 else "results"
    import os; os.makedirs(out, exist_ok=True)
    contiguous = (ev["date"].iloc[0] - fit["date"].iloc[-1]).total_seconds() <= 90
    fit = add_dco2(fit); ev = add_dco2(ev, fit["CO2"].iloc[-1] if contiguous else None)
    y = ev["Occupancy"].to_numpy(int); n = len(y); times = ev["date"].dt.strftime("%m-%d %H:%M").to_numpy()
    sets = {"TLC": ["Temperature", "Light", "CO2"], "TC": ["Temperature", "CO2"],
            "TLC+dCO2": ["Temperature", "Light", "CO2", "dCO2"], "TC+dCO2": ["Temperature", "CO2", "dCO2"]}
    LAGS = [0, 1, 2, 3, 5, 10]; M10 = n - 10
    R = {"n_eval": n, "brute_force_max_err": brute_check(), "sets": {}}
    probs = {}
    for name, feats in sets.items():
        mod = Model(fit, feats); ll = mod.loglik(ev); iid, alpha, E = infer(mod, ll)
        r = {"prior": mod.prior.tolist(), "A": mod.A.tolist(), "N": mod.N.tolist(),
             "mu": [m.tolist() for m in mod.mu], "cov": [c.tolist() for c in mod.cov],
             "std_mean": mod.m.tolist(), "std_sd": mod.s.tolist()}
        P = {"IID": iid[:, 1], "Filtering": alpha[:, 1]}
        for L in LAGS[1:]: P[f"Lag {L}"] = fixed_lag(mod, alpha, E, L, n - L)[:, 1]
        P["Full smoothing"] = full_smooth(mod, alpha, E)[:, 1]
        r["sweep"] = {k: score(v[:M10], y[:M10]) for k, v in P.items()}
        r["main3"] = {k: score(P[k][:n - 3], y[:n - 3]) for k in ["IID", "Filtering", "Lag 3"]}
        lagof = {"IID": 0, "Filtering": 0, "Full smoothing": None}
        r["delays"] = {k: delays(v[:M10], y[:M10], lagof.get(k, int(k.split()[-1]) if k.startswith("Lag") else 0) or 0, times)
                       for k, v in P.items()}
        ch = [i for i in range(1, n) if y[i] != y[i - 1]]
        near = np.array([any(0 <= i - c < 10 for c in ch) for i in range(M10)])
        r["near_change"] = {k: dict(near=float(np.mean((v[:M10][near] - y[:M10][near]) ** 2)),
                                    far=float(np.mean((v[:M10][~near] - y[:M10][~near]) ** 2)),
                                    n_near=int(near.sum()),
                                    share_near=float(((v[:M10][near] - y[:M10][near]) ** 2).sum() / ((v[:M10] - y[:M10]) ** 2).sum()))
                            for k, v in P.items()}
        R["sets"][name] = r; probs[name] = P
    with open(f"{out}/results.json", "w") as f: json.dump(R, f, indent=1)
    pd.DataFrame({f"{s}|{k}": pd.Series(v) for s, P in probs.items() for k, v in P.items()}).assign(
        date=ev["date"], y=y).to_csv(f"{out}/probabilities.csv", index=False)
    print("brute-force max err", R["brute_force_max_err"])
    for s, r in R["sets"].items():
        print("==", s)
        for k, v in r["sweep"].items(): print(f"  {k:15s} {v}")
        print("  main3", r["main3"])

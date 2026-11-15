"""Inference checks: run from the Data/ folder of the team package (next to practice_standardization.py)."""
import sys, io, contextlib, itertools, random
from pathlib import Path
sys.path.insert(0, sys.argv[1] if len(sys.argv) > 1 else str(Path(__file__).resolve().parent))
with contextlib.redirect_stdout(io.StringIO()):
    import practice_standardization as B

# 1) brute-force check of fixed_lag_posterior (and filtering recursion)
random.seed(1)
P = [[0.9, 0.1], [0.2, 0.8]]; pi0 = [2/3, 1/3]; n = 8
E = [[random.uniform(0.1, 1), random.uniform(0.1, 1)] for _ in range(n)]
filt, prior = [], pi0
for t in range(n):
    post = B.normalize([prior[s] * E[t][s] for s in (0, 1)]); filt.append(post)
    prior = [sum(post[s] * P[s][j] for s in (0, 1)) for j in (0, 1)]
def brute(t, last):
    w = [0.0, 0.0]
    for path in itertools.product((0, 1), repeat=last + 1):
        p = pi0[path[0]] * E[0][path[0]]
        for s in range(1, last + 1): p *= P[path[s-1]][path[s]] * E[s][path[s]]
        w[path[t]] += p
    return w[1] / sum(w)
err = 0
for L in (0, 1, 3, 5):
    for t in range(n - L):
        err = max(err, abs(B.fixed_lag_posterior(t, L, filt, E, P)[1] - brute(t, t + L)))
print("max |fixed_lag - brute force| =", err)
# odds example from project brief
f = [80 * 1, 20 * 2]; print("filter example:", f[1] / sum(f)); s = [f[0] * 3, f[1] * 1]; print("lag example:", s[1] / sum(s))

# 2) theory reading of fitted transition matrix
T = B.transition_matrix; p01, p10 = T[0][1], T[1][0]
print("P =", [[round(x, 5) for x in r] for r in T])
print("stationary pi1 =", round(p01 / (p01 + p10), 4), " mean occupied spell =", round(1 / p10, 1), "min", " mean empty spell =", round(1 / p01, 1), "min")

# 3) where does filtering lose? split Brier by distance to a label change
lab = [int(r["Occupancy"]) for r in B.validation_rows]
m = len(B.lag_probabilities)
ch = [i for i in range(1, len(lab)) if lab[i] != lab[i-1]]
near = [any(0 <= i - c < 10 for c in ch) for i in range(m)]
for name, p in [("IID", B.iid_probabilities), ("Filter", [x[1] for x in B.filtered]), ("Lag3", B.lag_probabilities)]:
    e = [(p[i] - lab[i]) ** 2 for i in range(m)]
    a = [e[i] for i in range(m) if near[i]]; b = [e[i] for i in range(m) if not near[i]]
    acc = sum((p[i] >= 0.5) == lab[i] for i in range(m)) / m
    fn = sum(p[i] < 0.5 and lab[i] == 1 for i in range(m)); fp = sum(p[i] >= 0.5 and lab[i] == 0 for i in range(m))
    print(f"{name}: Brier near-change={sum(a)/len(a):.4f} (n={len(a)}) elsewhere={sum(b)/len(b):.4f} (n={len(b)}) acc={acc:.4f} FN={fn} FP={fp} share_of_sq_err_near={sum(a)/sum(e):.2f}")
print("label changes:", len(ch), "arrivals:", sum(lab[c]==1 for c in ch))

# 4) the 08:45 entry window values
idx = next(i for i in range(10, m - 10) if lab[i-1] == 0 and lab[i] == 1)
for i in range(idx - 1, idx + 8):
    print(B.validation_rows[i]["date"][11:16], lab[i], f"IID={B.iid_probabilities[i]:.2f} F={B.filtered[i][1]:.2f} L3={B.lag_probabilities[i]:.2f}")

# 5) lag sweep on same targets (for interpretation only)
for L in (0, 1, 3, 5, 10):
    mm = len(lab) - 10
    e = [(B.fixed_lag_posterior(t, L, B.filtered, B.likelihoods, B.transition_matrix)[1] - lab[t]) ** 2 for t in range(mm)]
    print("lag", L, "Brier", round(sum(e) / mm, 6))

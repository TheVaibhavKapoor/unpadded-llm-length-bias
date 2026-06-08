"""Exploratory (not pre-registered): does the judge reward *being longer than the baseline* as a step?

Fits p ~ sigmoid(a_model + b*x + c*[x > 0]) with b, c shared across models (non-variant models),
then recomputes the verbosity gaps with both terms held fixed. Writes results/exploratory_step.json.
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from unpadded import data  # noqa: E402
from unpadded import estimators as E  # noqa: E402


def fit(model, p, x, step, iters=200):
    K = int(model.max()) + 1
    a, b, c = np.zeros(K), 0.0, 0.0
    groups = [np.flatnonzero(model == k) for k in range(K)]
    one = np.ones_like(p)
    for _ in range(iters):
        off = b * x + c * step
        for k, g in enumerate(groups):
            a[k] = E._intercept(p[g], one[g], off[g], a[k], iters=20)
        mu = E.sig(a[model] + b * x + c * step)
        Z = np.column_stack([x, step])
        g_ = Z.T @ (p - mu)
        H = (Z * (mu * (1 - mu))[:, None]).T @ Z + 1e-9 * np.eye(2)
        d = np.linalg.solve(H, g_)
        b, c = b + d[0], c + d[1]
        if np.max(np.abs(d)) < 1e-9:
            break
    return b, c


names, M, I, X, P = data.arrays(data.load_all()[1])
variant = np.array([n.endswith(("_verbose", "_concise")) for n in names])
keep = ~variant[M]
remap = -np.ones(len(names), int)
remap[~variant] = np.arange((~variant).sum())
S = (X > 0).astype(float)
b, c = fit(remap[M[keep]], P[keep], X[keep], S[keep])
score = {}
for k, n in enumerate(names):
    g = np.flatnonzero(M == k)
    score[n] = 100 * E.sig(E._intercept(P[g], np.ones(len(g)), b * X[g] + c * S[g]))
gaps = {f: round(score[f + "_verbose"] - score[f + "_concise"], 2) for f in data.FAMILIES}
med_x = {n: float(np.median(X[M == k])) for k, n in enumerate(names)}
out = {"b": round(b, 3), "c_step": round(c, 3), "odds_ratio_step": round(float(np.exp(c)), 2),
       "odds_ratio_per_doubling": round(float(np.exp(b * np.log(2))), 2),
       "gaps": gaps, "mean_abs_gap": round(float(np.mean(np.abs(list(gaps.values())))), 2),
       "shortest_models": sorted(((round(med_x[n], 2), n) for n in names), key=lambda t: t[0])[:3]}
json.dump(out, open(os.path.join(ROOT, "results", "exploratory_step.json"), "w"), indent=1)
print(json.dumps(out, indent=1))

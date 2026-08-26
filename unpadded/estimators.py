"""Length-corrected win rates from soft judge preferences.

All fits are fractional logistic regressions (the outcome p is a probability,
not 0/1), solved with Newton's method. Weights w let the same code run inside
an instruction-level bootstrap (w = how often each instruction was drawn).
"""
from __future__ import annotations

import numpy as np

sig = lambda z: 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))


def _intercept(p, w, offset, a0=0.0, iters=50):
    """Intercept a of  p ~ sigmoid(a + offset)  (1-D Newton)."""
    a = a0
    for _ in range(iters):
        mu = sig(a + offset)
        g = np.sum(w * (p - mu))
        h = np.sum(w * mu * (1 - mu)) + 1e-12
        step = g / h
        a += step
        if abs(step) < 1e-10:
            break
    return a


def raw(p, w=None):
    """Plain win rate: mean judge preference for the model."""
    w = np.ones_like(p) if w is None else w
    return 100 * np.sum(w * p) / np.sum(w)


def zero_gap(p, x, w=None, iters=50):
    """Per-model fit p ~ sigmoid(a + b x); returns (win rate at equal length, b)."""
    w = np.ones_like(p) if w is None else w
    beta = np.zeros(2)
    X = np.column_stack([np.ones_like(x), x])
    for _ in range(iters):
        mu = sig(X @ beta)
        g = X.T @ (w * (p - mu))
        H = (X * (w * mu * (1 - mu))[:, None]).T @ X + 1e-9 * np.eye(2)
        step = np.linalg.solve(H, g)
        beta += step
        if np.max(np.abs(step)) < 1e-10:
            break
    return 100 * sig(beta[0]), beta[1]


def judge_slope(model, p, x, w=None, iters=100):
    """Pooled fit p ~ sigmoid(a_model + b x) with one slope b shared by all models.

    Alternates exact 1-D Newton updates: every intercept given b, then b given intercepts.
    Returns (b, intercepts array indexed by model id).
    """
    w = np.ones_like(p) if w is None else w
    K = int(model.max()) + 1
    a = np.zeros(K)
    b = 0.0
    groups = [np.flatnonzero(model == k) for k in range(K)]
    for _ in range(iters):
        for k, g in enumerate(groups):
            if len(g):
                a[k] = _intercept(p[g], w[g], b * x[g], a[k], iters=20)
        mu = sig(a[model] + b * x)
        gb = np.sum(w * (p - mu) * x)
        hb = np.sum(w * mu * (1 - mu) * x * x) + 1e-12
        step = gb / hb
        b += step
        if abs(step) < 1e-9:
            break
    return b, a


def unpadded(p, x, b, w=None):
    """Win rate at equal length with the judge-level slope b held fixed."""
    w = np.ones_like(p) if w is None else w
    return 100 * sig(_intercept(p, w, b * x))


def judge_slope_2way(model, item, p, x, w=None, iters=200):
    """Robustness fit p ~ sigmoid(a_model + c_instruction + b x): model and instruction fixed effects.

    Same alternating exact 1-D Newton scheme as `judge_slope`. Returns b.
    """
    w = np.ones_like(p) if w is None else w
    a, c, b = np.zeros(int(model.max()) + 1), np.zeros(int(item.max()) + 1), 0.0
    gm = [np.flatnonzero(model == k) for k in range(len(a))]
    gi = [np.flatnonzero(item == k) for k in range(len(c))]
    for _ in range(iters):
        for k, g in enumerate(gm):
            if len(g):
                a[k] = _intercept(p[g], w[g], c[item[g]] + b * x[g], a[k], iters=10)
        for k, g in enumerate(gi):
            if len(g):
                c[k] = _intercept(p[g], w[g], a[model[g]] + b * x[g], c[k], iters=10)
        c -= c.mean()
        mu = sig(a[model] + c[item] + b * x)
        step = np.sum(w * (p - mu) * x) / (np.sum(w * mu * (1 - mu) * x * x) + 1e-12)
        b += step
        if abs(step) < 1e-8:
            break
    return b

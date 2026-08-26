"""Run the pre-registered experiments (paper/PREREGISTRATION.md) and write results/results.json.

Usage:  python scripts/run_experiments.py      (CPU; downloads ~35 MB of annotations once)
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from unpadded import data  # noqa: E402
from unpadded import estimators as E  # noqa: E402

B = int(os.environ.get("UNPADDED_B", 1000))


def spearman(a, b):
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    return float(np.corrcoef(ra, rb)[0, 1])


def r2(x):
    return None if x is None else round(float(x), 3)


def ci(v):
    v = np.asarray(v, float)
    return [r2(np.percentile(v, 2.5)), r2(np.percentile(v, 97.5))]


def basic_ci(theta, v):
    """Basic (pivotal) bootstrap interval 2*theta - q, robust to a biased bootstrap mean."""
    v = np.asarray(v, float)
    return [r2(2 * theta - np.percentile(v, 97.5)), r2(2 * theta - np.percentile(v, 2.5))]


def main():
    t0 = time.time()
    rows, models = data.load_all()
    lb = {r["name"]: r for r in rows}
    names, M, I, X, P = data.arrays(models)
    K, N_INS = len(names), int(I.max()) + 1
    variant = np.array([n.endswith(("_verbose", "_concise")) for n in names])
    fit_models = np.flatnonzero(~variant)
    remap = -np.ones(K, int)
    remap[fit_models] = np.arange(len(fit_models))
    in_fit = ~variant[M]
    groups = [np.flatnonzero(M == k) for k in range(K)]
    print(f"{K} models ({variant.sum()} prompt variants), {len(P)} judgements, loaded in {time.time() - t0:.0f}s", flush=True)

    def all_scores(w):
        """Scores of every model under instruction weights w (per observation)."""
        b, _ = E.judge_slope(remap[M[in_fit]], P[in_fit], X[in_fit], w[in_fit])
        s = {"RAW": np.zeros(K), "ZG": np.zeros(K), "UNPADDED": np.zeros(K)}
        for k, g in enumerate(groups):
            s["RAW"][k] = E.raw(P[g], w[g])
            s["ZG"][k] = E.zero_gap(P[g], X[g], w[g])[0]
            s["UNPADDED"][k] = E.unpadded(P[g], X[g], b, w[g])
        return b, s

    ones = np.ones(len(P))
    b_hat, S = all_scores(ones)
    S["LC"] = np.array([float(lb[n]["length_controlled_winrate"]) for n in names])
    print(f"point fit done: b* = {b_hat:.3f} ({time.time() - t0:.0f}s)", flush=True)

    fam = []
    for f in data.FAMILIES:
        v, c = names.index(f + "_verbose"), names.index(f + "_concise")
        std = names.index(f) if f in names else None
        fam.append((f, v, c, std))

    def gaps(s):
        return np.array([s[v] - s[c] for _, v, c, _ in fam])

    # ---- bootstrap over instructions
    rng = np.random.default_rng(0)
    boot_b, boot_gap = [], {k: [] for k in ("RAW", "ZG", "UNPADDED")}
    boot_diff_raw, boot_diff_zg = [], []
    for r in range(B):
        cnt = np.bincount(rng.integers(0, N_INS, N_INS), minlength=N_INS).astype(float)
        w = cnt[I]
        b, s = all_scores(w)
        boot_b.append(b)
        g = {k: np.abs(gaps(s[k])).mean() for k in boot_gap}
        for k in boot_gap:
            boot_gap[k].append(g[k])
        boot_diff_raw.append(g["UNPADDED"] - g["RAW"])
        boot_diff_zg.append(g["UNPADDED"] - g["ZG"])
        if (r + 1) % 100 == 0:
            print(f"bootstrap {r + 1}/{B} ({time.time() - t0:.0f}s)", flush=True)

    # ---- H3 split-half reliability (odd vs even instruction ids), non-variant models
    half = {}
    for h in (0, 1):
        w = ((I % 2) == h).astype(float)
        half[h] = all_scores(w)[1]
    std_models = fit_models
    split = {k: r2(spearman(half[0][k][std_models], half[1][k][std_models])) for k in ("RAW", "ZG", "UNPADDED")}

    # ---- per-model slopes (descriptive)
    zg_slopes = np.array([E.zero_gap(P[g], X[g])[1] for g in groups])
    avg_len = np.array([float(lb[n]["avg_length"]) for n in names])

    g_point = {k: np.abs(gaps(S[k])).mean() for k in ("RAW", "LC", "ZG", "UNPADDED")}
    d_raw, d_zg = g_point["UNPADDED"] - g_point["RAW"], g_point["UNPADDED"] - g_point["ZG"]
    # leave one family out (point estimates of Unpadded - Raw and Unpadded - LC)
    lofo = {}
    for j, (f, *_ ) in enumerate(fam):
        keep = np.arange(len(fam)) != j
        a = {k: np.abs(gaps(S[k])[keep]).mean() for k in ("RAW", "LC", "UNPADDED")}
        lofo[f] = {"unpadded_minus_raw": r2(a["UNPADDED"] - a["RAW"]), "unpadded_minus_lc": r2(a["UNPADDED"] - a["LC"])}
    # robustness: slope with model AND instruction fixed effects (no bootstrap)
    b_2way = E.judge_slope_2way(remap[M[in_fit]], I[in_fit], P[in_fit], X[in_fit])
    print(f"two-way fixed effects: b = {b_2way:.3f} ({time.time() - t0:.0f}s)", flush=True)

    out = {
        "n_models": K, "n_variants": int(variant.sum()), "n_judgements": int(len(P)), "bootstrap": B,
        "H1": {"b_star": r2(b_hat), "b_star_ci": ci(boot_b),
               "odds_ratio_per_doubling": r2(np.exp(b_hat * np.log(2))),
               "odds_ratio_per_doubling_ci": [r2(np.exp(v * np.log(2))) for v in ci(boot_b)],
               "share_models_positive_slope": r2(np.mean(zg_slopes[~variant] > 0)),
               "median_model_slope": r2(np.median(zg_slopes[~variant])),
               "b_two_way_fe": r2(b_2way), "odds_ratio_per_doubling_two_way_fe": r2(np.exp(b_2way * np.log(2)))},
        "H2": {"families": [], "mean_abs_gap": {k: r2(np.abs(gaps(S[k])).mean()) for k in ("RAW", "LC", "ZG", "UNPADDED")},
               "mean_abs_gap_ci": {k: ci(boot_gap[k]) for k in boot_gap},
               # [point estimate, percentile CI low, high]; the bootstrap mean is biased for |gap| statistics
               "unpadded_minus_raw": [r2(d_raw), *ci(boot_diff_raw)],
               "unpadded_minus_zg": [r2(d_zg), *ci(boot_diff_zg)],
               "unpadded_minus_raw_basic_ci": basic_ci(d_raw, boot_diff_raw),
               "unpadded_minus_zg_basic_ci": basic_ci(d_zg, boot_diff_zg),
               "bootstrap_mean_diffs": {"unpadded_minus_raw": r2(np.mean(boot_diff_raw)), "unpadded_minus_zg": r2(np.mean(boot_diff_zg))},
               "mean_signed_gap": {k: r2(gaps(S[k]).mean()) for k in ("RAW", "LC", "ZG", "UNPADDED")},
               "leave_one_family_out": lofo},
        "H3": {"split_half_spearman": split, "n_models": int(len(std_models))},
        "descriptive": {
            "spearman_with_avg_length": {k: r2(spearman(S[k][std_models], avg_len[std_models])) for k in ("RAW", "LC", "ZG", "UNPADDED")},
            "spearman_between": {f"{a}-{b}": r2(spearman(S[a][std_models], S[b][std_models]))
                                 for a, b in (("RAW", "LC"), ("UNPADDED", "LC"), ("UNPADDED", "RAW"), ("ZG", "LC"))},
        },
        "scores": {n: {k: r2(S[k][i]) for k in ("RAW", "LC", "ZG", "UNPADDED")} | {"avg_length": avg_len[i], "variant": bool(variant[i]), "zg_slope": r2(zg_slopes[i])}
                   for i, n in enumerate(names)},
        "x_by_family": {},
    }
    for f, v, c, std in fam:
        row = {"family": f}
        for tag, k in (("verbose", v), ("concise", c), ("standard", std)):
            if k is None:
                continue
            row[tag] = {s: r2(S[s][k]) for s in ("RAW", "LC", "ZG", "UNPADDED")} | {"avg_length": avg_len[k]}
        row["gap"] = {s: r2(S[s][v] - S[s][c]) for s in ("RAW", "LC", "ZG", "UNPADDED")}
        out["H2"]["families"].append(row)
        out["x_by_family"][f] = {"verbose_median_x": r2(np.median(X[groups[v]])), "concise_median_x": r2(np.median(X[groups[c]]))}
    out["runtime_s"] = round(time.time() - t0, 1)
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    json.dump(out, open(os.path.join(ROOT, "results", "results.json"), "w"), indent=1)
    print("wrote results/results.json")


if __name__ == "__main__":
    main()

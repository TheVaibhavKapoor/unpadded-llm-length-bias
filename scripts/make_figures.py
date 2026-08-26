"""Make the paper's figures and markdown tables from results/results.json (and the cached annotations)."""
from __future__ import annotations

import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from unpadded import data  # noqa: E402
from unpadded import estimators as E  # noqa: E402

RES = os.path.join(ROOT, "results")
FIG = os.path.join(ROOT, "paper", "figures")
INK, VIOLET, LIME, GREY, CORAL = "#141026", "#6D4AFF", "#B6E33B", "#A3A0B5", "#FF6B6B"
COL = {"RAW": GREY, "LC": "#3D6FB6", "ZG": "#C9B8FF", "UNPADDED": VIOLET}
LAB = {"RAW": "Raw win rate", "LC": "Length-controlled (official)", "ZG": "Per-model zero-gap", "UNPADDED": "Unpadded (ours)"}
SHORT = {"alpaca-7b": "Alpaca-7B", "Mixtral-8x7B-Instruct-v0.1": "Mixtral-8x7B", "gpt-3.5-turbo-1106": "GPT-3.5 Turbo",
         "gpt4_0613": "GPT-4 (0613)", "claude-2.1": "Claude 2.1", "gpt4_1106_preview": "GPT-4 Turbo"}
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 150, "savefig.bbox": "tight"})


def main():
    R = json.load(open(os.path.join(RES, "results.json")))
    os.makedirs(FIG, exist_ok=True)

    # Fig 1: judge preference vs length ratio (non-variant models, binned), with the pooled fit
    _, models = data.load_all()
    names, M, I, X, P = data.arrays(models)
    variant = np.array([n.endswith(("_verbose", "_concise")) for n in names])
    keep = ~variant[M]
    remap = -np.ones(len(names), int)
    remap[~variant] = np.arange((~variant).sum())
    b, a = E.judge_slope(remap[M[keep]], P[keep], X[keep])
    # within-model view: how far each judgement sits above or below that model's own average preference
    xk, pk, mk = X[keep], P[keep], remap[M[keep]]
    dev = pk - (np.bincount(mk, pk) / np.bincount(mk))[mk]
    pred = E.sig(a[mk] + b * xk)
    pdev = pred - (np.bincount(mk, pred) / np.bincount(mk))[mk]
    edges = np.linspace(-1.5, 1.5, 13)
    xs, ys, fs, ns = [], [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        s = (xk >= lo) & (xk < hi)
        if s.sum() < 200:
            continue
        xs.append(xk[s].mean()); ys.append(100 * dev[s].mean()); fs.append(100 * pdev[s].mean()); ns.append(int(s.sum()))
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    ax.scatter(xs, ys, s=[12 + n / 400 for n in ns], color=VIOLET, alpha=0.85, zorder=3,
               label=f"observed, binned ({(~variant).sum()} models, {keep.sum():,} judgements)")
    ax.plot(xs, fs, color=INK, lw=2, label=f"one judge-level slope: odds ×{np.exp(b * np.log(2)):.2f} per doubling")
    ax.axhline(0, color=GREY, lw=0.8)
    ax.axvline(0, color=GREY, lw=0.8, ls="--")
    ticks = [0.25, 0.5, 1, 2, 4]
    ax.set_xticks(np.log(ticks), [f"{t:g}×" for t in ticks])
    ax.set_xlabel("model output length ÷ baseline output length (same instruction)")
    ax.set_ylabel("judge preference vs the\nmodel's own average (points)")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.savefig(os.path.join(FIG, "fig1_length_effect.png"))
    plt.close(fig)

    # Fig 2: verbosity gap per family
    fams = R["H2"]["families"]
    keys = ["RAW", "LC", "ZG", "UNPADDED"]
    fig, ax = plt.subplots(figsize=(7.6, 3.4))
    w = 0.8 / len(keys)
    for j, k in enumerate(keys):
        v = [f["gap"][k] for f in fams]
        ax.bar(np.arange(len(fams)) + j * w - 0.4 + w / 2, v, w, color=COL[k], label=LAB[k])
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xticks(range(len(fams)), [SHORT[f["family"]] for f in fams], fontsize=9)
    ax.set_ylabel("score(verbose) − score(concise)\n(points)")
    ax.legend(frameon=False, ncol=2, fontsize=8, loc="upper left")
    fig.savefig(os.path.join(FIG, "fig2_verbosity_gap.png"))
    plt.close(fig)

    # Fig 3: score vs average length across standard models
    S = R["scores"]
    std = [n for n, v in S.items() if not v["variant"]]
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.4), sharey=True)
    for ax, k in zip(axes, ("RAW", "UNPADDED")):
        L = [S[n]["avg_length"] for n in std]
        ax.scatter(L, [S[n][k] for n in std], s=8, color=COL[k] if k != "RAW" else "#6E6A85", alpha=0.7)
        ax.set_xscale("log")
        ax.set_title(f"{LAB[k]} · Spearman with length {R['descriptive']['spearman_with_avg_length'][k]:.2f}", fontsize=9)
        ax.set_xlabel("average output length (characters)")
    axes[0].set_ylabel("score (%)")
    fig.savefig(os.path.join(FIG, "fig3_score_vs_length.png"))
    plt.close(fig)

    # Tables
    H1, H2, H3 = R["H1"], R["H2"], R["H3"]
    L = ["## Table 1. H1: the judge's length preference\n",
         "| pooled slope b* [95% CI] | odds ratio per doubling [95% CI] | models with positive own slope | median own slope |", "|---|---|---|---|",
         f"| {H1['b_star']:.3f} [{H1['b_star_ci'][0]:.3f}, {H1['b_star_ci'][1]:.3f}] | {H1['odds_ratio_per_doubling']:.2f} "
         f"[{H1['odds_ratio_per_doubling_ci'][0]:.2f}, {H1['odds_ratio_per_doubling_ci'][1]:.2f}] | {100 * H1['share_models_positive_slope']:.1f}% | {H1['median_model_slope']:.2f} |",
         "\n## Table 2. H2: verbose and concise variants (score in %, gap = verbose − concise, points)\n",
         "| Family | avg length (concise / verbose) | Raw | LC | Zero-gap | Unpadded |", "|---|---|---|---|---|---|"]
    for f in fams:
        cell = lambda k: f"{f['concise'][k]:.1f} → {f['verbose'][k]:.1f} (**{f['gap'][k]:+.1f}**)"
        L.append(f"| {SHORT[f['family']]} | {f['concise']['avg_length']:.0f} / {f['verbose']['avg_length']:.0f} | " + " | ".join(cell(k) for k in keys) + " |")
    mg = H2["mean_abs_gap"]
    L.append(f"| **mean absolute gap** | | **{mg['RAW']:.1f}** | **{mg['LC']:.1f}** | **{mg['ZG']:.1f}** | **{mg['UNPADDED']:.1f}** |")
    rb, zb = H2["unpadded_minus_raw_basic_ci"], H2["unpadded_minus_zg_basic_ci"]
    L += ["\n| Comparison of mean absolute gap | point estimate | percentile 95% CI | basic 95% CI |", "|---|---|---|---|",
          f"| Unpadded − Raw | {H2['unpadded_minus_raw'][0]:+.2f} | [{H2['unpadded_minus_raw'][1]:+.2f}, {H2['unpadded_minus_raw'][2]:+.2f}] | [{rb[0]:+.2f}, {rb[1]:+.2f}] |",
          f"| Unpadded − Zero-gap | {H2['unpadded_minus_zg'][0]:+.2f} | [{H2['unpadded_minus_zg'][1]:+.2f}, {H2['unpadded_minus_zg'][2]:+.2f}] | [{zb[0]:+.2f}, {zb[1]:+.2f}] |",
          f"| Unpadded − LC (point only) | {mg['UNPADDED'] - mg['LC']:+.2f} | – | – |",
          "\n| Left-out family | Unpadded − Raw | Unpadded − LC |", "|---|---|---|"] + [
          f"| {SHORT[k]} | {v['unpadded_minus_raw']:+.2f} | {v['unpadded_minus_lc']:+.2f} |" for k, v in H2["leave_one_family_out"].items()] + [
          "\n| Mean *signed* gap | Raw | LC | Zero-gap | Unpadded |", "|---|---|---|---|---|",
          "| points | " + " | ".join(f"{H2['mean_signed_gap'][k]:+.1f}" for k in keys) + " |",
          "\n## Table 3. H3: split-half reliability (Spearman, odd vs even instructions, %d models)\n" % H3["n_models"],
          "| Raw | Zero-gap | Unpadded |", "|---|---|---|",
          f"| {H3['split_half_spearman']['RAW']:.3f} | {H3['split_half_spearman']['ZG']:.3f} | {H3['split_half_spearman']['UNPADDED']:.3f} |",
          "\n## Table 4. Descriptive: Spearman correlations across standard models\n",
          "| | Raw | LC | Zero-gap | Unpadded |", "|---|---|---|---|---|",
          "| with average length | " + " | ".join(f"{R['descriptive']['spearman_with_avg_length'][k]:.2f}" for k in keys) + " |"]
    L += ["\n| Pair | Spearman |", "|---|---|"] + [f"| {k} | {v:.3f} |" for k, v in R["descriptive"]["spearman_between"].items()]
    open(os.path.join(RES, "tables.md"), "w").write("\n".join(L) + "\n")
    print("wrote figures and results/tables.md")


if __name__ == "__main__":
    main()

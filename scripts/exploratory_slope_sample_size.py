"""EXPLORATORY (added after the paper): how many judgments does a user need to fit
their own judge's length slope?

Draws random subsets of the AlpacaEval 2.0 / GPT-4 Turbo judgments (n_models models x
n_items instructions, 200 draws each), fits the judge-level slope on each, and reports
the spread around the full-data slope (0.702). Writes results/exploratory_slope_sample_size.json.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from unpadded.data import load_all, arrays  # noqa: E402
from unpadded.estimators import judge_slope  # noqa: E402


def main():
    _, models = load_all()
    models = {k: v for k, v in models.items() if "verbose" not in k and "concise" not in k}
    names, M, I, X, P = arrays(models)
    full = judge_slope(M, P, X)[0]
    rng = np.random.default_rng(3)
    n_inst = int(I.max()) + 1
    out = {"full_slope": float(full), "cells": []}
    for n_models in (2, 5, 10):
        for n_items in (50, 100, 200, 400, 805):
            est = []
            for _ in range(200):
                ms = rng.choice(len(names), n_models, replace=False)
                its = rng.choice(n_inst, min(n_items, n_inst), replace=False)
                g = np.flatnonzero(np.isin(M, ms) & np.isin(I, its))
                remap = {m: i for i, m in enumerate(ms)}
                est.append(judge_slope(np.array([remap[m] for m in M[g]]), P[g], X[g], iters=60)[0])
            est = np.array(est)
            cell = {"n_models": n_models, "n_items": n_items, "median": float(np.median(est)),
                    "p5": float(np.percentile(est, 5)), "p95": float(np.percentile(est, 95)),
                    "within_0.2": float(np.mean(np.abs(est - full) < 0.2))}
            out["cells"].append(cell)
            print(cell, flush=True)
    (ROOT / "results" / "exploratory_slope_sample_size.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

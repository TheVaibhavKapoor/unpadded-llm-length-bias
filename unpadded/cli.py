"""unpadded: length-fair scores for your own LLM-judge evaluations.

    unpadded judge items.jsonl --model gpt-4.1 -o judgments.jsonl   # judge in both orders
    unpadded fit judgments.jsonl -o slope.json                      # how much YOUR judge pays for length
    unpadded score judgments.jsonl --slope slope.json               # raw vs length-controlled, with checks

Judgment records (from `unpadded judge`, or from your own pipeline):
    {"id": item, "model": name, "p": P(model beats baseline), "len_model": chars, "len_base": chars}
Optional fields used by the checks: "order_agree" (bool), "output_hash" (str).
"""
from __future__ import annotations

import argparse
import json
from collections import Counter

import numpy as np

from .api import JUDGE_SLOPES
from .estimators import judge_slope, raw, unpadded

DEFAULT_CLIP = float(np.log(4))   # bound |ln length ratio| at 4x (paper, section 5.6)


def load(path: str) -> list[dict]:
    return [json.loads(l) for l in open(path) if l.strip()]


def _arrays(rows):
    models = sorted({r["model"] for r in rows})
    mid = {m: i for i, m in enumerate(models)}
    m = np.array([mid[r["model"]] for r in rows])
    p = np.clip(np.array([float(r["p"]) for r in rows]), 0, 1)
    x = np.log(np.maximum([r["len_model"] for r in rows], 1) / np.maximum([r["len_base"] for r in rows], 1))
    return models, m, p, x


def fit(rows: list[dict], n_boot: int = 200, seed: int = 0) -> dict:
    """Judge-level length slope with an item-level bootstrap interval."""
    models, m, p, x = _arrays(rows)
    b, _ = judge_slope(m, p, x)
    items = sorted({r["id"] for r in rows})
    iid = {k: i for i, k in enumerate(items)}
    it = np.array([iid[r["id"]] for r in rows])
    rng = np.random.default_rng(seed)
    bs = [b]
    for _ in range(n_boot):
        w = np.bincount(rng.integers(0, len(items), len(items)), minlength=len(items))[it].astype(float)
        bs.append(judge_slope(m, p, x, w=w, iters=60)[0])
    lo, hi = np.percentile(bs, [2.5, 97.5])
    within = float(np.mean([np.std(x[m == k]) for k in range(len(models))]))
    return {"slope": float(b), "ci95": [float(lo), float(hi)],
            "odds_ratio_2x_longer": float(np.exp(b * np.log(2))),
            "n_judgments": len(rows), "n_items": len(items), "n_models": len(models),
            "within_model_sd_log_length": within,
            # Subsets of the AlpacaEval data scatter widely (scripts/exploratory_slope_sample_size.py):
            # 10 models x 400 items land within 0.2 of the full-data slope only 70% of the time.
            "reliable": bool(len(items) >= 400 and len(models) >= 10 and within >= 0.2)}


def score(rows: list[dict], slope: float, clip: float | None = DEFAULT_CLIP) -> list[dict]:
    models, m, p, x = _arrays(rows)
    xc = np.clip(x, -clip, clip) if clip else x
    hashes = [r.get("output_hash") for r in rows]
    out = []
    for k, name in enumerate(models):
        g = np.flatnonzero(m == k)
        r_raw, r_un = float(raw(p[g])), float(unpadded(p[g], xc[g], slope))
        ratio = float(np.exp(np.median(x[g])))
        flags = []
        if len(g) < 100:
            flags.append(f"only {len(g)} items: scores are noisy")
        if ratio < 0.5 and r_un - r_raw > 10:
            flags.append("much shorter than the baseline and gains a lot from the correction: "
                         "short answers can game length control (check them by hand)")
        hs = [hashes[i] for i in g if hashes[i]]
        if hs:
            top = Counter(hs).most_common(1)[0][1] / len(hs)
            if top > 0.2:
                flags.append(f"{top:.0%} of answers are identical: length control cannot see "
                             "constant or templated outputs (a null model ranked #1 in the paper)")
        agree = [rows[i]["order_agree"] for i in g if "order_agree" in rows[i]]
        if agree and np.mean(agree) < 0.7:
            flags.append(f"judge flips with answer order on {1 - np.mean(agree):.0%} of items")
        out.append({"model": name, "n": int(len(g)), "raw": round(r_raw, 1), "unpadded": round(r_un, 1),
                    "length_ratio": round(ratio, 2), "flags": flags})
    return sorted(out, key=lambda d: -d["unpadded"])


def main(argv=None):
    ap = argparse.ArgumentParser(prog="unpadded", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    j = sub.add_parser("judge", help="judge items in both orders with an OpenAI-compatible model")
    j.add_argument("items"); j.add_argument("--model", required=True)
    j.add_argument("--base-url"); j.add_argument("--no-logprobs", action="store_true")
    j.add_argument("-o", "--out", default="judgments.jsonl")
    f = sub.add_parser("fit", help="fit your judge's length slope")
    f.add_argument("judgments"); f.add_argument("-o", "--out")
    s = sub.add_parser("score", help="raw and length-controlled win rates")
    s.add_argument("judgments")
    s.add_argument("--slope", help="slope.json from `fit`, a number, or a known judge name")
    s.add_argument("--clip", type=float, default=DEFAULT_CLIP, help="bound on |ln length ratio|; 0 = off")
    s.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)

    if a.cmd == "judge":
        from .judge import ChatJudge, judge_file
        n = judge_file(ChatJudge(a.model, a.base_url, logprobs=not a.no_logprobs), a.items, a.out)
        print(f"wrote {n} judgments to {a.out}")
    elif a.cmd == "fit":
        r = fit(load(a.judgments))
        print(f"slope {r['slope']:.3f}  95% CI [{r['ci95'][0]:.3f}, {r['ci95'][1]:.3f}]  "
              f"(an answer twice as long gets {r['odds_ratio_2x_longer']:.2f}x the odds of winning)")
        if not r["reliable"]:
            print("warning: fewer than 10 models x 400 items, or little length variation within models. "
                  "In the AlpacaEval data, fits this small scattered widely (0.0 to 2.4 for 2 models x 50 items). "
                  "Prefer a published slope for a similar judge (e.g. --slope 0.702 for GPT-4 Turbo).")
        if a.out:
            json.dump(r, open(a.out, "w"), indent=2)
    else:
        rows = load(a.judgments)
        if a.slope is None:
            r = fit(rows, n_boot=0)
            if r["reliable"]:
                slope, src = r["slope"], "fitted on these judgments"
            else:
                slope = JUDGE_SLOPES["weighted_alpaca_eval_gpt4_turbo"]
                src = (f"published GPT-4 Turbo slope; too little data to trust the fit here "
                       f"({r['slope']:.2f}); pass --slope to override")
        elif a.slope in JUDGE_SLOPES:
            slope, src = JUDGE_SLOPES[a.slope], f"published slope for {a.slope}"
        elif a.slope.endswith(".json"):
            slope, src = json.load(open(a.slope))["slope"], a.slope
        else:
            slope, src = float(a.slope), "given"
        res = score(rows, slope, a.clip or None)
        if a.json:
            print(json.dumps({"slope": slope, "models": res}, indent=2))
            return
        print(f"length slope {slope:.3f} ({src}); clip {a.clip or 'off'}\n")
        print(f"{'model':32s} {'n':>5s} {'raw':>6s} {'unpadded':>9s} {'len ratio':>9s}")
        for d in res:
            print(f"{d['model'][:32]:32s} {d['n']:5d} {d['raw']:6.1f} {d['unpadded']:9.1f} {d['length_ratio']:9.2f}")
            for fl in d["flags"]:
                print(f"{'':34s}! {fl}")


if __name__ == "__main__":
    main()

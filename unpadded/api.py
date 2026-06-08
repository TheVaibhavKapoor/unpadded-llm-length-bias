"""Score a model with a published judge-level length slope.

    from unpadded.api import score_annotations
    score_annotations("results/my-model/weighted_alpaca_eval_gpt4_turbo/annotations.json")

The slope is fitted once per judge (paper, section 4.2) and then held fixed, so a new
model is scored from its own judgements alone.
"""
from __future__ import annotations

import json

import numpy as np

from .estimators import raw, unpadded

# judge -> length slope b* (log-odds per unit of ln length ratio), from results/results.json
JUDGE_SLOPES = {"weighted_alpaca_eval_gpt4_turbo": 0.702}


def score(p, model_len, base_len, judge: str = "weighted_alpaca_eval_gpt4_turbo",
          slope: float | None = None, clip: float | None = None) -> dict:
    """Raw and Unpadded win rates (%).

    p: judge probability that the model beats the baseline, per instruction.
    clip: optional bound on |ln(length ratio)|. The paper recommends a bound for models whose
          answers are far shorter or longer than the baseline (see section 5.6); default off,
          as in the pre-registered estimator.
    """
    p = np.asarray(p, float)
    x = np.log(np.maximum(np.asarray(model_len, float), 1) / np.maximum(np.asarray(base_len, float), 1))
    if clip is not None:
        x = np.clip(x, -clip, clip)
    b = JUDGE_SLOPES[judge] if slope is None else slope
    return {"raw": float(raw(p)), "unpadded": float(unpadded(p, x, b)), "median_length_ratio": float(np.exp(np.median(x))),
            "slope": b, "n": int(len(p))}


def score_annotations(path: str, **kw) -> dict:
    """Score an AlpacaEval annotations.json (baseline = output_1, model = output_2)."""
    ann = [a for a in json.load(open(path)) if a.get("preference") not in (None, "")]
    p = [min(1.0, max(0.0, float(a["preference"]) - 1)) for a in ann]
    return score(p, [len(a.get("output_2") or "") for a in ann], [len(a.get("output_1") or "") for a in ann], **kw)

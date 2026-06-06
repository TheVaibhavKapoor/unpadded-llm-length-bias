"""Download AlpacaEval 2.0 judge annotations and reduce them to lengths and preferences.

Source: tatsu-lab/alpaca_eval (Apache-2.0), pinned commit. Judge
`weighted_alpaca_eval_gpt4_turbo`, baseline `gpt4_1106_preview`, 805 instructions.
Only the numbers we need are cached (no output text), so the cache stays small.
"""
from __future__ import annotations

import csv
import io
import json
import os
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np

SOURCE_REPO = "tatsu-lab/alpaca_eval"
SOURCE_COMMIT = "cd543a149df89434d8a54582c0151c0b945c3d20"
JUDGE = "weighted_alpaca_eval_gpt4_turbo"
BASELINE = "gpt4_1106_preview"
RAW = f"https://raw.githubusercontent.com/{SOURCE_REPO}/{SOURCE_COMMIT}"
LEADERBOARD = f"src/alpaca_eval/leaderboards/data_AlpacaEval_2/{JUDGE}_leaderboard.csv"
FAMILIES = ("alpaca-7b", "Mixtral-8x7B-Instruct-v0.1", "gpt-3.5-turbo-1106", "gpt4_0613", "claude-2.1", "gpt4_1106_preview")
DEFAULT_CACHE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "cache")


def _get(path: str) -> bytes:
    with urllib.request.urlopen(f"{RAW}/{path}", timeout=120) as r:
        return r.read()


def leaderboard(cache_dir: str = DEFAULT_CACHE) -> list[dict]:
    os.makedirs(cache_dir, exist_ok=True)
    p = os.path.join(cache_dir, "leaderboard.csv")
    if not os.path.exists(p):
        open(p, "wb").write(_get(LEADERBOARD))
    rows = list(csv.DictReader(io.StringIO(open(p).read())))
    for r in rows:
        r["name"] = r.pop("") if "" in r else r.get("name")
    return rows


def _reduce(model: str, raw: bytes) -> dict:
    ann = json.loads(raw)
    out = {"instruction": [], "len_model": [], "len_base": [], "p": []}
    for a in ann:
        if a.get("generator_1") != BASELINE or a.get("preference") in (None, ""):
            continue
        try:
            pref = float(a["preference"])
        except (TypeError, ValueError):
            continue
        out["instruction"].append(a["instruction"])
        out["len_base"].append(len(a.get("output_1") or ""))
        out["len_model"].append(len(a.get("output_2") or ""))
        out["p"].append(min(1.0, max(0.0, pref - 1.0)))
    return out


def fetch_model(model: str, cache_dir: str = DEFAULT_CACHE) -> dict | None:
    """Reduced annotations of one model, or None if the model has no annotation file."""
    p = os.path.join(cache_dir, "models", f"{model}.json")
    if os.path.exists(p):
        d = json.load(open(p))
        return d or None
    os.makedirs(os.path.dirname(p), exist_ok=True)
    try:
        raw = _get(f"results/{urllib.request.quote(model)}/{JUDGE}/annotations.json")
        d = _reduce(model, raw)
    except urllib.error.HTTPError as e:
        if e.code != 404:
            raise
        d = {}
    json.dump(d, open(p, "w"))
    return d or None


def load_all(cache_dir: str = DEFAULT_CACHE, workers: int = 8):
    """Return (leaderboard rows, {model: reduced annotations}) for every model with annotations."""
    rows = leaderboard(cache_dir)
    names = [r["name"] for r in rows if r["name"] != BASELINE]
    with ThreadPoolExecutor(workers) as ex:
        got = dict(zip(names, ex.map(lambda n: fetch_model(n, cache_dir), names)))
    return rows, {k: v for k, v in got.items() if v}


def instruction_index(models: dict) -> dict[str, int]:
    """Stable id for every instruction text that appears in any model's annotations."""
    keys = sorted({s for d in models.values() for s in d["instruction"]})
    return {s: i for i, s in enumerate(keys)}


def arrays(models: dict):
    """Flatten into numpy arrays: model id, instruction id, x = ln(len ratio), p."""
    idx = instruction_index(models)
    names = sorted(models)
    M, I, X, P = [], [], [], []
    for k, n in enumerate(names):
        d = models[n]
        lm = np.maximum(np.array(d["len_model"], float), 1)
        lb = np.maximum(np.array(d["len_base"], float), 1)
        M.append(np.full(len(lm), k))
        I.append(np.array([idx[s] for s in d["instruction"]]))
        X.append(np.log(lm / lb))
        P.append(np.array(d["p"], float))
    return names, np.concatenate(M), np.concatenate(I), np.concatenate(X), np.concatenate(P)

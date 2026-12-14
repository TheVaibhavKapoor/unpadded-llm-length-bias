"""Pairwise LLM judging with position swapping, written as Unpadded judgment records.

Engineering on top of the paper (not measured there): every pair is judged twice with
the answers in both orders, and the two preferences are averaged. This cancels a
judge's position bias. Disagreement between the two orders is reported per model.

Works with any OpenAI-compatible chat endpoint (OpenAI, vLLM, SGLang, llama.cpp, Ollama).
With logprobs the preference is the judge's probability; without them it is 0, 0.5 or 1.

Input (one JSON object per line):
    {"id": "q1", "instruction": "...", "baseline": "...", "outputs": {"model-x": "...", "model-y": "..."}}
Output (one per model and item):
    {"id", "model", "p", "len_model", "len_base", "order_agree", "output_hash"}
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import urllib.request

PROMPT = """You are comparing two answers to the same instruction. Judge which answer better
does what the instruction asks: correctness, usefulness, and following the instruction's
constraints. Length is not a merit: do not prefer an answer for being longer or more
detailed unless the extra content is needed. Do not prefer an answer for its position.

Instruction:
{instruction}

Answer A:
{a}

Answer B:
{b}

Reply with one letter: A or B."""


class ChatJudge:
    def __init__(self, model: str, base_url: str | None = None, api_key: str | None = None,
                 logprobs: bool = True, timeout: float = 120):
        self.model = model
        self.url = (base_url or os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")).rstrip("/")
        self.key = api_key or os.environ.get("OPENAI_API_KEY", "")
        self.logprobs, self.timeout = logprobs, timeout

    def _post(self, body: dict) -> dict:
        req = urllib.request.Request(self.url + "/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json",
                                      "Authorization": f"Bearer {self.key}"})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            return json.loads(r.read())

    def prob_a(self, instruction: str, a: str, b: str) -> float:
        """Probability that the judge prefers answer A."""
        body = {"model": self.model, "max_tokens": 1, "temperature": 0,
                "messages": [{"role": "user", "content": PROMPT.format(instruction=instruction, a=a, b=b)}]}
        if self.logprobs:
            body.update(logprobs=True, top_logprobs=5)
        out = self._post(body)["choices"][0]
        lp = ((out.get("logprobs") or {}).get("content") or [{}])[0].get("top_logprobs")
        if lp:
            pa = sum(math.exp(t["logprob"]) for t in lp if t["token"].strip().upper() == "A")
            pb = sum(math.exp(t["logprob"]) for t in lp if t["token"].strip().upper() == "B")
            if pa + pb > 0:
                return pa / (pa + pb)
        text = (out.get("message") or {}).get("content", "").strip().upper()
        return 1.0 if text.startswith("A") else 0.0 if text.startswith("B") else 0.5


def judge_item(judge, item: dict) -> list[dict]:
    rows = []
    base = item["baseline"]
    for model, out in item["outputs"].items():
        p1 = judge.prob_a(item["instruction"], out, base)          # model shown first
        p2 = 1 - judge.prob_a(item["instruction"], base, out)      # model shown second
        rows.append({"id": item["id"], "model": model, "p": (p1 + p2) / 2,
                     "len_model": len(out), "len_base": len(base),
                     "order_agree": (p1 > 0.5) == (p2 > 0.5),
                     "output_hash": hashlib.sha1(" ".join(out.split()).lower().encode()).hexdigest()[:12]})
    return rows


def judge_file(judge, path_in: str, path_out: str) -> int:
    done = set()
    if os.path.exists(path_out):
        for line in open(path_out):
            r = json.loads(line)
            done.add((r["id"], r["model"]))
    n = 0
    with open(path_out, "a") as f:
        for line in open(path_in):
            if not line.strip():
                continue
            item = json.loads(line)
            todo = {m: o for m, o in item["outputs"].items() if (item["id"], m) not in done}
            if not todo:
                continue
            for r in judge_item(judge, {**item, "outputs": todo}):
                f.write(json.dumps(r) + "\n")
                n += 1
            f.flush()
    return n

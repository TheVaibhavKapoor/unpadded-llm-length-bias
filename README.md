<p align="center">
  <img src="assets/logo.svg" alt="Unpadded" width="600">
</p>

<p align="center">
  <b>LLM judges pay for length: double an answer and GPT-4 Turbo's odds of preferring it go up 1.6×.<br>Unpadded measures that once per judge and scores every model at equal length.</b>
</p>

<p align="center">
  <a href="paper/paper.pdf"><img alt="Paper" src="https://img.shields.io/badge/paper-PDF-6D4AFF"></a>
  <a href="https://colab.research.google.com/github/TheVaibhavKapoor/unpadded-llm-length-bias/blob/main/notebooks/unpadded_colab_demo.ipynb"><img alt="Open in Colab" src="https://colab.research.google.com/assets/colab-badge.svg"></a>
  <a href="paper/PREREGISTRATION.md"><img alt="Pre-registered" src="https://img.shields.io/badge/hypotheses-pre--registered-B6E33B"></a>
  <img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-141026">
  <img alt="Python" src="https://img.shields.io/badge/python-3.10%2B-3D6FB6">
  <img alt="Tests" src="https://img.shields.io/badge/tests-10%20passing-2EA043">
</p>

<p align="center">
  <a href="assets/unpadded-explainer.mp4"><img src="assets/unpadded-explainer.jpg" width="720" alt="Watch the narrated explainer"></a><br>
  <sub>▶ <a href="assets/unpadded-explainer.mp4">Watch the narrated explainer (90 s)</a> · <a href="assets/unpadded-teaser.mp4">31-second teaser</a></sub>
</p>

---

## Use it now: length-fair judging in your own evals

If you compare models, prompts or agent outputs with an LLM judge:

```bash
pip install "unpadded-llm-length-bias @ git+https://github.com/TheVaibhavKapoor/unpadded-llm-length-bias"
unpadded judge items.jsonl --model <judge> -o judgments.jsonl   # judged in both orders, any OpenAI-compatible API
unpadded fit judgments.jsonl -o slope.json                      # how much YOUR judge pays for length
unpadded score judgments.jsonl --slope slope.json               # raw vs length-controlled, with warnings
```

`score` warns about the exploits the paper found that length control misses: very short answers gaming the correction, and constant or templated output. Agents get a `fair-judge` skill (Claude Code) and [`AGENTS.md`](AGENTS.md) (Codex and others). [`setup/README.md`](setup/README.md) says which parts were measured (the slope method, and the data a fit needs) and which are engineering (judging in both orders, the prompt, the warning thresholds).

## The problem: verbosity and length bias

Leaderboards like AlpacaEval, MT-Bench and Arena-Hard use an LLM as the judge. LLM judges prefer longer answers, so a model can climb by padding. Whatever the judge rewards becomes a training target, so the bias pushes the whole field toward longer, more expensive answers.

This is problem **#3** in my series on 100 open problems in AI (#1 [Enough](https://github.com/TheVaibhavKapoor/enough-llm-overthinking): overthinking; #2 [Anchor](https://github.com/TheVaibhavKapoor/anchor-llm-underthinking): underthinking).

## What we found

We pre-registered three hypotheses ([pre-registration](paper/PREREGISTRATION.md)) and tested them on **174,667 public AlpacaEval 2.0 judgements** of **217 models** by GPT-4 Turbo. Six models were also run with "be verbose" and "be concise" prompts: the same model, a different instruction about length.

| | Raw win rate | Official length-controlled | **Unpadded** (one slope per judge) |
|---|---|---|---|
| Score change from verbose vs concise prompting (mean of 6 models) | 14.6 pts | 7.1 pts | **7.4 pts** |
| Split-half ranking reliability (205 models) | 0.989 | – | **0.987** |
| Correlation of score with answer length | 0.74 | 0.58 | 0.61 |

* ✅ **H1: the judge pays for length.** Within a model, an answer twice as long has **1.63×** the odds of winning [1.46, 1.82] (1.61× with instruction effects too). 97.6% of models have a positive slope estimate. This is an association: longer answers may also be better.
* ✅ **H2: one slope per judge halves the payoff from padding** (−7.1 pts vs raw, 95% CI about [−9, −5]), within 0.3 pts of the official per-model correction on average. That last comparison depends on GPT-4 Turbo's family.
* ✅ **H3: rankings stay reliable** (split-half Spearman 0.987).
* ⚠️ A per-model version scored lower still (4.9 pts); whether the 2.5-pt difference is real depends on the bootstrap interval used. We don't claim ours is more robust, only simpler to apply.
* 🔍 **Exploratory:** the judge rewards *being longer than the reference at all* (odds ×2.24) more than extra length.
* 🔍 **Exploratory:** equal-length corrections can be gamed *the other way*: 68-character answers score 3.7% raw but 36.5% under Unpadded and 77% per-model. Bound the correction.
* 🔍 **Exploratory:** length control can't see other exploits. A null model that returns the same crafted text every time ranks **#1** under both corrections.

Full details, with confidence intervals, are in the [paper](paper/paper.pdf) ([markdown](paper/paper.md)).

<p align="center"><img src="paper/figures/fig2_verbosity_gap.png" width="720" alt="Verbosity gap per model family"></p>

## Use it

Score any model from its AlpacaEval 2.0 annotations (`weighted_alpaca_eval_gpt4_turbo`), with the published judge slope:

```python
from unpadded.api import score_annotations

score_annotations("results/my-model/weighted_alpaca_eval_gpt4_turbo/annotations.json")
# {'raw': 18.3, 'unpadded': 20.4, 'median_length_ratio': 0.71, 'slope': 0.702, 'n': 805}

score_annotations(path, clip=1.39)   # bound the correction to 4x shorter/longer (recommended for outliers)
```

Or from your own judge data: `unpadded.estimators.judge_slope(model_ids, p, x)` fits the slope for any pairwise judge.

## Reproduce every number (CPU, ~6 minutes)

```bash
git clone https://github.com/TheVaibhavKapoor/unpadded-llm-length-bias
cd unpadded-llm-length-bias
pip install -r requirements.txt
python -m pytest -q tests                  # 10 tests
python scripts/run_experiments.py          # downloads ~35 MB of annotations, writes results/results.json
python scripts/make_figures.py             # paper/figures/*.png and results/tables.md
python scripts/exploratory_step.py         # the step-at-equal-length analysis (exploratory)
```

The [Colab notebook](notebooks/unpadded_colab_demo.ipynb) runs on a free CPU: it compares the three scores on real models, including the verbose/concise variants and the gamed submissions.

## Repository

```
unpadded/        data.py (download + reduce annotations), estimators.py, api.py
scripts/         run_experiments.py, make_figures.py, exploratory_step.py
paper/           paper.md / .pdf, PREREGISTRATION.md, figures/
literature/      review of 5 key papers on length bias
results/         results.json (every model's scores), tables.md, exploratory_step.json
notebooks/       Colab demo
video/           script and source for the explainer video
```

## Data

AlpacaEval 2.0 annotations from [tatsu-lab/alpaca_eval](https://github.com/tatsu-lab/alpaca_eval) (Apache-2.0), commit `cd543a1`. They are downloaded at run time; only lengths and preferences are cached. Please cite AlpacaEval and Length-Controlled AlpacaEval (Dubois et al., 2024) if you use them.

## Citation

```bibtex
@misc{kapoor2026unpadded,
  title  = {Unpadded: One Length Slope per Judge. A Pre-Registered Test of Length Correction for LLM-as-a-Judge Win Rates},
  author = {Kapoor, Vaibhav},
  year   = {2026},
  url    = {https://github.com/TheVaibhavKapoor/unpadded-llm-length-bias}
}
```

MIT licence. Part of a series working through 100 open problems in AI, one at a time.

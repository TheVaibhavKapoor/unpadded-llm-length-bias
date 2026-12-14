# Unpadded setup: length-fair LLM-judge evals

For anyone who compares models, prompts or agent outputs with an LLM judge.

| Tool | What it does |
|---|---|
| `unpadded judge items.jsonl --model M` | Pairwise judging against a baseline, through any OpenAI-compatible API (OpenAI, vLLM, Ollama, …). Each pair is judged in both orders and the preferences averaged. Uses logprobs when the API returns them. Resumes if interrupted. |
| `unpadded fit judgments.jsonl` | Fits your judge's length slope (one slope per judge, as in the paper), with an item-bootstrap CI and a reliability check. |
| `unpadded score judgments.jsonl` | Raw and length-controlled win rate per model, plus warnings (below). |
| `skills/fair-judge` | A Claude Code skill for agents that judge outputs: both orders, a length-blind rubric, length ratios in the report. |
| `judge_prompt.md` | The judge prompt, to use in your own pipeline. |

Bring your own judgments by writing one JSON object per line:
`{"id": "item", "model": "name", "p": 0.7, "len_model": 812, "len_base": 640}`
(`p` = probability the model beats the baseline; lengths in characters). Optional fields
`order_agree` and `output_hash` turn on two of the checks.

Warnings `score` prints:
* **fewer than 100 items**: the score is noisy;
* **much shorter than the baseline and gains more than 10 points from the correction**: short
  answers can game length control (68-character answers rose from 3.7% to 36.5% in the paper);
* **more than 20% identical answers**: length control cannot see constant output (a null model
  ranked #1 under both corrections in the paper);
* **the judge flips with answer order on more than 30% of items**.

```bash
pip install "unpadded-llm-length-bias @ git+https://github.com/TheVaibhavKapoor/unpadded-llm-length-bias"
mkdir -p .claude/skills && cp -r setup/claude-code/skills/fair-judge .claude/skills/   # Claude Code
```

For Codex and other agents, `AGENTS.md` at the repo root gives the same instructions.

## What is measured and what is not

| Part | Evidence |
|---|---|
| Judges pay for length; one slope per judge removes about half the verbosity payoff | Pre-registered H1–H3 on 174,667 AlpacaEval 2.0 judgments (GPT-4 Turbo judge). |
| `fit` reproduces the paper's slope | Yes: 0.702 on the same 165k judgments. |
| How much data a user's own fit needs | Exploratory: even 10 models × 400 items land within 0.2 of the full-data slope only 70% of the time. Hence the fallback to the published slope. |
| Clip at 4× and the short-answer warning | Exploratory finding in the paper (section 5.6). The 10-point threshold is a choice. |
| Identical-answer warning | Exploratory null-model finding in the paper. The 20% threshold is a choice. |
| Judging in both orders, the length-blind prompt, the skill | Not measured here. Position swapping is standard practice in the judge literature; the prompt wording is untested. |
| Slopes of judges other than GPT-4 Turbo | Not measured. Fit your own, or treat 0.702 as a rough reference. |

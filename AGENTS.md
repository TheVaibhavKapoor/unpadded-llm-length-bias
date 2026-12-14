# Agent guide: Unpadded (length bias in LLM judges)

This repo measures how much LLM judges reward length and ships tools for length-fair judging.
Use it when the user compares models, prompts or outputs with an LLM judge, or asks you to
pick the best of several answers. Read `setup/README.md` first.

## What to do
* **Judging a few outputs yourself:** follow `setup/claude-code/skills/fair-judge/SKILL.md`:
  judge both orders, use a rubric that excludes length, and report the length ratio with each verdict.
* **An eval run with many judgments:** `pip install -e .`, then `unpadded judge` (or convert
  the user's existing judgments to the JSONL format in `setup/README.md`), `unpadded fit`, `unpadded score`.
  Report raw and unpadded side by side, with every warning.

## Rules
* The slope 0.702 was measured for GPT-4 Turbo on AlpacaEval. Do not present it as measured for another judge.
* A length-controlled score is not a quality score. It cannot catch templated or constant outputs.
* Tests: `python -m pytest -q`.

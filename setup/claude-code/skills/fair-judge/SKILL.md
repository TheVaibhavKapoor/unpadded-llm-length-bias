---
name: fair-judge
description: Use when comparing two or more LLM outputs, prompts or models with an LLM (or yourself) as the judge, when picking a "best" answer among candidates, or when reading win rates from AlpacaEval, MT-Bench, Arena-Hard or a custom LLM-judge eval.
---

# Length-fair LLM judging

LLM judges prefer longer answers. On AlpacaEval 2.0, an answer twice as long had 1.63× the
odds of winning, and a "be verbose" prompt alone raised raw win rates by 14.6 points.

## When you judge a few outputs yourself
1. **Judge both orders.** Compare A vs B, then B vs A. If the verdict flips, call it a tie.
2. **Use a rubric that excludes length.** Ask "does it do what was asked, correctly, within the
   stated constraints?" Extra detail counts only if the task needs it.
3. **Report the length ratio** next to the verdict (e.g. "B wins; B is 2.3× longer"). When the
   winner is more than 1.5× longer, say whether the extra content was needed.
4. **Check for templated output.** If one candidate gives near-identical answers to different
   inputs, report that. Length correction cannot catch it.

## When there are many judgments (an eval run)
Use the `unpadded` CLI from this repo (`pip install -e .`):

```bash
unpadded judge items.jsonl --model <judge> -o judgments.jsonl   # both orders, any OpenAI-compatible API
unpadded fit judgments.jsonl -o slope.json                      # how much this judge pays for length
unpadded score judgments.jsonl --slope slope.json               # raw vs length-controlled, with warnings
```

* Report both columns, raw and unpadded, and pass on every `!` warning.
* A slope fitted on fewer than about 10 models × 400 items is noisy. The CLI then falls back to
  the published GPT-4 Turbo slope (0.702) and says so.
* Keep the default clip (4× length ratio). Without it, very short answers can game the correction.

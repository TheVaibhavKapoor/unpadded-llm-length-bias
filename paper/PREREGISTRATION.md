# Pre-registration: Unpadded

Written before any per-instruction annotation was analysed. What the author had already seen: the file format of one annotation file, and the official AlpacaEval 2.0 leaderboard (raw and length-controlled win rates, average lengths), including the rows for the `_verbose` and `_concise` prompt variants. Anything not listed here is reported as exploratory.

## Data
AlpacaEval 2.0 judge annotations, `tatsu-lab/alpaca_eval` at commit `cd543a1` (Apache-2.0): judge `weighted_alpaca_eval_gpt4_turbo`, 805 instructions, baseline `gpt4_1106_preview`. Every model listed in `weighted_alpaca_eval_gpt4_turbo_leaderboard.csv` that has an annotation file is included.

For model *m* and instruction *i*:
* *p* = `preference` − 1, in [0, 1]: the judge's probability that the model beats the baseline.
* *x* = ln(characters in model output / characters in baseline output). Lengths below 1 are set to 1.

**Prompt variants.** Six models were also run with a "be verbose" and a "be concise" system prompt: alpaca-7b, Mixtral-8x7B-Instruct-v0.1, gpt-3.5-turbo-1106, gpt4_0613, claude-2.1 and gpt4_1106_preview. These 12 variants, and the 5 standard models they come from, are the **gaming test set**. The variants are never used to fit anything.

## Scores compared
* **RAW**: mean *p*, the standard win rate.
* **LC**: the official length-controlled win rate from the leaderboard file (Dubois et al., 2024).
* **ZG** (per-model zero-gap, ablation): fit a fractional logistic regression *p* ~ *a* + *b x* separately for each model; score = σ(*a*), the predicted win rate at equal length.
* **UNPADDED** (ours): the judge's length preference is treated as a property of the *judge*, not of each model. One slope *b\** is fitted with a fractional logistic regression with a separate intercept per model, using all models except the 12 variants. Then for each model only the intercept is fitted, with *b\** fixed: score = σ(*a_m*).

All scores are reported in percent.

## Hypotheses
* **H1 (measurement).** The judge prefers longer outputs at fixed instruction and model: the pooled slope *b\** is above 0, with a 95% CI from a bootstrap over instructions. The effect is reported as the change in win odds when an output's length doubles.
* **H2 (main: gaming).** For each of the six families, the *verbosity gap* is score(verbose) − score(concise).
  * **H2a.** The mean absolute verbosity gap is smaller for UNPADDED than for RAW (paired bootstrap over instructions, 95% CI of the difference excludes 0).
  * **H2b.** The mean absolute verbosity gap for UNPADDED is no more than 2 points larger than for LC (point estimate; LC has no instruction-level data here, so no CI).
* **H3 (reliability).** Split-half reliability: split the instructions into odd and even, score every non-variant model on each half, and take the Spearman correlation of the two halves. UNPADDED's split-half Spearman is at least 0.95.

## Not planned in advance
Any other estimator, subset, transformation of length (for example tokens or tanh), or analysis of individual submissions (for example `NullModel`) is exploratory and will be labelled as such.

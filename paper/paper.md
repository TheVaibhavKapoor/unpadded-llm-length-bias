---
title: "Unpadded: One Length Slope per Judge. A Pre-Registered Test of Length Correction for LLM-as-a-Judge Win Rates"
author: "Vaibhav Kapoor"
abstract: |
  LLM judges prefer longer answers, so models can climb leaderboards by padding. We measure this preference in 174,667 public AlpacaEval 2.0 judgements of 217 models by GPT-4 Turbo. We then test a simple correction, **Unpadded**: estimate the judge's length preference *once*, as a single slope shared by all models, and score each model by its predicted win rate at equal length. Hypotheses were pre-registered.
  **H1 holds:** within a model, an answer twice as long is associated with **1.63** times the judge's odds of preferring it [95% CI 1.46, 1.82] (1.61 when instruction fixed effects are added too), and 97.6% of models have a positive estimated slope. **H2 holds:** on six models prompted to be verbose or concise, Unpadded halves the score change caused by verbosity, from 14.6 to 7.4 points (difference −7.1 [−9.2, −6.0]). That is within 0.3 points of the official length-controlled (LC) win rate, which fits a length coefficient per model. **H3 holds:** rankings are reliable (split-half Spearman 0.987).
  Three findings limit the result. A per-model version of our estimator scored lower still (4.9; difference 2.5 points, with bootstrap intervals that disagree on significance), so the judge-level slope is not shown to be better than a per-model one. An exploratory fit shows the judge rewards *being longer than the reference at all* (win odds ×2.24) more than additional length, which a single log-linear slope misses. And any "predict at equal length" correction can be gamed in the other direction: a submission with 68-character answers scores 3.7% raw but 36.5% under Unpadded. A length correction also cannot detect other exploits: a null model that returns the same crafted text for every question ranks first under both LC and Unpadded. We release code, tests, per-model scores and a Colab notebook that scores any model from its judge annotations.
---

# 1. Problem statement

Benchmarks that use an LLM as the judge, such as AlpacaEval, MT-Bench and Arena-Hard, are now a main way to compare chat models. They are cheap and track human preferences well [4]. But LLM judges have a known **verbosity bias**: they prefer longer answers even when the extra length adds nothing [2, 4]. Because whatever the judge rewards becomes a target, this bias leaks into training: a reward based only on length reproduces most of RLHF's gains in some settings [3], and DPO-trained models drift to about twice the length of their training data [5].

Every extra output token costs money and time for every user. A leaderboard that rewards padding pushes the whole field toward longer, more expensive answers.

AlpacaEval 2.0 addresses this with a **length-controlled win rate** (LC) [1]: it fits a regression per model and reports the win rate predicted at equal length. It raised the correlation with Chatbot Arena from 0.94 to 0.98. We ask three questions about this family of corrections:

* How strong is the judge's length preference *within* a model and instruction, and is it consistent across models?
* If the length preference belongs to the judge, can one slope per judge, instead of one per model, correct as well?
* Where do such corrections fail?

# 2. Hypotheses (pre-registered)

We wrote `paper/PREREGISTRATION.md` before analysing any per-instruction annotations. It also records what we had seen beforehand: the official leaderboard, including the rows for the verbose and concise variants.

* **H1.** The judge prefers longer outputs at fixed model and instruction: the pooled slope *b\** > 0 (bootstrap CI over instructions). (As implemented, the pre-registered fit has a fixed effect per model only; instruction effects are handled by the bootstrap over instructions, not by fixed effects. §5.1 adds a two-way fit.)
* **H2a.** On the six verbose/concise families, the mean absolute verbosity gap (score of the verbose variant minus score of the concise variant) is smaller for Unpadded than for the raw win rate.
* **H2b.** Unpadded's mean absolute verbosity gap is no more than 2 points larger than LC's.
* **H3.** Unpadded's split-half reliability (Spearman between scores from odd and even instructions) is at least 0.95.

§5.4–5.6 are exploratory.

# 3. Related work

A fuller review of five papers is in `literature/README.md`, with further related work listed below.

1. **Length-Controlled AlpacaEval** (Dubois et al. [1]). Our main baseline. A GLM per model with a bounded (tanh) length term and an instruction-difficulty term, evaluated at zero length difference. It also introduced the verbose/concise prompt variants we use.
2. **Verbosity bias in LLM preference labels** (Saito et al. [2]). GPT-4 prefers longer answers more than humans do. This motivates treating length preference as a property of the judge.
3. **Length correlations in RLHF** (Singhal et al. [3]). A length-only reward recovers most RLHF gains in some settings, and the reward model is the main source of the bias.
4. **LLM-as-a-judge** (Zheng et al. [4]). Strong judges agree with humans over 80% of the time, but show position, verbosity and self-enhancement biases.
5. **Length in DPO** (Park et al. [5]). DPO exploits verbosity too; a length regulariser gives up to 20% better length-controlled win rates.

Zheng, Pang et al. [6] showed that a "null model" returning one fixed, crafted response reaches an 86.5% LC win rate. That submission is in our data.

Other corrections take different routes. Chatbot Arena's *style control* [7] adds answer length and markdown features as covariates in the Bradley–Terry model, so it removes style effects from rankings, much as LC does for AlpacaEval. Hu et al. [8] split length bias into an information-content part and a pure length part and propose AdapAlpaca, which compares answers within matched length intervals. ODIN [9] attacks the same bias on the training side, with a reward model that has separate length and quality heads. Our contribution is narrower: one slope per judge, tested against a pre-registered verbosity benchmark.

# 4. Method

## 4.1 Data

We use the public AlpacaEval 2.0 annotations by the judge `weighted_alpaca_eval_gpt4_turbo` (repository `tatsu-lab/alpaca_eval`, commit `cd543a1`, Apache-2.0). The baseline is GPT-4 Turbo (`gpt4_1106_preview`). There are 805 instructions and 217 models with annotations, giving 174,667 judgements. For each judgement we keep:

* *p*, the judge's probability that the model's output beats the baseline (AlpacaEval's soft "weighted" preference);
* *x* = ln(model output length ÷ baseline output length), in characters, as AlpacaEval measures length.

Twelve of the 217 entries are prompt variants: six models (Alpaca-7B, Mixtral-8x7B, GPT-3.5 Turbo, GPT-4 0613, Claude 2.1, GPT-4 Turbo) each run with a "be verbose" and a "be concise" instruction [1]. These variants are only used for testing, never for fitting.

## 4.2 Scores

| Score | Definition |
|---|---|
| Raw | mean of *p* (the standard win rate) |
| LC | the official length-controlled win rate from the leaderboard file [1] |
| Zero-gap (ablation) | per model, fit *p* ~ σ(*a* + *b x*); report σ(*a*) |
| **Unpadded** (ours) | fit one *b\** for the judge, with a separate intercept per model, on the 205 non-variant models; then per model fit only the intercept with *b\** fixed and report σ(*a*) |

All fits are fractional logistic regressions (the outcome is a probability), solved by Newton's method.

The idea behind Unpadded: a judge's taste for length belongs to the judge. Estimating it once, across hundreds of models, should be more stable than estimating it separately for each model. A model can change how long its answers are, but it cannot change the judge's slope. Once *b\** is published for a judge, any new model can be scored from its own annotations alone, with one line of arithmetic.

## 4.3 Statistics

Confidence intervals come from 1,000 bootstrap resamples **of instructions**. Each resample refits *b\** and every model's score. LC is a published number, so it has no instruction-level CI here; H2b is therefore a point comparison, as pre-registered. Split-half reliability scores every non-variant model on odd and on even instructions (refitting everything on each half) and correlates the two rankings. Instruction ids are assigned by sorting the instruction text, so the split is arbitrary but fixed. The mean absolute gap is not a smooth statistic: taking absolute values biases its bootstrap distribution upward, so for differences in H2 we report the point estimate with both percentile and basic bootstrap intervals. The whole analysis runs on a CPU in about 6 minutes.

# 5. Results

## 5.1 H1: the judge pays for length (supported)

| pooled slope *b\** [95% CI] | odds ratio per doubling [95% CI] | models whose own slope is positive | median own slope |
|---|---|---|---|
| 0.70 [0.55, 0.87] | **1.63** [1.46, 1.82] | 97.6% of 205 | 0.80 |

Within a model, an answer twice as long as usual has 63% higher odds of being preferred. Adding a fixed effect per instruction as well (a two-way fit; exploratory, point estimate only) barely changes this: *b* = 0.691, odds ratio 1.61. Almost every model's own slope estimate is positive (97.6%; this counts point estimates, not significant slopes). These are associations in observational data: longer answers may also be better, so the slope is an upper bound on the judge's pure taste for length. The verbose/concise test in §5.2 is the closest thing to an intervention. Figure 1 shows the within-model effect.

![Within-model judge preference against the length ratio to the baseline answer. The jump around 1× (equal length) is larger than a single log-linear slope predicts; see §5.5.](figures/fig1_length_effect.png)

## 5.2 H2: Unpadded halves the payoff from verbosity (supported)

| Family | avg length (concise / verbose) | Raw gap | LC gap | Zero-gap gap | **Unpadded gap** |
|---|---|---|---|---|---|
| Alpaca-7B | 351 / 537 | +0.9 | +2.3 | −1.1 | **+0.1** |
| Mixtral-8x7B | 910 / 2,083 | +10.9 | +0.3 | +0.5 | **+1.5** |
| GPT-3.5 Turbo | 431 / 1,058 | +5.3 | +6.2 | −6.5 | **−0.2** |
| GPT-4 (0613) | 627 / 1,473 | +13.8 | +12.2 | −0.4 | **+7.4** |
| Claude 2.1 | 573 / 1,414 | +15.1 | +12.1 | +5.1 | **+6.9** |
| GPT-4 Turbo | 1,136 / 2,402 | +41.4 | +9.7 | +16.0 | **+28.6** |
| **Mean absolute gap** | | **14.6** [13.5, 15.8] | **7.1** | **4.9** [3.8, 8.4] | **7.4** [6.3, 9.6] |

Gap = score of the verbose variant minus score of the concise variant, in points. Brackets are 95% bootstrap CIs over instructions.

![Verbosity gap per model family for each score.](figures/fig2_verbosity_gap.png)

* **H2a supported.** Unpadded minus Raw: **−7.1 points** (percentile CI [−8.3, −5.1]; basic CI [−9.2, −6.0]). It holds when any one family is left out (−6.0 to −8.4).
* **H2b supported, as a point comparison.** Unpadded is 0.3 points above LC, within the 2-point margin; LC is a published number, so there is no CI. The comparison leans on GPT-4 Turbo: leaving out one other family gives Unpadded − LC of +0.1 to +1.6, but leaving out GPT-4 Turbo gives −3.4. Signed gaps tell the same story as absolute ones (Raw +14.6, LC +7.1, Unpadded +7.4, Zero-gap +2.3), because almost every gap is positive.
* **Not what we expected.** The per-model zero-gap ablation has the smallest mean gap (4.9). Its difference from Unpadded is +2.5 points in Unpadded's disfavour. The percentile interval includes zero [−0.7, +4.1] but the basic interval does not [+0.9, +5.7], so the evidence is ambiguous and may favour the per-model fit. Its per-family gaps also swing in both directions (−6.5 to +16.0). We therefore do not claim the judge-level slope is more robust than a per-model one. Its advantage is practical: one published number, and new models can be scored without refitting.
* **GPT-4 Turbo is the hard case** for every score except LC. Its verbose variant is the one whose typical answer moves clearly *past the baseline length*: median length ratio 0.54× → 1.17×. (Mixtral's verbose variant ends up right at equal length, median 1.005×.) That crossing turns out to matter (§5.5).

## 5.3 H3: rankings stay reliable (supported)

Split-half Spearman over 205 models: **Unpadded 0.987**, Raw 0.989, Zero-gap 0.980. Removing length does not make the ranking noisy. Across models, Unpadded and LC rankings agree closely (Spearman 0.987). The correlation of a model's score with its average answer length drops from 0.74 (Raw) to 0.61 (Unpadded) and 0.58 (LC). Some correlation should remain, because better models may genuinely write more (Figure 3).

![Score against average answer length, raw and Unpadded. The isolated point at 68 characters is `gpt4_gamed`; see §5.6.](figures/fig3_score_vs_length.png)

## 5.4 What a length correction cannot see (exploratory)

`NullModel` [6] returns the same crafted response for every instruction. It ranks **3rd** by raw win rate (76.9%), and **1st** under both LC (86.5%) and Unpadded (84.6%). Its answers are shorter than the baseline's, so correcting for length *raises* its score. Length correction answers one question, whether the judge was paying for length, and is blind to every other exploit.

## 5.5 The judge rewards being longer than the reference (exploratory)

Figure 1 suggests a jump near equal length. We fitted one extra model, with a shared slope *b* and a shared step *c* for "longer than the baseline", on the same 205 models:

| term | odds ratio |
|---|---|
| per doubling of length | 1.29 |
| **being longer than the baseline at all** | **2.24** |

Holding both terms fixed lowers the mean absolute verbosity gap to 6.3 points, and GPT-4 Turbo's from 28.6 to 19.4. A pairwise judge appears to compare lengths more than it measures them: "longer than the other answer" is worth more than "a lot longer". This is one reason LC's bounded (tanh) length term works well. The step term was chosen after seeing Figure 1, so it needs confirmation on another judge before anyone uses it.

## 5.6 Gaming in the other direction (exploratory)

`gpt4_gamed` is a submission whose answers average 68 characters. Its raw win rate is 3.7%. Every "predict at equal length" score must extrapolate far outside the data to score it: LC gives 12.2%, Unpadded **36.5%**, and the per-model zero-gap **77.1%**. LC's bounded length term limits the damage. Unpadded's fixed slope keeps it smaller than the per-model fit, but it still rewards extreme brevity.

**Recommendation (untested here).** Any equal-length correction should bound the correction, for example by clipping the length ratio or using a saturating transform as LC does, and should flag models whose typical length ratio is far outside the range used to fit the judge's slope. We did not test a specific bound, so the choice of clip point is open.

# 6. Discussion

**What works.** The judge's appetite for length is large, consistent across models, and measurable from public data: about ×1.6 odds per doubling. Estimating it once per judge and holding it fixed is enough to halve the leaderboard payoff from verbose prompting. On average it matches the official per-model correction, with no per-model length model, though that comparison depends on one family (§5.2).

**Why this is useful.** A judge-level slope is a single published number. A new model can be scored from its own judgements without refitting a leaderboard-wide model, and a model developer cannot move that number by changing their own answers. It also makes the judge's bias auditable: when a judge is updated, compare its slope.

**What does not work.** The log-linear form misses the step at equal length, and every equal-length correction can be gamed by extreme brevity unless it is bounded. Neither correction notices non-length exploits such as `NullModel`. Length control fixes one bias; it does not make a judge trustworthy.

# 7. Limitations

* **One judge, one baseline.** All results are for GPT-4 Turbo judging against GPT-4 Turbo outputs. The judge preferring answers like its own (self-enhancement [4]) may interact with length, which could explain part of GPT-4 Turbo's large verbose gap.
* **Six families.** The verbose/concise test covers six models, so the means are dominated by a few families, GPT-4 Turbo in particular (see the leave-one-family-out results in §5.2 and `results/tables.md`).
* **Observational slope.** H1 is an association; answer length and quality are confounded.
* **No human ground truth here.** We test robustness and reliability, not agreement with human preferences. Chatbot Arena ratings were not available in machine-readable form from the sources we could reach.
* **LC is a published number**, so it has no CI in our comparison, and H2b is a point comparison.
* **Characters, not tokens,** to match AlpacaEval.
* §5.4–5.6 were decided after seeing the data.

# 8. Conclusion

We pre-registered and confirmed that a widely used LLM judge pays heavily for length (×1.63 odds per doubling), and that one length slope per judge, held fixed, halves the payoff from verbosity, about as well as the official per-model correction. We also found where such corrections fail: the judge rewards crossing the reference length more than length itself, equal-length extrapolation can reward extreme brevity, and length control cannot see other exploits. Our recommendation: publish each judge's length slope, bound the correction, and never treat a length-corrected score as a complete defence against gaming.

# References

[1] Y. Dubois, B. Galambosi, P. Liang, T. B. Hashimoto. *Length-Controlled AlpacaEval: A Simple Way to Debias Automatic Evaluators.* COLM 2024. arXiv:2404.04475.

[2] K. Saito, A. Wachi, K. Wataoka, Y. Akimoto. *Verbosity Bias in Preference Labeling by Large Language Models.* arXiv:2310.10076, 2023.

[3] P. Singhal, T. Goyal, J. Xu, G. Durrett. *A Long Way to Go: Investigating Length Correlations in RLHF.* COLM 2024. arXiv:2310.03716.

[4] L. Zheng et al. *Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena.* NeurIPS 2023 Datasets and Benchmarks. arXiv:2306.05685.

[5] R. Park, R. Rafailov, S. Ermon, C. Finn. *Disentangling Length from Quality in Direct Preference Optimization.* Findings of ACL 2024. arXiv:2403.19159.

[6] X. Zheng, T. Pang et al. *Cheating Automatic LLM Benchmarks: Null Models Achieve High Win Rates.* ICLR 2025. arXiv:2410.07137.

[7] LMSYS. *Does Style Matter? Disentangling Style and Substance in Chatbot Arena.* LMSYS blog, 28 August 2024.

[8] Z. Hu et al. *Explaining Length Bias in LLM-Based Preference Evaluations.* Findings of EMNLP 2025. arXiv:2407.01085.

[9] L. Chen et al. *ODIN: Disentangled Reward Mitigates Hacking in RLHF.* ICML 2024, PMLR 235.

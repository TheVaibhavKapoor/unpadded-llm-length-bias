# Literature review: verbosity and length bias in LLM evaluation

**Our setup, in brief.** We use the public AlpacaEval 2.0 judge annotations: GPT-4 Turbo compares outputs of 217 models against a GPT-4 Turbo baseline on 805 instructions, and gives a soft preference for each pair. Six models were also run with "be verbose" and "be concise" prompts. We ask how strongly the judge rewards length, and whether a simpler correction, one length slope for the judge instead of one per model, removes the reward for padding.

Figures marked **(unverified)** come from secondary sources or could not be checked against the paper itself; arxiv.org could not be reached from the build environment, so papers were checked through search results.

---

## 1. Length-Controlled AlpacaEval: A Simple Way to Debias Automatic Evaluators

**Citation.** Yann Dubois, Balázs Galambosi, Percy Liang, Tatsunori B. Hashimoto. COLM 2024. arXiv:2404.04475. https://arxiv.org/abs/2404.04475

**Summary.** AlpacaEval's win rate rewards longer answers. The authors fit a generalised linear model that predicts the judge's preference from the model's identity, the length difference between the two outputs and an instruction-difficulty term, then report the win rate predicted at *zero* length difference. This "length-controlled" (LC) win rate became the official AlpacaEval 2.0 metric.

**Key findings.**
- Spearman correlation with Chatbot Arena rises from **0.94 to 0.98** with length control. The comparison uses the 38 models shared with Arena; the bootstrap p-value of the improvement is about **0.07**, so it is suggestive rather than conclusive.
- Length control reduces how much a model's score changes when it is prompted to be more or less verbose.

**Method.** One GLM per model, with the length difference passed through a bounded (tanh) transform, plus a shared instruction-difficulty term. The prediction is made with the length term set to zero.

**Limitations.** Each model gets its own length coefficient, so the correction can absorb real quality differences that correlate with length, and it can be noisy for a model with few or unusual outputs. It corrects only for length, not for other exploits.

**How it relates to our work.** LC is the main baseline. Our estimator keeps LC's "predict at equal length" idea but fixes the length slope once, at the judge level, and drops the per-model length coefficient. The `_verbose`/`_concise` variants we use for testing were created by these authors.

## 2. Verbosity Bias in Preference Labeling by Large Language Models

**Citation.** Keita Saito, Akifumi Wachi, Koki Wataoka, Youhei Akimoto. arXiv:2310.10076, 2023; NeurIPS 2023 Instruction Tuning workshop. https://arxiv.org/abs/2310.10076

**Summary.** When LLMs are used to label preferences (for RLAIF or evaluation), they favour longer answers even when quality is similar. The authors compare LLM and human labels and propose a metric for verbosity bias based on accuracy parity.

**Key findings.**
- In their setting GPT-4 prefers longer answers **more than humans do**.
- The bias is visible in creative-writing tasks, with a gap between LLM and human preferences.
- Exact bias values per model are reported in the paper; the figures we saw quoted (GPT-4 0.328, GPT-3.5 0.428 on HH-RLHF) are **(unverified)**.

**Limitations.** Small task set; the metric needs human labels.

**How it relates to our work.** It motivates treating length preference as a property of the *judge*. We measure that property directly from a large public set of judge decisions.

## 3. A Long Way to Go: Investigating Length Correlations in RLHF

**Citation.** Prasann Singhal, Tanya Goyal, Jiacheng Xu, Greg Durrett. arXiv:2310.03716, 2023; COLM 2024. https://arxiv.org/abs/2310.03716

**Summary.** RLHF makes outputs longer, and much of its measured improvement is length. A reward that only counts length reproduces most of RLHF's gains over the SFT model.

**Key findings.**
- In one setting, PPO with a length-only reward gets a **56%** win rate, against **58%** for standard PPO.
- In two settings, PPO's gains disappear when comparisons are restricted to outputs of similar length.
- The main source is the reward model, which picks up length biases from the preference data; several interventions help only partly.

**Limitations.** Three helpfulness settings (WebGPT, Stack, RLCD) with 7B-scale models.

**How it relates to our work.** It shows why length bias in a *judge* matters for training as well as for leaderboards: whatever the judge rewards, optimisation will find. Our gaming test, where a model is told to be verbose, is a cheap stand-in for that optimisation pressure.

## 4. Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena

**Citation.** Lianmin Zheng, Wei-Lin Chiang, Ying Sheng, et al. arXiv:2306.05685, 2023; NeurIPS 2023 Datasets and Benchmarks. https://arxiv.org/abs/2306.05685

**Summary.** It introduced MT-Bench and Chatbot Arena and showed that strong LLM judges such as GPT-4 agree with human preferences over 80% of the time, about as often as humans agree with each other. It also catalogued judge biases: position bias, **verbosity bias**, self-enhancement bias and limited reasoning.

**Key findings.**
- GPT-4 judges reach **over 80% agreement** with both expert and crowd human preferences.
- Verbosity bias was tested with a "repetitive list" attack that makes answers longer without adding information. The exact failure rates per judge are reported in the paper and are **(unverified)** here.

**Limitations.** The bias tests are small and hand-built; judges and models have changed a lot since.

**How it relates to our work.** It established the LLM-as-a-judge paradigm that AlpacaEval relies on, and named verbosity bias as one of its main risks. We quantify that bias at scale for one widely used judge.

## 5. Disentangling Length from Quality in Direct Preference Optimization

**Citation.** Ryan Park, Rafael Rafailov, Stefano Ermon, Chelsea Finn. arXiv:2403.19159, 2024; Findings of ACL 2024. https://arxiv.org/abs/2403.19159

**Summary.** DPO, which skips the explicit reward model, still exploits verbosity. The authors link this to out-of-distribution bootstrapping and propose a length regulariser for the DPO loss.

**Key findings.**
- Unregularised DPO produces answers about **twice as long** as the preference data, well outside its length distribution.
- With the regulariser, win rates **controlled for length** improve by up to **20%** on summarisation and dialogue.

**Limitations.** A training-side fix; it does not change how models are *evaluated*.

**How it relates to our work.** It shows that "win rate controlled for length" is the quantity the field already cares about. We study how to estimate it robustly from judge decisions.

---

## Other related work (briefly)

- **Zheng, Pang et al., "Cheating Automatic LLM Benchmarks: Null Models Achieve High Win Rates"** (arXiv:2410.07137; ICLR 2025). A model that always returns the same crafted response reached an **86.5% LC win rate** on AlpacaEval 2.0. That submission (`NullModel`) is in our data, and is a reminder that length is not the only exploit.
- **Chatbot Arena style control** (LMSYS blog, 28 Aug 2024). Adds length and markdown features as covariates in the Bradley–Terry model: the Arena counterpart of LC.
- **Hu et al., "Explaining Length Bias in LLM-Based Preference Evaluations"** (arXiv:2407.01085; Findings of EMNLP 2025). Separates desirable information content from pure length, and proposes AdapAlpaca, which compares answers within matched length intervals.
- **ODIN** (Chen et al., ICML 2024). A reward model with separate length and quality heads, which removes length bias on the training side.
- **Our earlier projects, Enough and Anchor** (github.com/TheVaibhavKapoor), on overthinking and underthinking in reasoning models: the token-cost side of the same "longer is not better" theme.

## Gap we address

1. **Length preference as a judge property.** LC fits a length coefficient for every model. We test whether one slope per judge, estimated across 200+ models, corrects as well, and whether it is harder to game.
2. **A causal check on public data.** Most analyses correlate length with preference across different answers. The `_verbose`/`_concise` variants of six models give a controlled manipulation: same model, a different instruction about length.
3. **Uncertainty.** We report instruction-level bootstrap CIs for the bias and for gaming robustness, and split-half reliability for rankings.

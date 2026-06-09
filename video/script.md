# Unpadded: explainer video script

Narrated, about 90 seconds, 1920×1080. Order: problem → context → idea → results → takeaway.
Every number on screen and in the voiceover comes from `results/results.json`, `results/tables.md` or the public AlpacaEval leaderboard. The two answer cards in scene 1 and the three bars in scene 3 are illustrations and are labelled as such.
Voice: [Kokoro-82M](https://github.com/hexgrad/kokoro) (Apache-2.0), voice "am_michael", run offline with kokoro-onnx. Music: synthesized, A minor, 120 BPM, ducked under the voice.

## 1. Problem
**On screen:** an illustrated judge picking the longer of two answers. Then Claude 2.1 on AlpacaEval 2.0: 9.2% win rate when told to be concise (573 characters), 24.4% when told to be verbose (1,414 characters).

> AI models are now judged by other AI models. And those judges have a weakness: they like long answers.
> Same model, same questions. Told to be verbose, Claude two point one's win rate jumps from nine percent to twenty-four.
> Same model. The answers just got longer.

## 2. Context
**On screen:** 174,667 judgements, 217 models, 805 questions. Then the within-model length effect (binned as in paper Figure 1), "×1.63 odds per doubling (95% CI 1.46–1.82)" and "97.6% of models".

> We measured this in a hundred and seventy-five thousand public judgements of two hundred and seventeen models.
> Double an answer's length, and the judge's odds of preferring it go up one point six times.
> Ninety-eight percent of models show the same pull.

## 3. Idea
**On screen:** "The taste for length belongs to the judge, not to the model", with the pre-registration badge. Then an illustration of answers scored at the reference length, and the logo.

> Our idea, written down before we looked: the taste for length belongs to the judge, not to the model.
> So measure it once per judge. Then score every model as if its answers were the same length as the reference.
> We call it Unpadded.

## 4. Results
**On screen:** mean verbosity gap over six models: raw 14.6, official length-controlled 7.1, Unpadded 7.4 points. Then two caveats: `gpt4_gamed` (68-character answers) raw 3.7% → Unpadded 36.5%, and `NullModel` ranked #1 under both length corrections.

> It works. The payoff from padding falls by half, from fifteen points to seven. That's as good as the official correction.
> But it's not a complete fix. Answers just sixty-eight characters long jump from four percent to thirty-six.
> And a null model, which gives the same answer every time, still ranks first.

## 5. Takeaway and outro
> So bound the correction, and never treat length control as a full defence.
> Unpadded. One length slope per judge. Paper, code and Colab are open source.

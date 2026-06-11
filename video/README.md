# Videos

| File | What it is |
|---|---|
| `../assets/unpadded-explainer.mp4` | 90-second narrated explainer: problem → context → idea → results → takeaway |
| `../assets/unpadded-teaser.mp4` | 31-second teaser, music only, cut from the same scenes |

## How it is made
* `script.md`: the script, scene by scene, with on-screen content and voiceover.
* `narrate.py`: synthesizes each line with [Kokoro-82M](https://github.com/hexgrad/kokoro) (via [kokoro-onnx](https://github.com/thewh1teagle/kokoro-onnx); Piper also supported) and turns the line timings into `timeline.json`.
* `narrated.html`: every scene, drawn as a pure function of time and synced to the voice cues.
* `render_narrated.js`: renders 30 fps frames with Playwright.
* `mix_narrated.py`: synthesizes the music bed (A minor, 120 BPM) and ducks it under the voice.
* `teaser.js` + `teaser.sh`: cut a music-only teaser from the same scenes, without subtitles (the [/brag](https://github.com/latent-spaces/brag) approach: one HTML source, deterministic frames, ffmpeg).

```bash
python narrate.py KOKORO_DIR WORK am_michael      # voice.wav + timeline.json (KOKORO_DIR holds kokoro-v1.0.onnx, voices-v1.0.bin)
node render_narrated.js WORK                     # frames
python mix_narrated.py WORK                      # mix.wav
ffmpeg -framerate 30 -i WORK/frames/f%05d.png -i WORK/mix.wav -c:v libx264 -pix_fmt yuv420p -c:a aac -shortest explainer.mp4
bash teaser.sh WORK                              # teaser.mp4
```

Every number on screen comes from `results/results.json` or the public AlpacaEval leaderboard. The answer cards in scene 1 and the bars in scene 3 are illustrations and are labelled as such.

"""Synthesize the voiceover line by line and derive the video timeline from it.

Usage: python narrate.py MODEL OUT_DIR [VOICE]
  MODEL is either a Kokoro model directory (holding kokoro-v1.0.onnx and voices-v1.0.bin,
  default voice "af_heart") or a Piper .onnx voice file.
Writes OUT_DIR/voice.wav (48 kHz mono) and OUT_DIR/timeline.json.
Scene boundaries are snapped up to the music's beat grid (0.5 s at 120 BPM).
"""
import json
import math
import os
import subprocess
import sys
import wave

import numpy as np

SR = 48000
BEAT = 0.5
GAP = 0.35        # pause between lines
LEAD = 0.6        # silence at the start of each scene
TAIL = 0.8        # hold after the last line of a scene

# (scene id, [(spoken text, subtitle text)])
SCENES = [
    ("problem", [
        ("AI models are now judged by other AI models. And those judges have a weakness: they like long answers.",
         "AI models are now judged by other AI models. And those judges have a weakness: they like long answers."),
        ("Same model, same questions. Told to be verbose, Claude two point one's win rate jumps from nine percent to twenty-four.",
         "Same model, same questions. Told to be verbose, Claude 2.1's win rate jumps from 9% to 24%."),
        ("Same model. The answers just got longer.",
         "Same model. The answers just got longer."),
    ]),
    ("context", [
        ("We measured this in a hundred and seventy-five thousand public judgements of two hundred and seventeen models.",
         "We measured this in 175,000 public judgements of 217 models."),
        ("Double an answer's length, and the judge's odds of preferring it go up one point six times.",
         "Double an answer's length, and the judge's odds of preferring it go up 1.6×."),
        ("Ninety-eight percent of models show the same pull.",
         "98% of models show the same pull."),
    ]),
    ("solution", [
        ("Our idea, written down before we looked: the taste for length belongs to the judge, not to the model.",
         "Our idea, written down before we looked: the taste for length belongs to the judge, not to the model."),
        ("So measure it once per judge. Then score every model as if its answers were the same length as the reference.",
         "So measure it once per judge. Then score every model as if its answers were the same length as the reference."),
        ("We call it Unpadded.",
         "We call it Unpadded."),
    ]),
    ("results", [
        ("It works. The payoff from padding falls by half, from fifteen points to seven. That's as good as the official correction.",
         "It works. The payoff from padding falls by half, from 15 points to 7. That's as good as the official correction."),
        ("But it's not a complete fix. Answers just sixty-eight characters long jump from four percent to thirty-six.",
         "But it's not a complete fix. Answers just 68 characters long jump from 4% to 36%."),
        ("And a null model, which gives the same answer every time, still ranks first.",
         "And a null model, which gives the same answer every time, still ranks first."),
    ]),
    ("outro", [
        ("So bound the correction, and never treat length control as a full defence.",
         "So bound the correction, and never treat length control as a full defence."),
        ("Unpadded. One length slope per judge. Paper, code and Colab are open source.",
         "Unpadded. One length slope per judge. Paper, code and Colab are open source."),
    ]),
]


_KOKORO = None


def synth(model, text, path, voice=None):
    global _KOKORO
    if os.path.isdir(model):  # Kokoro (Apache-2.0): natural prosody
        if _KOKORO is None:
            from kokoro_onnx import Kokoro
            _KOKORO = Kokoro(os.path.join(model, "kokoro-v1.0.onnx"), os.path.join(model, "voices-v1.0.bin"))
        x, sr = _KOKORO.create(text, voice=voice or "af_heart", speed=1.0, lang="en-us")
        x = np.asarray(x, dtype=float)
    else:  # Piper
        subprocess.run([sys.executable, "-m", "piper", "-m", model, "-f", path, "--length-scale", "1.02"],
                       input=text.encode(), check=True, capture_output=True)
        with wave.open(path) as w:
            sr, n = w.getframerate(), w.getnframes()
            x = np.frombuffer(w.readframes(n), dtype="<i2").astype(float) / 32768
    # resample to 48 kHz (linear interpolation is fine for speech at this ratio)
    t_new = np.arange(int(len(x) * SR / sr)) / SR
    y = np.interp(t_new, np.arange(len(x)) / sr, x)
    # trim leading/trailing silence
    idx = np.flatnonzero(np.abs(y) > 0.01)
    return y[max(0, idx[0] - 480): idx[-1] + 2400] if len(idx) else y


def main():
    model, out = sys.argv[1], sys.argv[2]
    voice = sys.argv[3] if len(sys.argv) > 3 else None
    pieces, scenes, subs = [], [], []
    t = 0.0
    for sid, lines in SCENES:
        start = t
        t += LEAD
        cues = []
        for k, (spoken, shown) in enumerate(lines):
            y = synth(model, spoken, f"{out}/line-{sid}-{k}.wav", voice)
            cues.append(round(t, 3))
            pieces.append((t, y))
            subs.append({"t0": round(t, 3), "t1": round(t + len(y) / SR, 3), "text": shown})
            t += len(y) / SR + GAP
        t += TAIL - GAP
        end = math.ceil(t / BEAT) * BEAT
        scenes.append({"id": sid, "start": start, "end": end, "cues": cues})
        t = end
    total = t + 0.5
    voice = np.zeros(int(total * SR))
    for t0, y in pieces:
        i = int(t0 * SR)
        voice[i:i + len(y)] += y
    voice /= max(1e-9, np.abs(voice).max()) / 0.9
    with wave.open(f"{out}/voice.wav", "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR)
        w.writeframes((voice * 32767).astype("<i2").tobytes())
    json.dump({"duration": total, "scenes": scenes, "subs": subs}, open(f"{out}/timeline.json", "w"), indent=1)
    print(f"voice: {total:.1f} s, scenes: " + ", ".join(f"{s['id']} {s['start']:.1f}-{s['end']:.1f}" for s in scenes))


if __name__ == "__main__":
    main()

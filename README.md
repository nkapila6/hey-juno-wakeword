---
license: cc-by-nc-sa-4.0
library_name: openwakeword
tags:
- wake-word
- openwakeword
- keyword-spotting
- audio
- reachy-mini
---

# hey juno

An [openWakeWord](https://github.com/dscripka/openWakeWord) model for the phrase "hey Juno". Built in an evening for Juno, a Reachy Mini robot that MCs AI Tinkerers Dubai, so it can react the instant someone calls it instead of waiting on a cloud transcript.

It's a small classifier (0.86 MB) on top of openWakeWord's frozen audio features. On a Reachy Mini's Raspberry Pi CM4, the whole pipeline uses about a third of one core and fires roughly 100 ms after the phrase ends.

## Use it

```python
from openwakeword.model import Model

model = Model(wakeword_models=["hey_juno.onnx"], inference_framework="onnx")
scores = []
for frame in mic_frames:  # 1280 samples (80 ms) of 16 kHz mono int16
    scores.append(model.predict(frame)["hey_juno"])
    if len(scores) >= 2 and min(scores[-2:]) > 0.9:  # two frames in a row cuts false alarms a lot
        print("hey juno!")
```

On Linux ARM with Python 3.12, `tflite-runtime` has no wheel, so install with `pip install --no-deps openwakeword==0.6.0 onnxruntime scipy scikit-learn tqdm requests`.

## How good is it

Measured on voices it never trained on (35 held-out TTS voices, augmented with noise and reverb, scored in streaming), with false alarms counted on openWakeWord's 10.7 hour validation set of ordinary audio:

| setting | catches "hey Juno" | false alarms |
|---|---|---|
| > 0.5, 1 frame | 92% | 8.0 / hour |
| > 0.5, 2 frames | 81% | 1.9 / hour |
| **> 0.9, 2 frames** | **75%** | **0.75 / hour** |
| > 0.9, 3 frames | 65% | 0.19 / hour |

It never fired on near misses like "hey Jude", "do you know", "June" or "hey Siri" in testing.

Honest caveats: every training positive is synthetic speech, so real accents and real rooms will do worse than these numbers. Juno uses it only for an instant reaction and still confirms "Juno" with a cloud transcript, so a miss just means a slower answer. Add your own recordings (`rec.py`) and retrain if you need it to be dependable.

## How it was made

1. `gen.py` asks OpenRouter's TTS models for "hey Juno" and 23 near-miss phrases across about 350 English-capable voices from 14 model families (ElevenLabs, Kokoro, Deepgram Aura, MiniMax, Gemini TTS, MAI Voice, AssemblyAI, Seed TTS and others). That gave 977 positives and 979 near misses. `manifest.csv` lists which model and voice made each clip.
2. `train.py` augments each clip (speed, synthetic reverb, mic colouring, babble or noise at 0 to 25 dB SNR), embeds everything with openWakeWord's feature extractor, and trains a 2-layer MLP (128 units, LayerNorm, dropout) on MPS. Negatives are the near misses, pure background, and about 230 hours of openWakeWord's precomputed ACAV100M features, weighted harder as training goes on. Positives are placed so the phrase ends 40 to 500 ms before the window edge, which is what makes the multi-frame rule work.
3. `verify.py` runs the exported model through openWakeWord's own streaming API.

The full run, from TTS to exported model, takes about 4 minutes on an M5 Pro once the clips exist.

To retrain, put the clips in `clips/` and the features in `data/`: `validation_set_features.npy`, and as much of `openwakeword_features_ACAV100M_2000_hrs_16bit.npy` as you like (the first 2 GB is enough), both from [davidscripka/openwakeword_features](https://huggingface.co/datasets/davidscripka/openwakeword_features).

## License

The model is CC BY-NC-SA 4.0, the same as openWakeWord's own pretrained models, because it trains on the ACAV100M features. The scripts are Apache 2.0.

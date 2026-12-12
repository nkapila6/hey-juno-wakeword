# saves each thing you say to /tmp/juno_rec/<kind>/ so it can train the wake word
# usage: uv run python /tmp/rec.py pos   (say "hey Juno" ~25 times, varied)
#        uv run python /tmp/rec.py neg   (just chat normally, near-misses welcome)
import os, sys, time
import numpy as np
from juno import config
from juno.audio import Audio
from juno.vad import Vad
kind = sys.argv[1] if len(sys.argv) > 1 else "pos"
out = f"/tmp/juno_rec/{kind}"; os.makedirs(out, exist_ok=True)
audio = Audio(); audio.start()
vad = Vad(audio.in_rate, config.VAD_THRESHOLD, end_s=0.5)
n = len(os.listdir(out))
def on_frame(frame):
    global n
    clip = vad.feed(frame)
    if clip:
        x = np.frombuffer(clip, np.int16)
        if audio.in_rate != 16000:
            x = np.interp(np.arange(0, len(x) * 16000 / audio.in_rate) * audio.in_rate / 16000, np.arange(len(x)), x).astype(np.int16)
        np.save(f"{out}/me__{kind}__{n}.npy", x); n += 1
        print(f"saved #{n}  {len(x)/16000:.1f}s", flush=True)
print(f"recording {kind} clips, Ctrl+C to stop", flush=True)
audio.listen(on_frame)
try:
    while True: time.sleep(1)
except KeyboardInterrupt:
    os._exit(0)

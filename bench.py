import time, os, glob, numpy as np, openwakeword
from openwakeword.utils import download_models
download_models(["hey_jarvis"])  # base models (melspectrogram + embedding) come with any model
from openwakeword.model import Model
d = os.path.join(os.path.dirname(openwakeword.__file__), "resources", "models")
for f in sorted(glob.glob(d + "/*.onnx")): print(f"{os.path.basename(f):40s} {os.path.getsize(f)/1e6:.2f} MB")
m = Model(wakeword_models=["hey_jarvis"], inference_framework="onnx")
frame = (np.random.randn(1280) * 300).astype(np.int16)  # 80 ms at 16 kHz, what oww eats per call
for _ in range(20): m.predict(frame)
t = time.perf_counter(); n = 200
for _ in range(n): m.predict(frame)
ms = (time.perf_counter() - t) / n * 1000
print(f"per 80 ms frame: {ms:.1f} ms  -> {ms/80*100:.0f}% of one core")

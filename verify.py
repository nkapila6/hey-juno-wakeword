import glob, os, random, numpy as np
from openwakeword.model import Model
W = os.path.dirname(os.path.abspath(__file__))
m = Model(wakeword_models=[f"{W}/out/hey_juno.onnx"], inference_framework="onnx")
name = list(m.models)[0]
def stream(x):
    m.reset(); x = np.concatenate([np.zeros(8000, np.int16), x, np.zeros(16000, np.int16)])
    s = [m.predict(x[i:i+1280])[name] for i in range(0, len(x) - 1280, 1280)]
    s = np.array(s); hit = np.convolve((s > 0.9).astype(int), [1, 1], "valid").max() >= 2
    return s.max(), hit
random.seed(5)
for kind in ("pos", "neg"):
    fs = random.sample(glob.glob(f"{W}/clips/{kind}/*.npy"), 40)
    res = [stream(np.load(f)) for f in fs]
    print(f"{kind}: fires {sum(h for _, h in res)}/40, median max score {np.median([s for s, _ in res]):.3f}")

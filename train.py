# trains a tiny "hey juno" classifier on top of openWakeWord's frozen features
import glob, os, random, sys, time
import numpy as np, torch, torch.nn as nn
from scipy.signal import fftconvolve
from openwakeword.utils import AudioFeatures
W = os.path.dirname(os.path.abspath(__file__)); SR = 16000; CLIP = int(2.0 * SR)
rng = np.random.default_rng(0); random.seed(0)
dev = "mps" if torch.backends.mps.is_available() else "cpu"

def load(kind):
    out = {}
    for f in glob.glob(f"{W}/clips/{kind}/*.npy") + glob.glob(f"{W}/real/{kind}/*.npy"):
        out[f] = np.load(f).astype(np.float32)
    return out
pos, neg = load("pos"), load("neg")
voice = lambda f: os.path.basename(f).rsplit("__", 1)[0]
voices = sorted({voice(f) for f in pos}); rng.shuffle(voices)
held = set(voices[: len(voices) // 10])  # unseen voices, to measure recall honestly
real_pos = [f for f in pos if "/real/" in f]
print(f"pos {len(pos)} (real {len(real_pos)})  neg {len(neg)}  voices {len(voices)}  held-out {len(held)}")

# --- augmentation: make clean TTS sound like a robot mic in a loud room ---
def noise(n):
    w = rng.standard_normal(n).astype(np.float32)
    kind = rng.integers(3)
    if kind == 1: w = np.cumsum(w); w -= np.convolve(w, np.ones(400) / 400, "same")  # brown-ish
    if kind == 2: w = np.convolve(w, np.ones(3) / 3, "same")  # softer white
    return w / (np.abs(w).max() + 1e-6)
negs_list = list(neg.values())
def babble(n):
    out = np.zeros(n, np.float32)
    for _ in range(rng.integers(2, 6)):
        c = negs_list[rng.integers(len(negs_list))]; c = c / (np.abs(c).max() + 1e-6)
        s = rng.integers(-len(c) + 1, n); a, b = max(s, 0), min(s + len(c), n)
        out[a:b] += c[a - s:b - s] * rng.uniform(0.3, 1)
    return out / (np.abs(out).max() + 1e-6)
def reverb(x):
    rt = rng.uniform(0.15, 0.7); n = int(rt * SR)
    ir = rng.standard_normal(n).astype(np.float32) * np.exp(-6.9 * np.arange(n) / n)
    ir[0] = 1; y = fftconvolve(x, ir)[: len(x)]
    return y / (np.abs(y).max() + 1e-6) * np.abs(x).max()
def speed(x, f):
    return np.interp(np.arange(0, len(x), f), np.arange(len(x)), x).astype(np.float32)
def muffle(x):  # small speaker/mic colouring
    k = rng.integers(1, 6); return np.convolve(x, np.ones(k) / k, "same")
def augment(x, at_end):
    x = speed(x, rng.uniform(0.9, 1.12))
    if rng.random() < 0.5: x = reverb(x)
    if rng.random() < 0.5: x = muffle(x)
    x = x / (np.abs(x).max() + 1e-6) * rng.uniform(0.05, 0.9) * 32767
    x = x[-CLIP + 800:]
    out = np.zeros(CLIP, np.float32)
    end = CLIP - int(rng.uniform(0.04, 0.5) * SR) if at_end else rng.integers(len(x), CLIP + 1)
    x = x[-end:]  # long clips keep their ending, which is what matters
    out[end - len(x):end] = x
    bg = babble(CLIP) if rng.random() < 0.5 else noise(CLIP)
    snr = rng.uniform(0, 25); sig = np.sqrt(np.mean(x ** 2)) + 1e-6
    out += bg * sig / (10 ** (snr / 20)) / (np.sqrt(np.mean(bg ** 2)) + 1e-6)
    return np.clip(out, -32768, 32767).astype(np.int16)

feats = AudioFeatures(inference_framework="onnx")
def embed(clips):
    e = feats.embed_clips(np.stack(clips), batch_size=256, ncpu=max(1, os.cpu_count() - 2))
    return e[:, -16:, :].astype(np.float32)  # the 16 frames openWakeWord sees when the phrase ends

def build(files, k, at_end):
    clips = [augment(pos_or_neg[f], at_end) for f in files for _ in range(k)]
    return embed(clips)
t = time.time()
CACHE = f"{W}/feats.npz"
train_pos = [f for f in pos if voice(f) not in held]; test_pos = [f for f in pos if voice(f) in held]
pos_or_neg = {**pos, **neg}
if os.path.exists(CACHE):
    z = np.load(CACHE); Xp, Xp_real, Xt, Xn, Xbg = (z[k] for k in ('Xp', 'Xp_real', 'Xt', 'Xn', 'Xbg'))
else:
    Xp = build(train_pos, 10, True); Xp_real = build(real_pos, 30, True) if real_pos else np.zeros((0, 16, 96), np.float32)
    Xt = build(test_pos, 4, True)
    Xn = build(list(neg), 6, False)
    Xbg = embed([np.clip((babble(CLIP) if i % 2 else noise(CLIP)) * rng.uniform(300, 12000), -32768, 32767).astype(np.int16) for i in range(3000)])
    np.savez(CACHE, Xp=Xp, Xp_real=Xp_real, Xt=Xt, Xn=Xn, Xbg=Xbg)
print(f"features in {time.time()-t:.0f}s: pos {len(Xp)}+{len(Xp_real)} real, test {len(Xt)}, near-miss neg {len(Xn)}, background {len(Xbg)}")

with open(f"{W}/data/acav_part.npy", "rb") as fh:
    np.lib.format.read_magic(fh); np.lib.format.read_array_header_1_0(fh); off = fh.tell()
acav = np.memmap(f"{W}/data/acav_part.npy", np.float16, "r", off, ((os.path.getsize(f"{W}/data/acav_part.npy") - off) // 3072, 16, 96))  # works on a partial download
val = np.load(f"{W}/data/validation_set_features.npy", mmap_mode="r")

class Net(nn.Module):
    def __init__(s):
        super().__init__()
        s.f = nn.Sequential(nn.Flatten(), nn.Linear(16 * 96, 128), nn.LayerNorm(128), nn.ReLU(), nn.Dropout(0.2),
                            nn.Linear(128, 128), nn.LayerNorm(128), nn.ReLU(), nn.Linear(128, 1))
    def forward(s, x): return torch.sigmoid(s.f(x))
net = Net().to(dev); opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-3)
P = torch.tensor(np.concatenate([Xp, Xp_real])).to(dev)
N_hard = torch.tensor(np.concatenate([Xn, Xbg])).to(dev)
STEPS = int(os.environ.get('STEPS', 20000)); NA = int(os.environ.get('NA', 3072)); AW = float(os.environ.get('AW', 30)); bce = nn.BCELoss(reduction="none")
for step in range(STEPS):
    for g in opt.param_groups: g["lr"] = 1e-3 * 0.5 * (1 + np.cos(np.pi * step / STEPS))
    ip = torch.randint(len(P), (256,), device=dev); ih = torch.randint(len(N_hard), (256,), device=dev)
    ia = np.sort(rng.integers(len(acav), size=NA))
    xa = torch.tensor(np.asarray(acav[ia], np.float32)).to(dev)
    x = torch.cat([P[ip], N_hard[ih], xa]); y = torch.cat([torch.ones(256), torch.zeros(256 + NA)]).to(dev)
    w = torch.cat([torch.ones(256), torch.full((256,), 3.0), torch.full((NA,), 1 + (AW - 1) * step / STEPS)]).to(dev)  # punish false alarms harder over time
    loss = (bce(net(x).squeeze(1), y) * w).mean()
    opt.zero_grad(); loss.backward(); opt.step()
    if step % 4000 == 0: print(f"step {step} loss {loss.item():.4f}", flush=True)

# round 2: find the real-audio windows that fool it most and train against them
net.eval()
with torch.no_grad():
    sa = np.concatenate([net(torch.tensor(np.asarray(acav[i:i+8192], np.float32)).to(dev)).squeeze(1).cpu().numpy() for i in range(0, len(acav), 8192)])
hard = np.sort(np.argsort(sa)[-30000:])
print(f"mined {len(hard)} hard negatives, top score {sa.max():.3f}, >0.5: {(sa > 0.5).sum()}")
H = torch.tensor(np.asarray(acav[hard], np.float32)).to(dev)
net.train(); opt = torch.optim.AdamW(net.parameters(), 3e-4, weight_decay=1e-3)
for step in range(8000):
    ip = torch.randint(len(P), (256,), device=dev); ih = torch.randint(len(N_hard), (256,), device=dev)
    ik = torch.randint(len(H), (512,), device=dev); ia = np.sort(rng.integers(len(acav), size=NA))
    x = torch.cat([P[ip], N_hard[ih], H[ik], torch.tensor(np.asarray(acav[ia], np.float32)).to(dev)])
    y = torch.cat([torch.ones(256), torch.zeros(256 + 512 + NA)]).to(dev)
    w = torch.cat([torch.ones(256), torch.full((256,), 3.0), torch.full((512,), AW), torch.full((NA,), AW)]).to(dev)
    loss = (bce(net(x).squeeze(1), y) * w).mean(); opt.zero_grad(); loss.backward(); opt.step()
net.eval().cpu()
def score(X, bs=4096):
    with torch.no_grad(): return np.concatenate([net(torch.tensor(np.asarray(X[i:i+bs], np.float32))).squeeze(1).numpy() for i in range(0, len(X), bs)])
win = np.lib.stride_tricks.sliding_window_view(np.asarray(val), (16, 96))[:, 0]  # every 80 ms window of 10.7 h of audio
sv = score(win); st_ = score(Xt); sn = score(Xn); hours = len(val) * 0.08 / 3600
# streaming recall: whole clips, every 80 ms window, like the robot sees them
tp = [f for f in pos if voice(f) in held]
tail = lambda c: np.concatenate([c, np.clip(noise(SR) * rng.uniform(100, 1500), -32768, 32767).astype(np.int16)])  # a second of room after the phrase
full = feats.embed_clips(np.stack([tail(augment(pos[f], True)) for f in tp for _ in range(3)]), batch_size=256, ncpu=max(1, os.cpu_count() - 2)).astype(np.float32)
sw = np.stack([score(np.lib.stride_tricks.sliding_window_view(e, (16, 96))[:, 0]) for e in full])
def runs(x, th, k):  # does x stay above th for k frames in a row?
    a = (x > th).astype(int)
    return np.convolve(a, np.ones(k, int), "valid") >= k if len(a) >= k else np.zeros(0, bool)
for th in (0.5, 0.7, 0.9):
    for k in (1, 2, 3):
        fire = runs(sv, th, k); ev = int(np.sum(fire[1:] & ~fire[:-1]) + (fire[0] if len(fire) else 0))
        rec = np.mean([runs(x, th, k).any() for x in sw])
        print(f"  streaming th {th} x{k} frames: recall {rec:.1%}  false alarms {ev / hours:.2f}/hour")
for th in (0.3, 0.5, 0.7, 0.9):
    fires = sv > th; events = int(np.sum(fires[1:] & ~fires[:-1]) + fires[0])
    print(f"threshold {th}: held-out voice recall {np.mean(st_ > th):.1%}  near-miss false {np.mean(sn > th):.1%}  false alarms {events / hours:.2f}/hour")
os.makedirs(f"{W}/out", exist_ok=True)
torch.onnx.export(net, torch.zeros(1, 16, 96), f"{W}/out/hey_juno.onnx", input_names=["input"], output_names=["output"],
                  dynamic_axes={"input": {0: "batch"}, "output": {0: "batch"}}, opset_version=13, dynamo=False)
print("saved", os.path.getsize(f"{W}/out/hey_juno.onnx") / 1e6, "MB")

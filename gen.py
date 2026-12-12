# makes "hey juno" positives and near-miss negatives from many OpenRouter TTS voices
import io, json, os, random, sys, wave
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from openai import OpenAI
W = os.path.dirname(os.path.abspath(__file__))
client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=os.environ["OPENROUTER_API_KEY"])
models = {m["id"]: m for m in json.load(open(f"{W}/tts_models.json"))["data"]}
def voices(mid, keep=lambda v: True, n=None):
    p = models[mid]["output_modalities"][0]["supported_parameters"]
    vs = [v for v in p["voice"]["values"] if keep(v)]
    random.Random(0).shuffle(vs)
    return [(mid, v, "speed" in p) for v in vs[:n]]
V = (voices("elevenlabs/eleven-flash-v2.5") + voices("hexgrad/kokoro-82m", lambda v: v[:1] in "ab")
     + voices("deepgram/aura-2", lambda v: v.endswith("-en")) + voices("deepgram/flux-tts", lambda v: v.endswith("-en"), 60)
     + voices("minimax/speech-2.8-turbo", lambda v: v.startswith("English")) + voices("google/gemini-3.8-flash-lite-tts")
     + voices("microsoft/mai-voice-2.1-flash", lambda v: v.startswith("en-")) + voices("x-ai/grok-voice-tts-1.0")
     + voices("canopylabs/orpheus-3b-0.1-ft") + voices("speechify/simba-3.5") + voices("assemblyai/assemblyai-tts-1-1")
     + voices("heygen/heygen-voice-1-turbo") + voices("bytedance-seed/seed-tts-3-0", lambda v: v.startswith("multi_"), 40)
     + voices("mistralai/voxtral-mini-tts-3-0", lambda v: v.startswith("en_")))
POS = ["Hey Juno.", "Hey Juno!", "Hey, Juno?", "hey juno", "Hey Juno,", "Hey, Juno!"]
NEG = ["Hey you.", "Do you know?", "You know.", "June.", "Hey June!", "Hey Jude.", "Juneau.", "Hey Siri.", "Hey Google.",
       "Hey Jarvis.", "Hey, you know what?", "Hey Bruno!", "Hey Luna!", "Hey Judo.", "Hey, who knows?", "Hey Uno!",
       "Hey, no.", "Hey Jono!", "Hey Junior.", "Okay, you know.", "Hey Nino!", "Hello.", "Hey everyone."]
def to16k(audio, rate):
    x = np.frombuffer(audio, np.int16).astype(np.float32)
    if rate != 16000:
        x = np.interp(np.arange(0, len(x) * 16000 / rate) * rate / 16000, np.arange(len(x)), x)
    return x.astype(np.int16)
def synth(job):
    kind, i, (mid, voice, has_speed), text = job
    out = f"{W}/clips/{kind}/{mid.replace('/', '_')}__{voice.replace('/', '_')}__{i}.npy"
    if os.path.exists(out): return "skip"
    extra = {"speed": round(random.uniform(0.85, 1.2), 2)} if has_speed else {}
    for fmt in ("wav", "pcm"):
        try:
            r = client.audio.speech.create(model=mid, voice=voice, input=text, response_format=fmt, timeout=40, extra_body=extra)
            b = r.content
            if fmt == "wav":
                with wave.open(io.BytesIO(b)) as w:
                    if w.getsampwidth() != 2: raise ValueError("not 16 bit")
                    pcm, rate = w.readframes(w.getnframes()), w.getframerate()
                    if w.getnchannels() == 2: pcm = np.frombuffer(pcm, np.int16)[::2].tobytes()
            else:
                pcm, rate = b, 24000
            x = to16k(pcm, rate)
            if len(x) < 3200 or np.abs(x).max() < 500: raise ValueError("empty audio")
            np.save(out, x); return "ok"
        except Exception as e:
            err = f"{mid} {voice} {fmt}: {str(e)[:90]}"
    return "fail " + err
rng = random.Random(1); jobs = []
for v in V:
    for i, t in enumerate(rng.sample(POS, 3)): jobs.append(("pos", i, v, t))
    for i, t in enumerate(rng.sample(NEG, 3)): jobs.append(("neg", i, v, t))
print("voices", len(V), "jobs", len(jobs), flush=True)
fails = {}
with ThreadPoolExecutor(24) as ex:
    for k, res in enumerate(ex.map(synth, jobs)):
        if res.startswith("fail"):
            m = res.split()[1]; fails[m] = fails.get(m, 0) + 1
            if fails[m] <= 1: print(res, flush=True)
        if k % 400 == 0: print("done", k, flush=True)
print("fails by model", fails)
print("pos", len(os.listdir(f"{W}/clips/pos")), "neg", len(os.listdir(f"{W}/clips/neg")))

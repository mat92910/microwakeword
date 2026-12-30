# python evalmodel.py name=model.tflite:cutoff:window:phrase ...   phrase = ok | hey | nabu   everything here was never used for training
import glob, os, sys, json, random, tarfile
import numpy as np, soundfile as sf, librosa
from concurrent.futures import ProcessPoolExecutor
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
M = [(a.split("=")[0], *a.split("=")[1].split(":")) for a in sys.argv[1:]]
TRICK = ["Okay, glad you asked.", "Okay, gladly.", "Okay, glasses.", "Okay Google.", "Hey Jarvis.", "Okay, that was close.", "Okay glad to.", "Oh, he's glad, of course.", "Okay, let's go.",
         "Okay, glad that's over.", "Okay, classes start soon.", "Okay, glad us kids are home.", "Okay Alexa.", "Hey, glad to see you."]  # last five: not in the training phrases
SAYV = {"arctic": 18, "l2arctic": 24}
G = ["ɡlˈædoʊs", "ɡlˈædɔs", "ɡlˈædɑːs"]
PH = {"ok": ["ˌoʊkˈeɪ " + g for g in G], "hey": ["hˈeɪ " + g for g in G], "nabu": ["ˌoʊkˈeɪ nˈæbuː", "ˌoʊkˈeɪ nˈɑːbuː", "ˌoʊkˈeɪ nəbˈuː"]}
TAILS = [", turn on the kitchen lights.", ", what's the weather tomorrow?"]
PM = [m[4] if len(m) > 4 else "ok" for m in M]
RIR = [f for f in sorted(glob.glob("rirs/*")) if any(k in f.lower() for k in ("kitchen", "living", "bedroom", "dining"))]
NOISE = sorted(glob.glob("noise/audioset_test/*.wav"))
def res(x, sr): return librosa.resample(x.astype(np.float32), orig_sr=sr, target_sr=16000)
def room(x, seed, snr):
    r = np.random.default_rng(seed); h, sr = sf.read(RIR[r.integers(len(RIR))], dtype="float32"); h = res(h if h.ndim == 1 else h[:, 0], sr)
    y = np.convolve(x, h)[:len(x) + 4000]; n = sf.read(NOISE[r.integers(len(NOISE))], dtype="float32")[0]; n = np.resize(n, len(y))
    return y / (np.std(y) + 1e-9) + n / (np.std(n) + 1e-9) * 10 ** (-snr / 20)
_S = {}
def oww(path, pcm):
    """openWakeWord: melspectrogram -> speech embeddings -> classifier over the last 16 (one score per 80 ms)"""
    from ai_edge_litert.interpreter import Interpreter
    from openwakeword.utils import AudioFeatures
    if path not in _S:
        i = Interpreter(model_path=path); i.allocate_tensors()
        _S[path] = i, AudioFeatures(melspec_model_path="oww/melspectrogram.onnx", embedding_model_path="oww/embedding_model.onnx", inference_framework="onnx", ncpu=1)
    i, F = _S[path]; a, b = i.get_input_details()[0]["index"], i.get_output_details()[0]["index"]; out = []
    pcm = np.concatenate([np.random.default_rng(2).integers(-20, 20, 32000).astype(np.int16), pcm]); E = F._get_embeddings(pcm).astype(np.float32)
    for k in range(16, len(E) + 1):
        i.set_tensor(a, E[None, k - 16:k]); i.invoke(); out.append(float(i.get_tensor(b).ravel()[0]))
    return np.array(out or [0.])
def shape(path):
    from ai_edge_litert.interpreter import Interpreter
    if ("sh", path) not in _S: i = Interpreter(model_path=path); _S["sh", path] = tuple(int(v) for v in i.get_input_details()[0]["shape"])
    return _S["sh", path]
def two_seconds(path): return 25 if shape(path)[2] == 96 else int(200 / shape(path)[1])
def mww(path, spec):
    from microwakeword.inference import Model
    if path not in _S: _S[path] = Model(path)
    if "quiet" not in _S:
        from microwakeword.audio.audio_utils import generate_features_for_clip
        _S["quiet"] = generate_features_for_clip((np.random.default_rng(3).normal(0, 20, 80000)).astype(np.int16), step_ms=10)
    _S[path].predict_spectrogram(_S["quiet"])  # 5 s of near silence flushes what the model still remembers of the previous clip
    return np.array(_S[path].predict_spectrogram(spec))
def probs(x):
    from microwakeword.audio.audio_utils import generate_features_for_clip
    x = np.concatenate([np.zeros(24000), x / (np.abs(x).max() + 1e-9) * .25, np.zeros(12000)]); x = (x + np.random.default_rng(1).normal(0, 6e-4, len(x)))
    pcm = (np.clip(x, -1, 1) * 32767).astype(np.int16); spec = generate_features_for_clip(pcm, step_ms=10); return [oww(m[1], pcm) if shape(m[1])[2] == 96 else mww(m[1], spec) for m in M]
def peaks(ps, w): return [float(np.convolve(p, np.ones(k) / k, "valid").max()) for p, k in zip(ps, w)]
W = [int(m[3]) if len(m) > 3 else 5 for m in M]
_V = {}
def tts(n, spk, text, ls=None, phonemes=None):
    import onnxruntime as ort
    from piper import PiperVoice, SynthesisConfig
    if not hasattr(ort, "_one"):
        ort._one = ort.InferenceSession
        def one(*x, **k):
            o = k.get("sess_options") or ort.SessionOptions(); o.intra_op_num_threads = o.inter_op_num_threads = 1; k["sess_options"] = o; return ort._one(*x, **k)
        ort.InferenceSession = one
    v = _V.setdefault(n, None) or _V.update({n: PiperVoice.load(f"voices/{n}.onnx")}) or _V[n]
    if phonemes:
        from say import say
        return res(say(v, phonemes, SynthesisConfig(speaker_id=spk, length_scale=ls or 1.), text), v.config.sample_rate)
    return res(np.concatenate([c.audio_int16_array for c in v.synthesize(text, SynthesisConfig(speaker_id=spk, length_scale=ls or [.85, 1, 1.15][spk % 3]))]) / 32768, v.config.sample_rate)
def job(a):
    kind, x, i = a
    if kind in ("clean", "noisy", "loud", "command"):
        n, sp, ph, k, ls = x; y = tts(n, sp, TAILS[k % 2][2:] if kind == "command" else "", ls, PH[ph][k])
        if kind in ("noisy", "loud"): y = room(y, i, 10 if kind == "noisy" else 3)
        return kind, ph, peaks(probs(y), W)
    if kind == "trick": n, s, t = x; return kind, t, peaks(probs(tts(n, s, t)), W)
    y, _ = sf.read(x, dtype="float32") if kind == "speech" else (np.concatenate([sf.read(f, dtype="float32")[0] for f in x]), 0)
    ps = probs(y); C = np.array(CUTS); out = []
    for p, w, m in zip(ps, W, M):
        gap = two_seconds(m[1])
        q = np.convolve(p, np.ones(w) / w, "valid"); r = []
        for c in C:
            hits = np.flatnonzero(q > c); r.append(0 if not len(hits) else 1 + int((np.diff(hits) > gap).sum()))
        out.append(r)
    return kind, len(y) / 57600000, out
CUTS = [.5, .6, .7, .8, .85, .9, .93, .95, .97, .98, .99]
if __name__ == "__main__":
    if not os.path.isdir("LibriSpeech"): tarfile.open("dl/dev-clean.tar.gz").extractall(".", filter="data")
    say = [(n, v, ph, k, ls) for n in SAYV for v in range(SAYV[n]) for ph in sorted(set(PM)) for k in range(3) for ls in (.8, 1., 1.2)]; sp = sorted(glob.glob("LibriSpeech/**/*.flac", recursive=True))
    J = [(k, f, i) for k in ("clean", "noisy", "loud") for i, f in enumerate(say)] + [("command", (n, v, ph, k, 1.), 0) for n in SAYV for v in range(SAYV[n]) for ph in sorted(set(PM)) for k in range(2)] + [("trick", (n, s, t), 0) for n in SAYV for s in range(0, SAYV[n], 2) for t in TRICK]
    J += [("speech", f, 0) for f in sp] + [("household", NOISE[i:i+6], 0) for i in range(0, len(NOISE), 6)]
    random.Random(0).shuffle(J)
    with ProcessPoolExecutor(int(os.environ.get("PROCS", 24))) as ex: R = list(ex.map(job, J, chunksize=8))
    H = {k: sum(r[1] for r in R if r[0] == k) for k in ("speech", "household")}; print("hours:", {k: round(v, 1) for k, v in H.items()}, "| wake phrase clips per model:", len(say) // len(set(PM)), "x3")
    for k, m in enumerate(M):
        print(f"\n== {m[0]} (says '{PM[k]}', window {W[k]})\ncutoff  heard: clean  noisy  loud-noise  +command | fooled by tricky | false wakes/h: speech  household(TV, music, noise)")
        for ci, c in enumerate(CUTS):
            g = lambda kind: np.mean([r[2][k] > c for r in R if r[0] == kind and (kind == "trick" or r[1] == PM[k])]); fa = lambda kind: sum(r[2][k][ci] for r in R if r[0] == kind) / H[kind]
            print(f"{c:5.2f}{'*' if len(m) > 2 and m[2] and abs(float(m[2]) - c) < 1e-6 else ' '} {g('clean'):12.0%} {g('noisy'):6.0%} {g('loud'):11.0%} {g('command'):9.0%} | {g('trick'):16.0%} | {fa('speech'):20.2f} {fa('household'):10.2f}")
        c = .9; w = {}
        for r in R:
            if r[0] == "trick" and r[2][k] > c: w[r[1]] = w.get(r[1], 0) + 1
        print("  fooled at 0.90 by:", ", ".join(f"{a} {b}/21" for a, b in sorted(w.items(), key=lambda z: -z[1])[:6]) or "nothing")
    json.dump([(r[0], r[1] if isinstance(r[1], (str, float)) else 0, r[2]) for r in R], open("logs/eval.json", "w"))

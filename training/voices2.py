# Wake phrases from the extra Piper voices (none of them used for testing), and the evaluation clips
import sys, json
from common import *
from concurrent.futures import ProcessPoolExecutor
from say import say
def extra(a):
    p, ph = a; from piper import SynthesisConfig
    v = voice(p); n = json.load(open(p + ".json")).get("num_speakers", 1); name = os.path.basename(p)[:-5]; r = np.random.default_rng(len(name) + ord(ph[0])); os.makedirs(f"clips/{ph}/{name}", exist_ok=True)
    for i in range(320):
        try: x = say(v, PH[ph][i % 8], SynthesisConfig(speaker_id=int(r.integers(n)) if n > 1 else None, length_scale=float(r.uniform(.7, 1.35)), noise_scale=float(r.uniform(.3, 1.)), noise_w_scale=float(r.uniform(.3, 1.))))
        except Exception as e: return f"FAIL {name} {e}"
        sf.write(f"clips/{ph}/{name}/{i}.wav", x / (np.abs(x).max() + 1e-9) * .9, v.config.sample_rate, subtype="PCM_16")
    return "OK " + name
def res(x, sr):
    import librosa; return librosa.resample(np.asarray(x, dtype=np.float32), orig_sr=sr, target_sr=16000)
def evalclips(a):
    split, ph = a; from piper import SynthesisConfig; r = np.random.default_rng(5); C = {k: [] for k in ("quiet", "noisy", "loud", "command", "command-noisy")}
    rir = [load(f) for f in sorted(glob.glob("rirs/*")) if any(k in f.lower() for k in ("kitchen", "living", "bedroom", "dining"))]; noise = sorted(glob.glob(f"noise/{split}/*.wav"))
    for n, spk in {"dev": (("vctk", range(0, 109, 2)), ("aru", range(12))), "test": (("arctic", range(18)), ("l2arctic", range(24)))}[split]:
        v = voice(f"voices/{n}.onnx"); sr = v.config.sample_rate
        for s in spk:
            for k in range(6):
                p = PH[ph][k % 3]; cfg = SynthesisConfig(speaker_id=s, length_scale=(.8, .9, 1., 1.1, 1.2, 1.)[k]); q = res(say(v, p, cfg), sr); c = res(say(v, p, cfg, CMDS[k]), sr)
                def put(kind, x, snr=None):
                    x = x / (np.std(x) + 1e-9)
                    if snr is not None:
                        x = np.convolve(x, rir[r.integers(len(rir))])[:len(x) + 4000]; x = x / np.std(x); z = np.resize(load(noise[r.integers(len(noise))]), len(x) + 48000); z = z / (np.std(z) + 1e-9) * 10 ** (-snr / 20)
                    else: z = r.normal(0, .002, len(x) + 48000)
                    y = z.copy(); y[32000:32000 + len(x)] += x; C[kind].append(feat(to16(y / np.abs(y).max() * 10 ** r.uniform(-1., -.2))))
                put("quiet", q); put("noisy", q, 10); put("loud", q, 3); put("command", c); put("command-noisy", c, 10)
    for k, L in C.items(): write(f"eval/{split}/{ph}/{k}_mmap", iter(L))
    return f"EVAL {split} {ph} {len(C['quiet'])} clips x {len(C)}"
if __name__ == "__main__":
    with ProcessPoolExecutor(int(sys.argv[1])) as ex:
        J = [(p, ph) for p in sorted(glob.glob("voices_train/*.onnx")) for ph in ("ok", "hey")]
        for x in ex.map(evalclips, [(s, p) for s in ("dev", "test") for p in ("ok", "hey", "nabu")]): print(x, flush=True)
        R = list(ex.map(extra, J)); print("EXTRA VOICES", sum(x.startswith("OK") for x in R), "of", len(R), [x for x in R if not x.startswith("OK")][:3], flush=True)

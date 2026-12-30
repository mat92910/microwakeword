import io, os, subprocess, sys, glob, zipfile, urllib.request
from concurrent.futures import ProcessPoolExecutor
from say import say
import numpy as np, soundfile as sf
R = "https://huggingface.co/rhasspy/piper-voices/resolve/main/en/"
V = {"vctk": "en_GB/vctk/medium/en_GB-vctk-medium", "arctic": "en_US/arctic/medium/en_US-arctic-medium", "l2arctic": "en_US/l2arctic/medium/en_US-l2arctic-medium", "aru": "en_GB/aru/medium/en_GB-aru-medium"}
SAY = {"ohss": "ˌoʊkˈeɪ ɡlˈædoʊs", "oss": "ˌoʊkˈeɪ ɡlˈædɔs", "ahss": "ˌoʊkˈeɪ ɡlˈædɑːs"}
VOICE = {}
def speak(a):
    n, spk = a
    import onnxruntime as ort
    if not hasattr(ort, "_one"):  # one thread per process, or every process grabs all cores
        ort._one = ort.InferenceSession
        def one(*x, **k):
            o = k.get("sess_options") or ort.SessionOptions(); o.intra_op_num_threads = o.inter_op_num_threads = 1; k["sess_options"] = o; return ort._one(*x, **k)
        ort.InferenceSession = one
    from piper import PiperVoice, SynthesisConfig
    if n not in VOICE: VOICE[n] = PiperVoice.load(f"voices/{n}.onnx")
    v = VOICE[n]; os.makedirs(f"heldout/{n}", exist_ok=True)
    for k, t in SAY.items():
        for ls in (0.8, 1.0, 1.2):
            x = say(v, t, SynthesisConfig(speaker_id=spk, length_scale=ls))
            sf.write(f"heldout/{n}/{spk:03d}-{k}-{ls}.wav", x, v.config.sample_rate, subtype="PCM_16")
def conv(a):
    data, out = a
    return subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", "pipe:0", "-ac", "1", "-ar", "16000", "-sample_fmt", "s16", out], input=data).returncode
if __name__ == "__main__":
    for n, p in V.items():
        for e in (".onnx", ".onnx.json"):
            if not os.path.exists(f"voices/{n}{e}"): urllib.request.urlretrieve(R + p + e, f"voices/{n}{e}")
    import json, pyarrow.parquet as pq
    with ProcessPoolExecutor(6) as ex:
        list(ex.map(speak, [(n, s) for n in V for s in range(json.load(open(f"voices/{n}.onnx.json"))["num_speakers"])], chunksize=8))
        print("OK held-out voices", {n: len(glob.glob(f"heldout/{n}/*.wav")) for n in V}, flush=True)
        for part, d in (("08", "noise/audioset"), ("09", "noise/audioset_test")):
            os.makedirs(d, exist_ok=True); f = pq.ParquetFile(f"dl/audioset{part}.parquet"); i = 0
            for b in f.iter_batches(batch_size=100, columns=["audio"]):
                rows = [r["bytes"] for r in b.column(0).to_pylist()]; list(ex.map(conv, [(r, f"{d}/{i+k}.wav") for k, r in enumerate(rows)])); i += len(rows)
        os.makedirs("noise/fma", exist_ok=True); z = zipfile.ZipFile("dl/fma_xs.zip"); names = [x for x in z.namelist() if x.endswith(".mp3")]
        list(ex.map(conv, ((z.read(x), "noise/fma/" + os.path.basename(x)[:-4] + ".wav") for x in names)))
    for d in glob.glob("noise/*"):
        for w in glob.glob(d + "/*.wav"):
            if os.path.getsize(w) < 32044: os.remove(w)
        print("OK", d, len(os.listdir(d)), flush=True)

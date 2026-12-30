import glob, io, os, random, resource
import numpy as np, soundfile as sf
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
_h = resource.getrlimit(resource.RLIMIT_NOFILE)[1]; resource.setrlimit(resource.RLIMIT_NOFILE, (_h, _h))  # every data set is several open files
SCALE = 0.0390625
G = ["ɡlˈædoʊs", "ɡlˈædɔs", "ɡlˈædɑːs", "ɡlˈædəs"]
PH = {"ok": [a + " " + g for a in ("ˌoʊkˈeɪ", "oʊkˌeɪ") for g in G], "hey": [a + " " + g for a in ("hˈeɪ", "hˌeɪ") for g in G], "nabu": ["ˌoʊkˈeɪ nˈæbuː", "ˌoʊkˈeɪ nˈɑːbuː", "ˌoʊkˈeɪ nəbˈuː"]}
CMDS = ["turn on the kitchen lights.", "what's the weather tomorrow?", "set a timer for ten minutes.", "play some music.", "stop.", "is the front door locked?"]
def feat(pcm):
    """int16 16 kHz -> uint16 [frames, 40], exactly what the satellite computes (before scaling)"""
    from microwakeword.audio.audio_utils import generate_features_for_clip
    f = np.asarray(generate_features_for_clip(pcm, step_ms=10)); return f if f.dtype == np.uint16 else np.clip(np.round(f / SCALE), 0, 65535).astype(np.uint16)
def to16(x): return np.clip(np.asarray(x) * 32767, -32768, 32767).astype(np.int16)
def load(b, sr=16000):
    x, s = sf.read(io.BytesIO(b) if isinstance(b, bytes) else b, dtype="float32"); x = x if x.ndim == 1 else x.mean(1)
    if s != sr:
        import librosa; x = librosa.resample(x, orig_sr=s, target_sr=sr)
    return x
_V = {}
def voice(path):
    import onnxruntime as ort
    if path not in _V:
        if not hasattr(ort, "_one"):
            ort._one = ort.InferenceSession
            def one(*x, **k):
                o = k.get("sess_options") or ort.SessionOptions(); o.intra_op_num_threads = o.inter_op_num_threads = 1; k["sess_options"] = o; return ort._one(*x, **k)
            ort.InferenceSession = one
        from piper import PiperVoice; _V.clear(); _V[path] = PiperVoice.load(path)
    return _V[path]
def write(out, gen, n=200):
    from mmap_ninja.ragged import RaggedMmap
    import shutil; shutil.rmtree(out, ignore_errors=True); os.makedirs(os.path.dirname(out), exist_ok=True); RaggedMmap.from_generator(out_dir=out, sample_generator=gen, batch_size=n, verbose=False)

# python pos.py <ok|hey|neg> <shard 0-19>: clips -> augmented features (uint16, 320 frames). Also python pos.py eval <n>
import sys
from common import *
import librosa
kind, d = sys.argv[1], int(sys.argv[2]); random.seed(d * 7 + len(kind)); np.random.seed(d * 13 + len(kind))
from microwakeword.audio.augmentation import Augmentation
NOISE = ["noise/fma", "noise/audioset", "noise/train"]
def aug(jit, **k): return Augmentation(augmentation_duration_s=3.2, augmentation_probabilities={"SevenBandParametricEQ": .3, "TanhDistortion": .15, "PitchShift": .25, "BandStopFilter": .15, "AddColorNoise": .2, "AddBackgroundNoise": .8, "Gain": 1.0, "GainTransition": .25, "RIR": .6},
    impulse_paths=["rirs"], background_paths=[p for p in NOISE if os.path.isdir(p)], background_min_snr_db=-4, background_max_snr_db=18, min_gain_db=-38, max_gain_db=0, **jit)
A, B = aug(dict(min_jitter_s=.13, max_jitter_s=.24)), aug(dict(min_jitter_s=0, max_jitter_s=.01))
talk = [load(r["bytes"]) for r in next(__import__("pyarrow.parquet").parquet.ParquetFile(f"dl/libri100/{d % 14:04d}.parquet").iter_batches(batch_size=400, columns=["audio"])).column(0).to_pylist()]
def bit(n):
    t = talk[random.randrange(len(talk))]; loud = np.flatnonzero(np.abs(t) > .3 * np.abs(t).max()); i = max(0, int(random.choice(loud)) - 800); return t[i:i + n] / (np.abs(t).max() + 1e-9)
def end_of(x): return np.flatnonzero(np.abs(x) > .04 * np.abs(x).max()).max() + 1
def in_speech(x):
    x = x[:end_of(x)] / np.abs(x).max(); after = int(random.uniform(.13, .24) * 16000); gap = int(random.uniform(0, .1) * 16000); y = np.concatenate([x, np.zeros(gap), random.uniform(.5, 1.1) * bit(4000)])[:len(x) + after]
    if random.random() < .4: y = np.concatenate([random.uniform(.4, 1) * bit(16000), np.zeros(int(random.uniform(.05, .5) * 16000)), y])
    return (y * .8).astype(np.float32)
def gen(files, rep):
    for r in range(rep):
        random.shuffle(files)
        for f in files:
            x = load(f); x = np.trim_zeros(x)
            if kind != "neg": x = x[:end_of(x)]      # every phrase ends at the same place: jitter from here on
            y = B.augment_clip(in_speech(x)) if kind != "neg" and random.random() < .4 else A.augment_clip(x); yield feat(to16(y) if np.issubdtype(np.asarray(y).dtype, np.floating) else y)
files = [f for f in sorted(glob.glob({"ok": "clips/ok/*/*.wav", "hey": "clips/hey/*/*.wav", "neg": "clips/neg*/*/*.wav"}[kind]))][d::20]
write(f"features2/{kind}/{d:02d}_mmap", gen(files, {"neg": 3}.get(kind, 5))); print("OK", kind, d, len(files), flush=True)

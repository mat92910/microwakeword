# one shard: python features.py pos|neg|val_pos|test_pos <digit>
import glob, os, random, sys
import numpy as np, soundfile as sf, librosa
from mmap_ninja.ragged import RaggedMmap
from microwakeword.audio.augmentation import Augmentation
from microwakeword.audio.spectrograms import SpectrogramGeneration
kind, d = sys.argv[1], sys.argv[2]; random.seed(int(d) + 100 * len(kind)); np.random.seed(int(d) + 7 * len(kind))
src = {"pos": f"clips/pos/*/*{d}.wav", "neg": f"clips/neg/*/*{d}.wav", "hard": f"clips/hard/*{d}.wav", "hard2": f"clips/hard2/*{d}.wav", "poscmd": f"clips/pos/*/*{d}.wav", "val_pos": f"heldout/[va][cr]*/*{d}-*.wav", "test_pos": f"heldout/*arctic/*{d}-*.wav"}[kind]
files = sorted(glob.glob(src))
if kind == "val_pos": files = [f for f in files if "arctic" not in f]
random.shuffle(files)
split = {"pos": "training", "neg": "validation" if d == "9" else "training", "hard": "training", "hard2": "training", "poscmd": "training", "val_pos": "validation", "test_pos": "testing"}[kind]
out = f"features/{kind if kind in ('neg', 'hard', 'hard2', 'poscmd') else 'pos'}/{split}/{kind}{d}_mmap"
if os.path.exists(out): sys.exit(0)
os.makedirs(os.path.dirname(out), exist_ok=True)
if kind == "poscmd":  # the wake phrase in the middle of speech: a command follows at once, sometimes someone was already talking
    import io, pyarrow.parquet as pq
    talk = [sf.read(io.BytesIO(r["bytes"]), dtype="float32")[0] for r in next(pq.ParquetFile(f"dl/libri100/{int(d):04d}.parquet").iter_batches(batch_size=400, columns=["audio"])).column(0).to_pylist()]
    def bit(n):
        t = talk[random.randrange(len(talk))]; loud = np.flatnonzero(np.abs(t) > .3 * np.abs(t).max()); i = max(0, int(random.choice(loud)) - 800); return t[i:i + n] / (np.abs(t).max() + 1e-9)
    def in_speech(x):
        end = np.flatnonzero(np.abs(x) > .04 * np.abs(x).max()).max() + 1; x = x[:end] / np.abs(x).max(); after = int(random.uniform(.13, .24) * 16000); gap = int(random.uniform(0, .10) * 16000)
        y = np.concatenate([x, np.zeros(gap), random.uniform(.5, 1.1) * bit(4000)])[:end + after]
        if random.random() < .35: y = np.concatenate([random.uniform(.4, 1) * bit(16000), np.zeros(int(random.uniform(.05, .5) * 16000)), y])
        return y.astype(np.float32) * .8
class Clips:
    def audio_generator(self, repeat=1, **_):
        for _ in range(repeat):
            for f in files:
                x, sr = sf.read(f, dtype="float32")
                x = np.trim_zeros(librosa.resample(x, orig_sr=sr, target_sr=16000))
                yield x if kind != "poscmd" else in_speech(x)
aug = Augmentation(augmentation_duration_s=3.2, augmentation_probabilities={"SevenBandParametricEQ": .25, "TanhDistortion": .15, "PitchShift": .25, "BandStopFilter": .15, "AddColorNoise": .2, "AddBackgroundNoise": .75, "Gain": 1.0, "GainTransition": .25, "RIR": .6},
    impulse_paths=["rirs"], background_paths=["noise/fma", "noise/audioset"], background_min_snr_db=-3, background_max_snr_db=15, min_gain_db=-40, max_gain_db=0, **(dict(min_jitter_s=0, max_jitter_s=.01) if kind == "poscmd" else dict(min_jitter_s=.13, max_jitter_s=.24)))
test = split == "testing"
gen = SpectrogramGeneration(clips=Clips(), augmenter=aug, slide_frames=1 if test else 10, step_ms=10)
RaggedMmap.from_generator(out_dir=out, sample_generator=gen.spectrogram_generator(repeat={"pos": 2, "hard": 4, "hard2": 4}.get(kind, 1)), batch_size=100, verbose=False)
print("OK", out, len(files), "clips", flush=True)

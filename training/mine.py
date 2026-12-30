# Run a model over speech it should ignore. Save what fools it (clips/hard) and plain speech features (features/libri).
import glob, io, os, sys
import numpy as np, soundfile as sf, pyarrow.parquet as pq
from concurrent.futures import ProcessPoolExecutor
MODEL, CUT = sys.argv[1], float(sys.argv[2])
TAG, SRC = (sys.argv[3], sys.argv[4]) if len(sys.argv) > 4 else ("", "dl/libri100/*.parquet")  # second round: 2 'dl/libri360/*.parquet'
def work(a):
    n, f = a
    from mmap_ninja.ragged import RaggedMmap
    from microwakeword.inference import Model
    from microwakeword.audio.audio_utils import generate_features_for_clip
    m = Model(MODEL); st = m.input_feature_slices; r = np.random.default_rng(n); hits = [0, 0.0]
    quiet = r.normal(0, 15, 52000)
    def gen():
        k = 0
        for b in pq.ParquetFile(f).iter_batches(batch_size=50, columns=["audio"]):
            for row in b.column(0).to_pylist():
                x, sr = sf.read(io.BytesIO(row["bytes"]), dtype="float32"); x = x / (np.abs(x).max() + 1e-9) * 10 ** r.uniform(-1.6, -.2)
                pcm = np.clip(np.concatenate([quiet, x * 32767, quiet[:8000]]), -32768, 32767).astype(np.int16); hits[1] += len(x) / 57.6e6
                spec = generate_features_for_clip(pcm, step_ms=10); p = np.convolve(m.predict_spectrogram(spec), np.ones(5) / 5, "valid"); i = 0
                while i < len(p):
                    if p[i] > CUT:
                        j = i + int(np.argmax(p[i:i + 20])); end = min(len(pcm), ((j + 5) * st + int(r.integers(0, 12))) * 160 + 400)
                        sf.write(f"clips/hard{TAG}/{n:02d}-{hits[0]:05d}.wav", pcm[max(0, end - 48000):end], 16000, subtype="PCM_16"); hits[0] += 1; i = j + 60
                    else: i += 1
                k += 1
                if k % 2: yield spec[300:].astype(np.float32)
    RaggedMmap.from_generator(out_dir=f"features/libri{TAG}/training/p{n:02d}_mmap", sample_generator=gen(), batch_size=100, verbose=False)
    return hits
if __name__ == "__main__":
    os.makedirs(f"clips/hard{TAG}", exist_ok=True); os.makedirs(f"features/libri{TAG}/training", exist_ok=True)
    with ProcessPoolExecutor(14) as ex: R = list(ex.map(work, enumerate(sorted(glob.glob(SRC)))))
    print(f"MINED {sum(h[0] for h in R)} mistakes in {sum(h[1] for h in R):.1f} hours", flush=True)

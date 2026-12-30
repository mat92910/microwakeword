# Speech and noise as features: bank/train (to learn and mine from), bank/dev (to tune on), bank/test (final exam only)
import sys, glob, os, random, numpy as np, pyarrow.parquet as pq
from concurrent.futures import ProcessPoolExecutor
from common import *
def work(a):
    out, f, level = a; r = np.random.default_rng(abs(hash(f)) % 2**32); h = [0.]
    if os.path.exists(out + "/data.ninja"): return out, 0
    def gen():
        buf = []; n = 0
        P = pq.ParquetFile(f, pre_buffer=False)
        for g in range(P.num_row_groups):      # one group at a time: some files are 2.8 GB
            for row in (v.as_py() for v in P.read_row_group(g, columns=["audio"]).column(0)):
                try: x = load(row["bytes"])
                except Exception: continue
                x = x / (np.abs(x).max() + 1e-6) * 10 ** r.uniform(*level); buf.append(x); n += len(x)
                if n > 16000 * 60:      # minute-long pieces, so the features settle as they would on a device that is always listening
                    y = np.concatenate(buf); h[0] += len(y) / 57.6e6; yield feat(to16(y + r.normal(0, 4e-4, len(y)))); buf, n = [], 0
    write(out, gen(), 20); return out, h[0]
if __name__ == "__main__":
    J = []; L = (-1.5, -.15)
    for f in sorted(glob.glob("dl/libri100/*.parquet") + glob.glob("dl/libri360/*.parquet") + glob.glob("dl/libri500/*.parquet")): J.append((f"bank/train/speech-{f.split('/')[1]}-{os.path.basename(f)[:-8]}", f, L))
    for f in sorted(glob.glob("dl/audioset_train/*.parquet") + ["dl/audioset08.parquet"]): J.append((f"bank/train/noise-{os.path.basename(f)[:-8]}", f, L))
    for d in ("dev", "test"):
        for f in sorted(glob.glob(f"dl/{d}/*.parquet")): J.append((f"bank/{d}/speech-{os.path.basename(f)[:-8]}", f, (-1., -.3)))
        for f in sorted(glob.glob(f"dl/{d}_noise/*.parquet")): J.append((f"bank/{d}/noise-{os.path.basename(f)[:-8]}", f, (-1., -.3)))
    with ProcessPoolExecutor(int(sys.argv[1])) as ex: R = list(ex.map(work, J))
    for k in ("train/speech", "train/noise", "dev/speech", "dev/noise", "test/speech", "test/noise"): print("BANK", k, f"{sum(h for o, h in R if 'bank/' + k in o):.1f} h", flush=True)

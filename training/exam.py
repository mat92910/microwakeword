# python exam.py <dev|test> name=model.tflite:phrase:window[:cutoff] ...   runs the real int8 streaming models, the way ESPHome does
import json, sys
from common import *
from concurrent.futures import ProcessPoolExecutor
from mmap_ninja.ragged import RaggedMmap
KINDS = ("quiet", "noisy", "loud", "command", "command-noisy")
_M, _R = {}, {}
def mm(p):
    if p not in _R: _R[p] = RaggedMmap(p)
    return _R[p]
class Stream:
    def __init__(self, path):
        from ai_edge_litert.interpreter import Interpreter
        self.i = Interpreter(model_path=path, num_threads=1); self.i.allocate_tensors(); a, b = self.i.get_input_details()[0], self.i.get_output_details()[0]
        self.a, self.b, self.n, (self.s, self.z) = a["index"], b["index"], int(a["shape"][1]), a["quantization"]; self.quiet = None
    def __call__(self, u):
        q = np.clip(np.round(u.astype(np.float32) * SCALE / self.s + self.z), -128, 127).astype(np.int8); o = []
        for k in range(self.n, len(q) + 1, self.n): self.i.set_tensor(self.a, q[None, k - self.n:k]); self.i.invoke(); o.append(self.i.get_tensor(self.b)[0, 0])
        return np.array(o, dtype=np.float32) / 255
def job(a):
    path, w, src, lo, hi = a
    if path not in _M: _M[path] = Stream(path)
    f = _M[path]; m = mm(src); clips = src.startswith("eval/"); out = []
    if f.quiet is None: f.quiet = feat(to16(np.random.default_rng(3).normal(0, .001, 64000)))
    f(f.quiet)
    for i in range(lo, min(hi, len(m))):
        if clips: f(f.quiet)
        p = f(np.asarray(m[i])); s = np.convolve(p, np.ones(w) / w, "valid")
        if clips: out.append(float(s.max()))
        else:   # peaks at least 2 s apart
            g = int(200 / f.n); k = 0; pk = []
            while k < len(s):
                if s[k] > .2: j = k + int(np.argmax(s[k:k + g])); pk.append(float(s[j])); k = j + g
                else: k += 1
            out.append((len(m[i]) / 360000, pk))
    return path, src, out
def run(split, models, procs=22):
    J = []
    for name, path, ph, w in models:
        S = [f"eval/{split}/{ph}/{k}_mmap" for k in KINDS] + sorted(glob.glob(f"bank/{split}/*_mmap") or glob.glob(f"bank/{split}/*"))
        for s in S: n = len(RaggedMmap(s)); c = 40 if s.startswith("eval/") else 12; J += [(path, w, s, i, i + c) for i in range(0, n, c)]
    R = {}
    with ProcessPoolExecutor(procs) as ex:
        for path, src, out in ex.map(job, J, chunksize=2): R.setdefault(path, {}).setdefault(src, []).extend(out)
    res = {}
    for name, path, ph, w in models:
        r = R[path]; d = {k: np.array(r[f"eval/{split}/{ph}/{k}_mmap"]) for k in KINDS}
        for t in ("speech", "noise"): x = [y for s, o in r.items() if f"bank/{split}/{t}" in s for y in o]; d[t] = (sum(h for h, _ in x), np.array(sorted((v for _, p in x for v in p), reverse=True)))
        res[name] = d
    return res
def row(d, c): return [float((d[k] > c).mean()) for k in KINDS] + [float((d[t][1] > c).sum() / d[t][0]) for t in ("speech", "noise")]
def show(name, d, cuts, mark=None):
    print(f"\n== {name}   ({d['speech'][0]:.1f} h speech, {d['noise'][0]:.1f} h household, {len(d['quiet'])} clips per column)\ncutoff " + "".join(f"{k:>15}" for k in KINDS) + "   false/h speech  household")
    for c in cuts: r = row(d, c); print(f"{c:.3f}{'*' if mark == c else ' '} " + "".join(f"{x:15.1%}" for x in r[:5]) + f"{r[5]:17.2f}{r[6]:11.2f}")
if __name__ == "__main__":
    M = []; C = {}
    for a in sys.argv[2:]:
        n, v = a.split("="); p = v.split(":"); M.append((n, p[0], p[1], int(p[2]))); C[n] = float(p[3]) if len(p) > 3 else None
    R = run(sys.argv[1], M)
    for n in R: show(n, R[n], sorted({.5, .7, .8, .85, .9, .95, .97, .98, .99} | ({C[n]} if C[n] else set())), C[n])
    os.makedirs("logs", exist_ok=True); json.dump({n: {"cutoff": C[n], "row": row(R[n], C[n] or .9), "speech": R[n]["speech"][1].tolist()[:400], "noise": R[n]["noise"][1].tolist()[:400], "hours": [R[n]["speech"][0], R[n]["noise"][0]]} for n in R}, open(f"logs/exam-{sys.argv[1]}.json", "w"))

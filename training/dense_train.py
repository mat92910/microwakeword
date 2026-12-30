# python dense_train.py <name> <ok|hey> <steps> [init.pt]     dense training on what the satellite itself measures, with the hardest sounds of the whole library mined on the way
import json, multiprocessing as mp, sys, time
from multiprocessing import shared_memory
from common import *
from mmap_ninja.ragged import RaggedMmap
name, phrase, STEPS = sys.argv[1], sys.argv[2], int(sys.argv[3]); INIT = sys.argv[4] if len(sys.argv) > 4 else None
E = os.environ.get; P, N = 160, 480; T = 320; W = int(E("WORKERS", 7)); SLOTS = W * 3; TH = int(E("THREADS", 12)); LAM = float(E("LAM", 3)); MINE = int(E("MINE", 1500)); LR = float(E("LR", 2e-3)); ctx = mp.get_context("fork")
class Src:
    def __init__(s, pats):
        s.m = [RaggedMmap(p) for q in pats for p in sorted(glob.glob(q))]; s.n = [np.asarray(m.shapes)[:, 0].astype(np.int64) for m in s.m]
        s.id = np.concatenate([np.full(len(n), i, np.int32) for i, n in enumerate(s.n)]); s.item = np.concatenate([np.arange(len(n), dtype=np.int32) for n in s.n]); s.len = np.concatenate(s.n); s.cum = np.cumsum(s.len)
    def cut(s, k, a, out):
        x = s.m[s.id[k]][int(s.item[k])]; a = int(min(max(a, 0), max(0, len(x) - T))); x = np.asarray(x[a:a + T]); x = x if x.dtype == np.uint16 else np.round(x / SCALE); out[:T - len(x)] = 0; out[T - len(x):] = x
    def rand(s, r, out): k = int(np.searchsorted(s.cum, r.integers(s.cum[-1]), side="right")); s.cut(k, r.integers(0, max(1, s.len[k] - T + 1)), out)
POS = Src([f"features2/{phrase}/*_mmap"]); PHR = Src(["features2/neg/*_mmap", "features/hard/training/*_mmap", "features/hard2/training/*_mmap"])
SP = Src(["bank/train/speech-*", "neg/speech/training/*_mmap", "neg/dinner_party/training/*_mmap"]); NO = Src(["bank/train/noise-*", "neg/no_speech/training/*_mmap"]); BANK = Src(["bank/train/*"])
HARD = f"/dev/shm/hard-{name}-{os.getpid()}.npy"; ver = ctx.Value("i", 0); free, ready = ctx.SimpleQueue(), ctx.SimpleQueue(); mem = [shared_memory.SharedMemory(create=True, size=(P + N) * T * 40 * 2) for _ in range(SLOTS)]
def view(i): return np.ndarray((P + N, T, 40), np.uint16, mem[i].buf)
def worker(seed):
    r = np.random.default_rng([seed, int(time.time())]); have, hard = 0, None; os.nice(2)
    while True:
        i = free.get(); x = view(i)
        if ver.value != have: have = ver.value; hard = np.load(HARD)
        for j in range(P): POS.cut(int(r.integers(len(POS.len))), 10**9, x[j])
        nh = 200 if hard is not None and len(hard) else 0; nph = 110; nsp = (N - nh - nph) * 2 // 3
        for j in range(N):
            o = x[P + j]
            if j < nph: k = int(r.integers(len(PHR.len))); PHR.cut(k, 10**9, o)
            elif j < nph + nh: k, f = hard[int(len(hard) * r.random() ** 1.6)]; BANK.cut(int(k), int(f) - int(r.integers(170, 315)), o)
            elif j < nph + nh + nsp: SP.rand(r, o)
            else: NO.rand(r, o)
        for j in range(P + N):
            if r.random() < .6: a, n = r.integers(T - 10), r.integers(1, 7); x[j, a:a + n] = 0
            if r.random() < .6: a, n = r.integers(36), r.integers(1, 4); x[j, :, a:a + n] = 0
        ready.put(i)
procs = [ctx.Process(target=worker, args=(s,), daemon=True) for s in range(W)]
for i in range(SLOTS): free.put(i)
for p in procs: p.start()
import torch, torch.nn as nn, torch.nn.functional as F
torch.set_num_threads(TH); torch.manual_seed(int(E("SEED", 1)))
class Net(nn.Module):
    """The layout of the official Okay Nabu: 1.6 s of sound in, one probability every 30 ms out"""
    def __init__(s, c=int(E("WIDTH", 64)), mix=((3,), (5, 9), (7, 13), (9, 15), (17,))):
        super().__init__(); s.mix = mix; s.c1 = nn.Conv1d(40, c, 5, 3, bias=False); s.dw = nn.ModuleList(nn.ModuleList(nn.Conv1d(c // len(k), c // len(k), q, groups=c // len(k)) for q in k) for k in mix)
        s.pw = nn.ModuleList(nn.Conv1d(c, c, 1, bias=False) for _ in mix); s.bn = nn.ModuleList(nn.BatchNorm1d(c, eps=1e-3, momentum=.02) for _ in mix); s.out = nn.Conv1d(c, 1, 1); nn.init.constant_(s.out.bias, -3.)
    def forward(s, x):
        x = F.relu(s.c1(x))
        for d, p, b in zip(s.dw, s.pw, s.bn): y = [f(g) for f, g in zip(d, x.chunk(len(d), 1))]; n = y[-1].shape[2]; x = F.relu(b(p(torch.cat([g[:, :, -n:] for g in y], 1))))
        return s.out(x)[:, 0]
net = Net(); ema = Net()
if INIT: net.load_state_dict(torch.load(INIT))
ema.load_state_dict(net.state_dict()); ema.eval()
for p in ema.parameters(): p.requires_grad_(False)
opt = torch.optim.AdamW(net.parameters(), LR, betas=(.9, .99), weight_decay=1e-3); warm = 300; sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(1, (i + 1) / warm) * (.01 + .99 * .5 * (1 + np.cos(np.pi * min(1, i / STEPS)))))
smooth = lambda z: F.avg_pool1d(torch.sigmoid(z)[:, None], 5, 1)[:, 0]
@torch.no_grad()
def scan(src, thr, gap=66, bs=12):
    """[(clip, frame, score)] of everything above thr, at least 2 s apart, and the hours scanned"""
    order = np.argsort(src.len); out = []; ema.eval()
    for b in range(0, len(order), bs):
        ks = order[b:b + bs]; n = int(src.len[ks].max())
        if n < 170: continue
        X = np.zeros((len(ks), n, 40), np.float32)
        for q, k in enumerate(ks): x = src.m[src.id[k]][int(src.item[k])]; X[q, :len(x)] = np.asarray(x, np.float32) * (SCALE if x.dtype == np.uint16 else 1)
        s = smooth(ema(torch.from_numpy(X).transpose(1, 2))); mx = F.max_pool1d(s[:, None], 2 * gap // 2 + 1, 1, gap // 2)[:, 0]
        for q, t in zip(*torch.where((s >= mx) & (s > thr))): out.append((int(ks[q]), 161 + 3 * (int(t) + 4), float(s[q, t])))
    return out, src.len.sum() / 360000
KIND = ("quiet", "noisy", "loud", "command", "command-noisy"); DP = {k: RaggedMmap(f"eval/dev/{phrase}/{k}_mmap") for k in KIND}; DS, DN = Src(["bank/dev/speech-*"]), Src(["bank/dev/noise-*"])
@torch.no_grad()
def dev():
    rec = {k: np.array([float(smooth(ema(torch.from_numpy(np.asarray(x, np.float32) * SCALE).T[None])).max()) for x in m]) for k, m in DP.items()}; (a, ha), (b, hb) = scan(DS, .3), scan(DN, .3); a, b = (np.array(sorted([v for *_, v in q], reverse=True) + [.3] * 9) for q in (a, b)); t = {}
    for n in (0, 1, 2, 4, 8): c = max(a[n], b[min(n // 2, 2)], .5); t[n] = [round(float((rec[k] > c).mean()), 3) for k in KIND] + [round(float(c), 3)]
    return float(np.mean([np.mean(t[n][:5]) for n in (0, 1, 2, 4)])), t, ha, hb
os.makedirs(f"runs/{name}", exist_ok=True); log = open(f"runs/{name}/log.txt", "a"); say = lambda *a: (print(*a, flush=True), print(*a, file=log, flush=True))
say(f"{name}: '{phrase}' {len(POS.len)} positives, {SP.len.sum() / 360000:.0f} h speech, {NO.len.sum() / 360000:.0f} h noise, {len(PHR.len)} look-alikes, {sum(p.numel() for p in net.parameters())} weights"); best = -1; t0 = time.time(); acc = []; wait = 0.; busy = 0.
try:
    for step in range(1, STEPS + 1):
        q = time.time(); i = ready.get(); x = torch.from_numpy(view(i).astype(np.float32)) * SCALE; free.put(i); wait += time.time() - q; q = time.time(); net.train()
        z = net(x.transpose(1, 2)); s = smooth(z); lp = -torch.log(s[:P, -10:].amax(1) + 1e-5); ln = -torch.log(1 - s[P:].amax(1) + 1e-5); loss = lp.mean() + LAM * ln.mean() + .3 * F.softplus(z[P:]).mean()
        opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 5.); opt.step(); sched.step(); d = min(.999, step / (step + 50)); busy += time.time() - q
        with torch.no_grad():
            for a, b in zip(ema.state_dict().values(), net.state_dict().values()): a.lerp_(b, 1 - d) if a.is_floating_point() else a.copy_(b)
        acc.append((float(lp.mean()), float(ln.mean())))
        if step % 500 == 0: say(f"step {step} pos {np.mean([a for a, _ in acc[-500:]]):.3f} neg {np.mean([b for _, b in acc[-500:]]):.3f}  {time.time() - t0:.0f} s  data wait {wait:.0f} s, compute {busy:.0f} s")
        if step % MINE == 0 or step == STEPS:
            q = time.time(); h, hours = scan(BANK, .02); h.sort(key=lambda v: -v[2]); np.save(HARD + ".tmp.npy", np.array([(a, b) for a, b, _ in h[:30000]], np.int64).reshape(-1, 2)); os.replace(HARD + ".tmp.npy", HARD); ver.value += 1; tm = time.time() - q
            v, t, ha, hb = dev(); say(f"  mined {hours:.0f} h in {tm:.0f} s: {sum(x[2] > .9 for x in h) / hours:.2f}/h over 0.9, {sum(x[2] > .5 for x in h) / hours:.2f}/h over 0.5 | dev {v:.4f}  " + "  ".join(f"[{n} false: {t[n]}]" for n in (0, 1, 4)))
            torch.save(ema.state_dict(), f"runs/{name}/last.pt")
            if v > best: best = v; torch.save(ema.state_dict(), f"runs/{name}/best.pt")
    say(f"DONE {name} best dev {best:.4f} in {time.time() - t0:.0f} s")
finally:
    for p in procs: p.terminate()
    for m in mem: m.close(); m.unlink()
    for f in (HARD,): os.path.exists(f) and os.remove(f)

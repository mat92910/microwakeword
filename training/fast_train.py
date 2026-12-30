"""microwakeword.model_train_eval, with the same arguments and the same maths, but without the waiting:
  - batches are prepared by several processes instead of between the training steps
  - the validation sets are loaded once instead of at every evaluation
Set WORKERS to change the number of processes (default 10)."""
import multiprocessing as mp, os, random, resource, runpy, sys, time
from multiprocessing import shared_memory
import numpy as np, yaml
import microwakeword.data as data  # imports TensorFlow but runs nothing with it: the workers below must be forked before it starts its threads

_, hard = resource.getrlimit(resource.RLIMIT_NOFILE); resource.setrlimit(resource.RLIMIT_NOFILE, (hard, hard))  # every data set is several open files
WORKERS = int(os.environ.get("WORKERS", 10)); SLOTS = WORKERS * 3
cfg_path = sys.argv[sys.argv.index("--training_config") + 1]; cfg = yaml.safe_load(open(cfg_path)); training = sys.argv[sys.argv.index("--train") + 1] == "1"
KEYS = ("time_mask_max_size", "time_mask_count", "freq_mask_max_size", "freq_mask_count")
Real = data.FeatureHandler; ctx = mp.get_context("fork")
_real_get = Real.get_data


class Prefetch:
    """Processes that fill shared memory slots with training batches."""

    def __init__(self, handler, batch, length, policy):
        self.key = (batch, length, policy); self.shape = (batch, length, 40)
        one = int(np.prod(self.shape)) * 4 + batch * 16
        self.mem = [shared_memory.SharedMemory(create=True, size=one) for _ in range(SLOTS)]
        self.free, self.ready = ctx.SimpleQueue(), ctx.SimpleQueue()
        for i in range(SLOTS): self.free.put(i)
        self.procs = [ctx.Process(target=self.work, args=(handler, i), daemon=True) for i in range(WORKERS)]
        for p in self.procs: p.start()

    def views(self, i):
        b = self.shape[0]; n = int(np.prod(self.shape)); m = self.mem[i].buf
        return np.ndarray(self.shape, np.float32, m), np.ndarray(b, np.float64, m, n * 4), np.ndarray(b, np.float64, m, n * 4 + b * 8)

    def work(self, handler, seed):
        s = int.from_bytes(os.urandom(4), "little") + seed; random.seed(s); np.random.seed(s % 2**32); os.nice(1)
        batch, length, policy = self.key
        while True:
            i = self.free.get(); out = self.views(i)
            for v, x in zip(out, _real_get(handler, "training", batch, length, "default", dict(policy))): v[:] = x
            self.ready.put(i)

    def next(self):
        i = self.ready.get(); r = tuple(np.array(v) for v in self.views(i)); self.free.put(i); return r

    def close(self):
        for p in self.procs: p.terminate()
        for m in self.mem:
            m.close(); m.unlink()


class Handler(Real):
    cache = {}
    def get_data(self, mode, batch_size, features_length, truncation_strategy="default", augmentation_policy=None):
        if mode == "training":
            p = tuple(sorted((augmentation_policy or {}).items())); key = (batch_size, features_length, p)
            if PRE is not None and PRE.key == key: return PRE.next()
            return _real_get(self, mode, batch_size, features_length, truncation_strategy, *([augmentation_policy] if augmentation_policy else []))  # the odd one out: 500 examples for the conversion to int8
        key = (mode, features_length, truncation_strategy)
        if key not in self.cache:
            a = (self, mode, batch_size, features_length, truncation_strategy); self.cache[key] = _real_get(*a) if augmentation_policy is None else _real_get(*a, augmentation_policy)
        return self.cache[key]


PRE = None
if __name__ == "__main__":
    if training:
        # The batch shape is only known to the trainer. Ask it once in a child that is thrown away, then fork the real workers from this clean process.
        r, w = ctx.Pipe(False)
        def ask():
            class Stop(Real):
                def __init__(self, config): w.send((config, None))
                def get_data(self, mode, batch_size, features_length, truncation_strategy="default", augmentation_policy=None): w.send((None, (batch_size, features_length, tuple(sorted(augmentation_policy.items()))))); os._exit(0)
                def get_mode_duration(self, m): return 1.0
                def get_mode_size(self, m): return 1
            data.FeatureHandler = Stop; sys.stdout = open(os.devnull, "w"); c = dict(cfg); c["train_dir"] = f"/tmp/fast-ask-{os.getpid()}"; f = c["train_dir"] + ".yaml"; yaml.dump(c, open(f, "w")); sys.argv[sys.argv.index("--training_config") + 1] = f
            sys.argv[0] = "x"; runpy.run_module("microwakeword.model_train_eval", run_name="__main__")
        q = ctx.Process(target=ask); q.start(); full, key = None, None
        while key is None:
            if not r.poll(180): raise SystemExit("could not learn the batch shape from the trainer")
            a, b = r.recv(); full = a or full; key = b
        q.join(); full["train_dir"] = cfg["train_dir"]
        for n in KEYS: assert len(set(cfg[n])) == 1, f"{n} changes between phases, which fast_train does not support"
        t = time.time(); HANDLER = Real(full); PRE = Prefetch(HANDLER, *key); print(f"fast_train: {WORKERS} processes prepare batches of {key[:2]}, index loaded in {time.time() - t:.0f} s", flush=True)
        Handler.__init__ = lambda self, config: self.__dict__.update(HANDLER.__dict__)
    data.FeatureHandler = Handler
    try: sys.argv[0] = "microwakeword.model_train_eval"; runpy.run_module("microwakeword.model_train_eval", run_name="__main__")
    finally:
        if PRE: PRE.close()

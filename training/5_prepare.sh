#!/usr/bin/env bash
# 5. "Hey GLaDOS" voices, look-alikes, test clips, and all speech and noise as features. Needs the clips of 2_voices.sh.
set -u; cd "$(dirname "$0")"; . venv/bin/activate
export PYTHONPATH=$PWD:$PWD/piper-sample-generator HF_HOME=$PWD/.hf TF_CPP_MIN_LOG_LEVEL=3 PYTHONWARNINGS=ignore
q(){ grep -v "^I0000\|^WARN\|XNNPACK\|Warning\|logarithmic\|DEBUG\|INFO"; }
mkdir -p clips/ok clips/hey clips/neg2 logs; for d in clips/pos/*; do ln -sfn "../pos/$(basename "$d")" "clips/ok/$(basename "$d")"; done
python - <<'P'
import glob, os, subprocess, pyarrow.parquet as pq
from concurrent.futures import ProcessPoolExecutor
def conv(a): return subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", "pipe:0", "-ac", "1", "-ar", "16000", "-sample_fmt", "s16", a[1]], input=a[0]).returncode
with ProcessPoolExecutor(24) as ex:
    for d, src, step in (("train", "dl/audioset_train/*.parquet", 2), ("dev", "dl/dev_noise/*.parquet", 3), ("test", "dl/test_noise/*.parquet", 4)):
        os.makedirs("noise/" + d, exist_ok=True); n = 0
        for f in sorted(glob.glob(src)):
            for b in pq.ParquetFile(f).iter_batches(batch_size=200, columns=["audio"]):
                rows = [r["bytes"] for r in b.column(0).to_pylist()][::step]; list(ex.map(conv, [(r, f"noise/{d}/{n + i}.wav") for i, r in enumerate(rows)])); n += len(rows)
        for w in glob.glob(f"noise/{d}/*.wav"):
            if os.path.getsize(w) < 64000: os.remove(w)
        print("NOISE", d, len(os.listdir("noise/" + d)), flush=True)
P
gen(){ OMP_NUM_THREADS=5 python -m piper_sample_generator "$4" --model models/generator.pt --max-samples "$3" --batch-size 50 --max-speakers 800 --length-scales 0.7 0.8 0.9 1.0 1.15 1.3 --noise-scales 0.5 0.667 0.8 0.98 --noise-scale-ws 0.6 0.8 0.98 --slerp-weights 0.2 0.35 0.5 --output-dir clips/$1/$2 $5 >/dev/null 2>logs/gen-$1-$2.err || echo "FAIL $1/$2 $(tail -1 logs/gen-$1-$2.err)"; }; export -f gen
{ cat <<'P' | awk -F'|' '{printf "gen hey %s %s \"%s\" --phoneme-input\n",$1,$2,$3}'
ohss|11000|hˈeɪ ɡlˈædoʊs.
ohss2|5000|hˌeɪ ɡlˈædˌoʊs.
oss|3500|hˈeɪ ɡlˈædɔs.
ahss|3000|hˈeɪ ɡlˈædɑːs.
uhss|2000|hˈeɪ ɡlˈædəs.
pause|1500|hˈeɪ, ɡlˈædoʊs.
P
i=0; while read -r l; do i=$((i+1)); echo "gen neg2 h$i 260 \"$l\""; done <<'P'
Hey, glad you asked.
Hey, glad to help.
Hey, glad to.
Hey, glad it works.
Hey, gladly.
Hey, glasses.
Hey, glass is fine.
Hey, Gladys.
Hey, gladiator.
Hey, close the door.
Hey, that was close.
Hey, that's it.
Hey, let's go.
Hey, ladies.
Hey, last one.
Hey, class.
Hey, glow.
Hey, got it.
Hey, got those.
Hey, grab those.
Hey, good morning.
Hey, goddess.
Hey, Alexa.
Hey, Carlos.
Hey, Marcos.
Hey, Dallas.
Hey, Atlas.
Hey, add those.
Hey, dad knows.
Hey, dad does.
Hey, bad dose.
Hey, black coats.
Hey, clouds.
Hey, blood dose.
Hey, how are you?
Hey, look at this.
Hey, what's up?
Hey you.
Hey there.
Hey.
Hey, hey.
Hey, guys.
Hey, boss.
Hey, bagels.
Hey, tacos.
Hey, shadows.
Hey, windows.
They glad those up.
Play glad songs.
Say glasses.
They had those.
Eight glasses.
A glad dose.
Today, glad to.
The hay glows.
Way glad, though.
Okay, play the last song.
He's glad those are gone.
I had those glasses.
We had a lot of those.
Lad knows best.
P
} > gen2.list
( xargs -a gen2.list -d '\n' -P 3 -I{} bash -c '{}'; echo "CLIPS hey $(find clips/hey -name '*.wav' | wc -l) neg2 $(find clips/neg2 -name '*.wav' | wc -l) $(date +%T)" ) &
( OMP_NUM_THREADS=1 python voices2.py 6 2>&1 | q ) & 
( OMP_NUM_THREADS=1 python bank.py 8 2>&1 | q; date +%T ) &
wait
one(){ OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 "$@"; }
for k in ok hey neg; do for d in $(seq 0 19); do echo "$k $d"; done; done | one xargs -P 26 -L1 python pos.py 2>&1 | q | grep -vc "^OK"
echo "PREPARED $(ls -d features2/*/*_mmap | wc -l) of 60, $(du -sh features2 bank eval | tr '\n' ' ') $(date +%T)"
OMP_NUM_THREADS=1 python - 2>&1 <<'P' | q
import glob, os, bank
from concurrent.futures import ProcessPoolExecutor
n = lambda f: os.path.basename(f)[:-8]; J = [(f"bank/train/noise-b-{n(f)}", f, (-1.5, -.15)) for f in glob.glob("dl/b_train/*")] + [(f"bank/dev/noise-b-{n(f)}", f, (-1., -.3)) for f in glob.glob("dl/b_dev/*")] + [(f"bank/test2/noise-{n(f)}", f, (-1., -.3)) for f in glob.glob("dl/b_test2/*")] + [(f"bank/test2/speech-{n(f)}", f, (-1., -.3)) for f in glob.glob("dl/b_test2s/*")]
with ProcessPoolExecutor(12) as ex: R = list(ex.map(bank.work, sorted(J)))
for k in ("train/noise-b", "dev/noise-b", "test2/noise", "test2/speech"): print("BANK", k, round(sum(h for o, h in R if "bank/" + k in o), 1), "h", flush=True)
P

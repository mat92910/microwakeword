#!/usr/bin/env bash
# 4. More speech, household noise and voices, plus separate recordings for tuning and for the final test. About 95 GB.
set -u; cd "$(dirname "$0")"; . venv/bin/activate; export PYTHONPATH=$PWD/piper-sample-generator HF_HOME=$PWD/.hf TF_CPP_MIN_LOG_LEVEL=3
H=https://huggingface.co/datasets; get(){ [ -s "$2" ] || { mkdir -p "$(dirname "$2")"; curl -fsSL --retry 5 -o "$2.part" "$1" && mv "$2.part" "$2"; } || echo "FAIL $1"; }; export -f get; export H
python - <<'P' > dl.list
import json, urllib.request as u
def ls(p): return [x["path"] for x in json.load(u.urlopen("https://huggingface.co/api/datasets/openslr/librispeech_asr/tree/main/all/" + p, timeout=30)) if x["path"].endswith(".parquet")]
R = "https://huggingface.co/datasets/openslr/librispeech_asr/resolve/main/"
for s, d, n in (("validation.other", "dl/dev", 99), ("test.other", "dl/dev", 99), ("validation.clean", "dl/test", 99), ("test.clean", "dl/test", 99), ("train.other.500", "dl/libri500", 20), ("train.clean.360", "dl/libri360", 8)):
    for p in ls(s)[:n]: print(R + p, f"{d}/{s}-{p.split('/')[-1]}")
A = "https://huggingface.co/datasets/agkphysics/AudioSet/resolve/main/data/"
for i in range(0, 8): print(A + f"bal_train/{i:02d}.parquet", f"dl/audioset_train/{i:02d}.parquet")
for i, d in ((0, "dev_noise"), (1, "dev_noise"), (2, "test_noise"), (3, "test_noise"), (4, "test_noise")): print(A + f"eval/{i:02d}.parquet", f"dl/{d}/{i:02d}.parquet")
V = "https://huggingface.co/rhasspy/piper-voices/resolve/main/"
idx = json.load(u.urlopen(V + "voices.json", timeout=30)); held = {"vctk", "arctic", "l2arctic", "aru", "libritts", "libritts_r"}
for k, v in idx.items():
    if v["language"]["family"] == "en" and v["name"] not in held and v["quality"] in ("medium", "high"):
        for f in v["files"]:
            if f.endswith((".onnx", ".onnx.json")): print(V + f, f"voices_train/{f.split('/')[-1]}")
P
wc -l < dl.list; xargs -a dl.list -P 6 -L1 bash -c 'get "$0" "$1"'; echo "DOWNLOADED $(date +%T) $(du -sch dl/dev dl/test dl/libri500 dl/audioset_train dl/dev_noise dl/test_noise voices_train | tail -1 | cut -f1)"; ls voices_train/*.onnx | wc -l
python - > dl2.list <<'P'
import json, urllib.request as u
def ls(r, p): return sorted(x["path"] for x in json.load(u.urlopen(f"https://huggingface.co/api/datasets/{r}/tree/main/{p}?limit=1000", timeout=30)) if x["path"].endswith(".parquet"))
A, L = "agkphysics/AudioSet", "openslr/librispeech_asr"; R = lambda r, p: f"https://huggingface.co/datasets/{r}/resolve/main/{p}"
ev, un, sp = ls(A, "data/eval"), ls(A, "data/unbal_train"), ls(L, "all/train.clean.360"); import sys; print(len(ev), len(un), len(sp), file=sys.stderr)
for p in un[::max(1, len(un) // 24)][:24]: print(R(A, p), "dl/b_train/unbal-" + p.split("/")[-1])          # to learn from
for p in ev[5:9]: print(R(A, p), "dl/b_dev/eval-" + p.split("/")[-1])                                     # to tune on
for p in ev[-6:]: print(R(A, p), "dl/b_test2/eval-" + p.split("/")[-1])                                   # new final test, never touched before
for p in sp[-4:]: print(R(L, p), "dl/b_test2s/libri-" + p.split("/")[-1])
P
xargs -a dl2.list -P 8 -L1 bash -c 'get "$0" "$1"'; echo "DOWNLOADED $(du -sch dl/b_* | tail -1 | cut -f1)"

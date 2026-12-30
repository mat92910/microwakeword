#!/usr/bin/env bash
# 6. Train both phrases side by side: a first run, then a second one that starts from it. Compared on the tuning recordings, then the final test.
set -u; cd "$(dirname "$0")"; . venv/bin/activate; export PYTHONPATH=$PWD TF_CPP_MIN_LOG_LEVEL=3 PYTHONWARNINGS=ignore
q(){ grep -v "^I0000\|WARN\|XNN\|^INFO\|^$"; }
run(){ OMP_NUM_THREADS=1 WORKERS=5 THREADS=8 "$@" 2>&1 | q | grep "DONE\|rror"; }
for p in ok hey; do ( MINE=1000 run python dense_train.py $p-a $p 8000; MINE=750 LR=1e-3 SEED=2 run python dense_train.py $p-b $p 6000 runs/$p-a/best.pt ) & done; wait
for p in ok hey; do python convert.py runs/$p-b/best.pt $p-glados.tflite 2>&1 | q; done
export OMP_NUM_THREADS=1; ln -sfn test eval/test2       # test2: the same wake phrase clips, with new speech and noise
M="ok-glados=ok-glados.tflite:ok:5:0.95 hey-glados=hey-glados.tflite:hey:5:0.95 okay-nabu=baseline/nabu.tflite:nabu:5:0.85"
python exam.py dev $M 2>&1 | q       # choose cutoffs here
python exam.py test2 $M 2>&1 | q     # and look at this once

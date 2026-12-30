#!/usr/bin/env bash
# 3. Train twice: version 1, then version 2 with what fooled version 1 added as "not the wake word".
#    The last weights are used: they had fewer false wakes than the snapshot the trainer scores best.
set -uo pipefail; cd "$(dirname "$0")"; . venv/bin/activate
export TF_CPP_MIN_LOG_LEVEL=3 PYTHONWARNINGS=ignore
one(){ OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 "$@"; }
train(){ # name steps
    python make_config.py "$1" "$2"
    python fast_train.py --training_config "$1.yaml" --train 1 --restore_checkpoint 0 \
        --test_tf_nonstreaming 0 --test_tflite_nonstreaming 0 --test_tflite_nonstreaming_quantized 0 --test_tflite_streaming 0 --test_tflite_streaming_quantized 1 --use_weights last_weights \
        mixednet --pointwise_filters "64,64,64,64" --repeat_in_block "1,1,1,1" --mixconv_kernel_sizes '[5],[7,11],[9,15],[23]' \
        --residual_connection "0,0,0,0" --first_conv_filters 32 --first_conv_kernel_size 5 --stride 3 > "logs/train-$1.log" 2>&1 || exit 1
    cp trained/"$1"/tflite_stream_state_internal_quant/*.tflite "ok_glados_$1.tflite"; echo "trained ok_glados_$1.tflite"
}
for d in $(seq 0 9); do for k in pos neg val_pos test_pos; do echo "$k $d"; done; done | one xargs -P "$(( $(nproc) * 2 / 3 ))" -L1 python features.py
train v1 25000,15000,10000
one python mine.py ok_glados_v1.tflite 0.5
seq 0 9 | one xargs -P 10 -I{} python features.py hard {}
train v2 30000,20000,10000
PROCS=$(( $(nproc) * 2 / 3 )) one python evalmodel.py v2=ok_glados_v2.tflite:0.9:5:ok v1=ok_glados_v1.tflite:0.9:5:ok okay-nabu=baseline/nabu.tflite:0.85:5:nabu | tee results.txt

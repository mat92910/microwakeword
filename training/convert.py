# python convert.py runs/x/best.pt out.tflite     PyTorch weights -> the microWakeWord Keras model -> streaming int8 model for ESPHome
import argparse, os, shutil, subprocess, sys, yaml
import numpy as np
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
src, out = sys.argv[1:3]; W = os.environ.get("WIDTH", "64"); ARCH = dict(pointwise_filters=",".join([W] * 5), repeat_in_block="1,1,1,1,1", mixconv_kernel_sizes="[3],[5,9],[7,13],[9,15],[17]", residual_connection="0,0,0,0,0", first_conv_filters=int(W), first_conv_kernel_size=5, stride=3, spatial_attention=0, pooled=0, max_pool=0)
import torch, tensorflow as tf, microwakeword.mixednet as mx
sd = {k: v.numpy() for k, v in torch.load(src, map_location="cpu").items()}; L = 2 + mx.spectrogram_slices_dropped(argparse.Namespace(**ARCH)); assert L == 162, L  # 161 are used; the converter wants a multiple of the stride
model = mx.model(argparse.Namespace(**ARCH), (L, 40), 1); conv, dw, bn, dense = [], [], [], []
def walk(ls):
    for l in ls:
        c = getattr(l, "cell", None)
        if isinstance(c, tf.keras.layers.Conv2D): conv.append(c)
        elif isinstance(l, tf.keras.layers.DepthwiseConv2D): dw.append(l)
        elif isinstance(l, tf.keras.layers.Conv2D): conv.append(l)
        elif isinstance(l, tf.keras.layers.BatchNormalization): bn.append(l)
        elif isinstance(l, tf.keras.layers.Dense): dense.append(l)
walk(model.layers); mix = [[3], [5, 9], [7, 13], [9, 15], [17]]; assert (len(conv), len(dw), len(bn), len(dense)) == (6, 8, 5, 1), (len(conv), len(dw), len(bn), len(dense))
conv[0].set_weights([sd["c1.weight"].transpose(2, 1, 0)[:, None]]); q = 0
for b, ks in enumerate(mix):
    for g, k in enumerate(ks): w = sd[f"dw.{b}.{g}.weight"]; dw[q].set_weights([w.transpose(2, 1, 0)[:, None].transpose(0, 1, 3, 2), sd[f"dw.{b}.{g}.bias"]]); q += 1
    conv[b + 1].set_weights([sd[f"pw.{b}.weight"].transpose(2, 1, 0)[:, None]]); bn[b].set_weights([sd[f"bn.{b}.{n}"] for n in ("weight", "bias", "running_mean", "running_var")])
dense[0].set_weights([sd["out.weight"][0], sd["out.bias"]])
import torch.nn.functional as F
def net(x):   # the same network, straight from the weights
    t = lambda n: torch.from_numpy(sd[n]); x = F.relu(F.conv1d(x, t("c1.weight"), stride=3))
    for b, ks in enumerate(mix):
        y = [F.conv1d(p, t(f"dw.{b}.{g}.weight"), t(f"dw.{b}.{g}.bias"), groups=p.shape[1]) for g, p in enumerate(x.chunk(len(ks), 1))]; n = y[-1].shape[2]
        x = F.relu(F.batch_norm(F.conv1d(torch.cat([v[:, :, -n:] for v in y], 1), t(f"pw.{b}.weight")), t(f"bn.{b}.running_mean"), t(f"bn.{b}.running_var"), t(f"bn.{b}.weight"), t(f"bn.{b}.bias"), eps=1e-3))
    return torch.sigmoid(F.conv1d(x, t("out.weight"), t("out.bias")))[:, 0]
from mmap_ninja.ragged import RaggedMmap
import glob; e = RaggedMmap(sorted(glob.glob("eval/dev/ok/quiet_mmap"))[0]); d = 0.
for i in range(12): x = np.asarray(e[i], np.float32)[60 + 5 * i:222 + 5 * i][None] * 0.0390625; d = max(d, abs(float(model(x, training=False)[0, 0]) - float(net(torch.from_numpy(x.transpose(0, 2, 1)))[0, -1])))
print(f"largest difference between the two versions: {d:.6f}"); assert d < 1e-3
n = "conv-" + os.path.basename(out)[:-7]; shutil.rmtree(f"trained/{n}", ignore_errors=True); os.makedirs(f"trained/{n}/logs"); model.save_weights(f"trained/{n}/best_weights.weights.h5"); model.save_weights(f"trained/{n}/last_weights.weights.h5")
f = lambda p, t, tr: dict(features_dir=p, sampling_weight=1., penalty_weight=1., truth=t, truncation_strategy=tr, type="mmap")
yaml.dump(dict(window_step_ms=10, train_dir=f"trained/{n}", batch_size=128, clip_duration_ms=60, eval_step_interval=500, training_steps=[1], learning_rates=[.001], positive_class_weight=[1], negative_class_weight=[1], time_mask_max_size=[0], time_mask_count=[0], freq_mask_max_size=[0], freq_mask_count=[0], target_minimization=.9, minimization_metric=None, maximization_metric="average_viable_recall",
    features=[f("features/pos", True, "truncate_start"), f("features/neg", False, "truncate_start"), f("neg/dinner_party", False, "random"), f("neg/dinner_party_eval", False, "split")]), open(f"trained/{n}.yaml", "w"))
a = [sys.executable, "-m", "microwakeword.model_train_eval", "--training_config", f"trained/{n}.yaml", "--train", "0", "--test_tf_nonstreaming", "0", "--test_tflite_nonstreaming", "0", "--test_tflite_nonstreaming_quantized", "0", "--test_tflite_streaming", "0", "--test_tflite_streaming_quantized", "1", "--use_weights", "best_weights", "mixednet"]
for k in ("pointwise_filters", "repeat_in_block", "mixconv_kernel_sizes", "residual_connection", "first_conv_filters", "first_conv_kernel_size", "stride"): a += ["--" + k, str(ARCH[k])]
r = subprocess.run(a, stdout=open(f"logs/{n}.log", "w"), stderr=subprocess.STDOUT); t = f"trained/{n}/tflite_stream_state_internal_quant/stream_state_internal_quant.tflite"
if r.returncode or not os.path.getsize(t): raise SystemExit("conversion failed: " + open(f"logs/{n}.log").read()[-600:])
shutil.copy(t, out); print(out, os.path.getsize(out), "bytes")

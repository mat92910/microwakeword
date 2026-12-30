#!/usr/bin/env bash
# 1. Software and data. About 17 GB of downloads. Everything stays in this folder.
set -u; B="$(cd "$(dirname "$0")" && pwd)"; cd "$B"
export UV_CACHE_DIR="$B/.uv-cache" UV_PYTHON_INSTALL_DIR="$B/.python" VIRTUAL_ENV="$B/venv"
command -v uv >/dev/null || { echo "Install uv first: https://docs.astral.sh/uv/"; exit 1; }
mkdir -p logs dl neg noise models rirs baseline; touch .trackerignore .nomedia   # keeps desktop file indexers out
H=https://huggingface.co/datasets
get(){ [ -s "$2" ] || { curl -fL --retry 5 -C - -sS -o "$2.part" "$1" && mv "$2.part" "$2"; } && echo "OK $2" || echo "FAIL $1"; }

[ -d venv ] || uv venv -q --managed-python --python 3.12 venv
[ -d microWakeWord ] || { git clone -q https://github.com/kahrendt/microWakeWord && git -C microWakeWord checkout -q 4665173; }
[ -d piper-sample-generator ] || { git clone -q https://github.com/rhasspy/piper-sample-generator && git -C piper-sample-generator checkout -q 2971426; }
# These versions matter: newer numpy breaks TensorFlow, newer torch and datasets break the tools above
uv pip install -q 'torch==2.8.*' 'torchaudio==2.8.*' 'numpy<2.4' --extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match
uv pip install -q 'audio-metadata @ git+https://github.com/whatsnowplaying/audio-metadata@d4ebb238e6a401bb1a5aaaac60c9e2b3cb30929f'
uv pip install -q -e ./microWakeWord -e ./piper-sample-generator 'audiomentations==0.42.0' 'datasets<4' 'numpy<2.4' tensorboard soundfile librosa pyarrow piper-tts && echo "OK software"

get https://github.com/rhasspy/piper-sample-generator/releases/download/v2.0.0/en_US-libritts_r-medium.pt models/generator.pt
cp piper-sample-generator/models/en_US-libritts_r-medium.pt.json models/generator.pt.json
for f in dinner_party dinner_party_eval no_speech speech; do
    get $H/kahrendt/microwakeword/resolve/main/$f.zip dl/$f.zip
    [ -d neg/$f ] || python3 -c "import zipfile; zipfile.ZipFile('dl/$f.zip').extractall('neg')"
done
for i in 08 09; do get $H/agkphysics/AudioSet/resolve/main/data/bal_train/$i.parquet dl/audioset$i.parquet; done
get $H/mchl914/fma_xsmall/resolve/main/fma_xs.zip dl/fma_xs.zip
get https://www.openslr.org/resources/12/dev-clean.tar.gz dl/dev-clean.tar.gz                      # only for testing
mkdir -p dl/libri100; for i in $(seq -w 0 13); do get $H/openslr/librispeech_asr/resolve/main/all/train.clean.100/00$i.parquet dl/libri100/00$i.parquet; done
curl -fsS "https://huggingface.co/api/datasets/davidscripka/MIT_environmental_impulse_responses/tree/main/16khz?limit=1000" \
    | python3 -c "import json,sys; [print(x['path']) for x in json.load(sys.stdin)]" \
    | while read -r p; do get $H/davidscripka/MIT_environmental_impulse_responses/resolve/main/$p "rirs/$(basename "$p")" >/dev/null; done; echo "OK rirs $(ls rirs | wc -l)"
get https://github.com/kahrendt/microWakeWord/releases/download/okay_nabu_20241226.3/okay_nabu.tflite baseline/nabu.tflite

#!/usr/bin/env bash
# 2. Synthetic voices: the wake phrase, look-alikes, held-out test voices and background noise.
set -u; cd "$(dirname "$0")"; . venv/bin/activate
export PYTHONPATH=$PWD/piper-sample-generator HF_HOME=$PWD/.hf OMP_NUM_THREADS=5
rm -rf clips heldout; mkdir -p clips/pos clips/neg heldout voices
gen(){ # kind name count text [extra]
  k=$1; n=$2; c=$3; t=$4; shift 4
  python -m piper_sample_generator "$t" --model models/generator.pt --max-samples "$c" --batch-size 50 --max-speakers 800 \
    --length-scales 0.7 0.8 0.9 1.0 1.15 1.3 --noise-scales 0.5 0.667 0.8 0.98 --noise-scale-ws 0.6 0.8 0.98 --slerp-weights 0.2 0.35 0.5 --output-dir clips/$k/$n "$@" >/dev/null 2>logs/gen-$n.err \
    && echo "OK $k/$n $(ls clips/$k/$n | wc -l)" || echo "FAIL $k/$n $(tail -1 logs/gen-$n.err)"; }
export -f gen
{
cat <<'P' | awk -F'|' '{printf "gen pos %s %s \"%s\" --phoneme-input\n",$1,$2,$3}'
ohss|12000|ˌoʊkˈeɪ ɡlˈædoʊs.
ohss2|5000|oʊkˌeɪ ɡlˈædˌoʊs.
oss|4000|ˌoʊkˈeɪ ɡlˈædɔs.
ahss|3000|ˌoʊkˈeɪ ɡlˈædɑːs.
uhss|2000|ˌoʊkˈeɪ ɡlˈædəs.
pause|2000|ˌoʊkˈeɪ, ɡlˈædoʊs.
P
i=0; while read -r line; do [ -n "$line" ] && { i=$((i+1)); echo "gen neg n$i 300 \"$line\""; }; done <<'P'
Okay, glad you asked.
Okay, glad to help.
Okay, glad to.
Okay, glad it works.
I'm so glad.
Oh, he's glad, of course.
Okay, gladly.
Okay, glasses.
Okay, glass is fine.
Okay, Gladys.
Okay, gladiator.
Okay, glacier.
Okay, close.
Okay, clothes.
Okay, close the door.
Okay, that was close.
Okay, that's it.
Okay, let's go.
Okay, let's do this.
Okay, lattes.
Okay, ladies.
Okay, last one.
Okay, class.
Okay, glow.
Okay, glue it.
Okay, got it.
Okay, got those.
Okay, grab those.
Okay, good, thanks.
Okay, Google.
Hey Google.
Hey Jarvis.
Hey Mycroft.
Okay Nabu.
Alexa.
Hey Siri.
Okay computer.
Okay.
Okay, okay.
Okay, so.
Okay, sure.
Okay, what else?
Okay, dad knows.
Okay, dad does.
Okay, add those.
Okay, add salt.
Okay, had those.
Okay, bad idea.
Okay, mad house.
Okay, Atlas.
Okay, Dallas.
Okay, Carlos.
Okay, Marcos.
Okay, Lagos.
Okay, bagels.
Okay, tacos.
Okay, avocados.
Okay, tornados.
Okay, shadows.
Okay, meadows.
Okay, windows.
Okay, kudos.
Okay, ghosts.
Okay, black dose.
Okay, flat nose.
Okay, clad in gold.
Okay, plaid coats.
Okay, glad rags.
Okay, happy those.
A cake, glad those.
Oh, Kay, glad to see you.
Okay, blood dose.
Okay, glide on.
Okay, glad does it.
The okay glass house.
Took a glad dose of it.
Joking, glad to.
Broke eight glasses.
Oakley glasses.
Okay, play Lados.
Okay, plan those.
Okay, load those.
Hey, glad you're here.
Hello, glad to meet you.
Okay, glaze those.
Okay, glossy.
Okay, gloss.
Okay, glance over there.
Okay, close those.
P
} > gen.list
( xargs -a gen.list -d '\n' -P 4 -I{} bash -c '{}'; echo "SAMPLES DONE pos $(find clips/pos -name '*.wav' | wc -l) neg $(find clips/neg -name '*.wav' | wc -l)" ) &
OMP_NUM_THREADS=1 python prep.py & wait; echo "STAGE2 DONE $(date)"

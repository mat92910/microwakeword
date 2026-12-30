# microWakeWord models

Wake words for ESPHome voice satellites, and the scripts that made them.

| Model | Phrase | For |
|---|---|---|
| [`models/ok_glados`](models/ok_glados) | OK GLaDOS | ESPHome `micro_wake_word` |
| [`models/hey_glados`](models/hey_glados) | Hey GLaDOS | ESPHome `micro_wake_word` |
| [`models/openwakeword/hey_glados`](models/openwakeword/hey_glados) | Hey GLaDOS | openWakeWord, on a server. Not for ESPHome |

## Use it

```yaml
micro_wake_word:
  models:
    - model: github://mat92910/microwakeword/models/ok_glados/ok_glados.json@main
      id: ok_glados
    - model: github://mat92910/microwakeword/models/hey_glados/hey_glados.json@main
      id: hey_glados
```

## How good is it?

Compared with the official "Okay Nabu" models, each on its own phrase. 252 clips per column from 42 synthetic voices
(US, Indian and other non-native accents), 31.1 hours of read speech (LibriSpeech) and 7.2 hours of household sound (AudioSet).
The cutoffs were chosen on other recordings, and this speech and noise was used once, for this table.

| Model | Cutoff | Heard: quiet | Noisy (10 dB) | Very noisy (3 dB) | Command straight after | Command in noise | False wakes: speech, 31.1 h | Household, 7.2 h |
|---|---|---|---|---|---|---|---|---|
| **OK GLaDOS** | 0.95 | 96% | 86% | 68% | 89% | 81% | 0 | 0 |
| **Hey GLaDOS** | 0.95 | 96% | 75% | 53% | 88% | 69% | 2 | 0 |
| Okay Nabu (20241226.3, used by Voice PE) | 0.85 | 95% | 33% | 15% | 86% | 27% | 3 | 0 |
| Okay Nabu (ESPHome model repository) | 0.97 | 85% | 44% | 18% | 80% | 42% | 0 | 0 |
| Previous OK GLaDOS from this repository | 0.97 | 91% | 74% | 48% | 81% | 64% | 9 | 2 |

- On an earlier test (10.8 h speech, 4.1 h household), OK GLaDOS had no false wakes, Hey GLaDOS had one of each kind, and both Okay Nabu models had none.
- The differences in noise are large. In quiet, and with a few false wakes either way, they are within chance.
- **Synthetic voices only.** These models also learned from synthetic voices (different ones), which may flatter them. Real voices may give a different picture.
- Lower the cutoff if it misses you, raise it if it wakes by mistake.

## Train your own

Needs Linux, [uv](https://docs.astral.sh/uv/), ffmpeg, about 250 GB of disk and 64 GB of memory. No GPU.

```sh
cd training
./1_setup.sh          # software and data, about 17 GB
./2_voices.sh         # synthetic clips
./3_train.sh          # the first kind of model. Its mistakes are used below
./4_more_data.sh      # about 95 GB more
./5_prepare.sh        # "Hey" voices, test clips, features
./6_train_dense.sh    # both phrases, about 40 minutes on a 32-thread Ryzen AI Max+ 395
```

These scripts were tidied up after the models were made and have not been run from start to finish in this form.

What `dense_train.py` does differently from the original trainer:

1. **Learns from every moment.** Each clip is scored at about 50 positions instead of one, with the averaging the satellite uses.
2. **Collects its own mistakes.** Every few minutes it scans the whole library (330 to 460 hours) and trains on what fools it most.
3. **The layout of Okay Nabu**, which listens to 1.6 seconds of sound.

It uses PyTorch. `convert.py` copies the weights into microWakeWord, checks that both give the same answers, and makes the ESPHome file.

## Credits and licences

Trained with [microWakeWord](https://github.com/kahrendt/microWakeWord) (Apache 2.0) on voices from
[piper-sample-generator](https://github.com/rhasspy/piper-sample-generator) and [Piper](https://github.com/OHF-Voice/piper1-gpl).
Data: [microWakeWord negative sets](https://huggingface.co/datasets/kahrendt/microwakeword), [LibriSpeech](https://www.openslr.org/12) (CC BY 4.0),
[AudioSet](https://huggingface.co/datasets/agkphysics/AudioSet), [FMA](https://github.com/mdeff/fma) and
[MIT room recordings](https://huggingface.co/datasets/davidscripka/MIT_environmental_impulse_responses).
Some of this data is limited to non-commercial use, so **use the model for personal, non-commercial purposes only**.

GLaDOS is a character from Valve's Portal games. This project is not connected to Valve.

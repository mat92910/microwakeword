# microWakeWord models

Wake words for ESPHome voice satellites, and the scripts that made them.

| Model | Phrase | For |
|---|---|---|
| [`models/ok_glados`](models/ok_glados) | OK GLaDOS | ESPHome `micro_wake_word` |
| [`models/openwakeword/hey_glados`](models/openwakeword/hey_glados) | Hey GLaDOS | openWakeWord, on a server. Not for ESPHome |

## Use it

```yaml
micro_wake_word:
  models:
    - model: github://mat92910/microwakeword/models/ok_glados/ok_glados.json@main
      id: ok_glados
```

## How good is it?

Tested on 42 synthetic voices (US, Indian and other non-native accents), 5.4 hours of read speech
(LibriSpeech dev-clean) and 1.4 hours of household sound (AudioSet). None of it was used for training.
Each model is tested on its own phrase, 378 clips per column. Expect a few points of variation between runs.

| Model | Cutoff | Heard: quiet | Noisy (10 dB) | Very noisy (3 dB) | Command straight after | False wakes per hour: speech | Household |
|---|---|---|---|---|---|---|---|
| **OK GLaDOS** (this one) | 0.97 | 89% | 69% | 50% | 80% | 1.3 | 0 |
| Hey GLaDOS (openWakeWord) | 0.50 | 58% | 19% | 11% | 67% | 0.4 | 0 |
| [Okay GLaDOS by JoeyG1973](https://github.com/JoeyG1973/okay_glados_mww) | 0.90 | 99% | 70% | 41% | 98% | 31.7 | 2.9 |
| Okay Nabu (official) | 0.85 | 97% | 31% | 11% | 98% | 0.2 | 0 |

- Copes with noise much better than Okay Nabu, but wakes by mistake more often when people talk.
- It can miss the phrase when a command follows with no pause at all.
- Not tested on real voices in these numbers.

Other cutoffs, as a trade-off between missing you and waking by mistake:

| Cutoff | Heard: quiet | Noisy | False wakes per hour of speech |
|---|---|---|---|
| 0.80 | 94% | 78% | 4.1 |
| 0.90 | 92% | 76% | 2.6 |
| 0.97 | 89% | 69% | 1.3 |
| 0.99 | 88% | 63% | 0.9 |

## Train your own

Needs Linux, [uv](https://docs.astral.sh/uv/), ffmpeg, about 100 GB of disk and 32 GB of memory. No GPU.
On a 32-thread Ryzen AI Max+ 395 it takes about an hour and a half after the downloads.

```sh
cd training
./1_setup.sh    # software and data, about 17 GB
./2_voices.sh   # 55,000 synthetic clips: change the phrases in here for another wake word
./3_train.sh    # train, collect what fools the model, train again, test
```

Change the phrase in `2_voices.sh`, `prep.py` (test voices) and `evalmodel.py` (test).
These scripts were tidied up after the model was made and have not been run from start to finish in this form.

What helped, in order:

1. **Collecting mistakes** (`mine.py`): version 1 ran over 100 hours of speech, and the 2,489 moments that fooled it became training data. False wakes on speech went from 8.4 to 2.6 per hour at the same cutoff.
2. **Look-alike phrases** ("okay, glad you asked", "Hey Jarvis"): 26,700 clips.
3. **`fast_train.py`**: 2.7 times faster than the original trainer, by preparing batches in parallel. Same training.

A third round, with speech running on straight after the wake phrase, was no better.

## Credits and licences

Trained with [microWakeWord](https://github.com/kahrendt/microWakeWord) (Apache 2.0) on voices from
[piper-sample-generator](https://github.com/rhasspy/piper-sample-generator) and [Piper](https://github.com/OHF-Voice/piper1-gpl).
Data: [microWakeWord negative sets](https://huggingface.co/datasets/kahrendt/microwakeword), [LibriSpeech](https://www.openslr.org/12) (CC BY 4.0),
[AudioSet](https://huggingface.co/datasets/agkphysics/AudioSet), [FMA](https://github.com/mdeff/fma) and
[MIT room recordings](https://huggingface.co/datasets/davidscripka/MIT_environmental_impulse_responses).
Some of this data is limited to non-commercial use, so **use the model for personal, non-commercial purposes only**.

GLaDOS is a character from Valve's Portal games. This project is not connected to Valve.

"""Exact pronunciations with Piper. Its own "[[ phonemes ]]" syntax adds an empty sentence, heard as 0.3 s of noise."""
import numpy as np
def say(voice, phonemes, config, then=""):
    """phonemes, then optionally ordinary text in the same breath -> float audio"""
    p = list(phonemes) + ([","," "] + [c for s in voice.phonemize(then) for c in s] if then else ["."])
    a = voice.phoneme_ids_to_audio(voice.phonemes_to_ids(p), config)
    a = a[0] if isinstance(a, tuple) else a
    return np.asarray(a, dtype=np.float32).squeeze()

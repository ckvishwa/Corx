"""
Vosk streaming STT wrapper — emits partial transcripts continuously as
audio arrives, and a final transcript when the recognizer decides the
utterance is complete. This is the piece that gives you Vapi's "start
working before the caller finishes talking" pattern, which a batch engine
like whisper.cpp/Faster-Whisper can't do the same way.

Usage:
    stt = StreamingSTT(model_path="models/vosk-model-small-en-us-0.15")
    for frame in audio_frames:
        partial, final = stt.accept_frame(frame)
        if partial:
            on_partial(partial)     # speculative retrieval hook
        if final:
            on_final(final)         # commit to FSM turn
"""

import json
from typing import Optional, Tuple

from vosk import Model, KaldiRecognizer

SAMPLE_RATE = 16000


# NOTE ON GRAMMAR MODE: opt-in only; the shipped default is open-vocabulary
# Vosk-small. The grammar-vs-open comparison run so far is INVALID: the menu
# vocabulary (benchmarks/menu_vocab.json) was written from the same synthetic
# utterances it was scored on. A meaningful comparison needs a menu vocabulary
# built independently of the test set, plus held-out human-recorded utterances.
def load_grammar(path: str) -> list:
    """
    Load a menu vocabulary file into a Vosk grammar word list. The file is
    JSON: {"category": ["word", ...], ...}. Categories are flattened,
    de-duplicated, and "[unk]" is appended so out-of-vocabulary speech maps
    to an explicit unknown token instead of being forced onto a menu word.
    """
    with open(path, encoding="utf-8") as f:
        vocab = json.load(f)
    words = []
    for group in vocab.values():
        for w in group:
            w = w.strip().lower()
            if w and w not in words:
                words.append(w)
    if "[unk]" not in words:
        words.append("[unk]")
    return words


class StreamingSTT:
    def __init__(self, model_path: str, grammar: Optional[list] = None):
        """
        grammar: optional list of phrases to constrain recognition to
        (Vosk's grammar mode). Leave None for open dictation while your
        menu-vocabulary grammar is still being built; pass a phrase list
        later to tighten accuracy + speed for known order vocabulary.
        """
        self._model = Model(model_path)
        if grammar:
            self._rec = KaldiRecognizer(self._model, SAMPLE_RATE, json.dumps(grammar))
        else:
            self._rec = KaldiRecognizer(self._model, SAMPLE_RATE)
        self._rec.SetWords(True)
        self._last_partial = ""

    def accept_frame(self, frame_bytes: bytes) -> Tuple[Optional[str], Optional[str]]:
        """
        Feed raw 16-bit PCM audio bytes (any chunk size Vosk accepts).
        Returns (partial_text_or_None, final_text_or_None).
        At most one of the two is non-None per call.
        """
        if self._rec.AcceptWaveform(frame_bytes):
            result = json.loads(self._rec.Result())
            final_text = result.get("text", "").strip()
            self._last_partial = ""
            return None, (final_text or None)

        partial = json.loads(self._rec.PartialResult())
        partial_text = partial.get("partial", "").strip()
        if partial_text and partial_text != self._last_partial:
            self._last_partial = partial_text
            return partial_text, None
        return None, None

    def force_final(self) -> str:
        """Call when VAD reports speech_end to flush whatever's buffered."""
        result = json.loads(self._rec.FinalResult())
        self._last_partial = ""
        return result.get("text", "").strip()

    def reset(self):
        self._rec.Reset()
        self._last_partial = ""

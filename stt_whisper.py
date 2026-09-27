"""
whisper.cpp batch STT adapter -- same accept_frame/force_final/reset contract as
stt.StreamingSTT (see that module's docstring), so orchestrator.py can swap engines
without any other change. Backed by pywhispercpp; picked over tiny.en per the
Phase 0 bake-off (base.en+prompt cleared the 0.20 degraded-WER bar on both
speakers with margin, tiny only just touched it on speaker 2).

Whisper has no true streaming partials: accept_frame() only buffers audio and
always returns (None, None) -- the real decode happens once, in force_final(),
when VAD says the turn is over. That also means whisper's decode time (hundreds
of ms to ~1.3s median for base.en) lands entirely after speech_end, which is why
Phase 1 pairs this adapter with ack-first turn-taking rather than the immediate
reply Vosk's near-instant finalize allowed.

Hallucination guards (whisper.cpp free-decodes short/silent audio into plausible-
sounding junk far more readily than Vosk does):
  - min-length skip: audio shorter than min_audio_ms is never sent to the model.
  - no-speech probability: whisper.cpp's own no_speech_thold decode param (set
    stricter than its 0.6 default here), plus a post-decode filter on each
    segment's token-probability (extract_probability=True).
  - phrase blocklist: common whisper stock hallucinations ("thank you for
    watching", solo "you", "bye", ...) are dropped even if they pass the
    probability check -- whisper.cpp emits these with high confidence.
"""
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

SAMPLE_RATE = 16000
MIN_AUDIO_MS = 200          # below this, whisper hallucinates more than it transcribes
MIN_SEGMENT_PROB = 0.35     # extract_probability geometric-mean token confidence floor
NO_SPEECH_THOLD = 0.5       # stricter than whisper.cpp's 0.6 default

BLOCKLIST: Set[str] = {
    "you", "thank you", "thanks for watching", "thank you for watching",
    "please subscribe", "subscribe", "bye", "bye bye", "goodbye", "",
}


def _normalize(text: str) -> str:
    return text.strip().strip(".!").lower()


class WhisperSTT:
    def __init__(self, model_path: str = "", prompt: str = "", threads: int = 2,
                min_audio_ms: int = MIN_AUDIO_MS, min_segment_prob: float = MIN_SEGMENT_PROB,
                no_speech_thold: float = NO_SPEECH_THOLD, blocklist: Optional[Set[str]] = None,
                model=None):
        """
        model: inject a pre-built pywhispercpp Model (or test double) instead of loading
        model_path -- used by tests to avoid a real ggml file.
        """
        if model is not None:
            self._model = model
        else:
            from pywhispercpp.model import Model
            self._model = Model(model_path, n_threads=threads, print_progress=False,
                                print_realtime=False)
        self._prompt = prompt
        self._min_audio_ms = min_audio_ms
        self._min_segment_prob = min_segment_prob
        self._no_speech_thold = no_speech_thold
        self._blocklist = blocklist if blocklist is not None else BLOCKLIST
        self._buf = bytearray()

    def accept_frame(self, frame_bytes: bytes) -> Tuple[Optional[str], Optional[str]]:
        """Buffer only. Whisper is batch, so nothing is decoded (or returned) until force_final()."""
        self._buf.extend(frame_bytes)
        return None, None

    def _decode(self, pcm: bytes) -> str:
        duration_ms = len(pcm) / 2 / SAMPLE_RATE * 1000
        if duration_ms < self._min_audio_ms:
            return ""
        x = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
        params: Dict = {"no_speech_thold": self._no_speech_thold}
        if self._prompt:
            params["initial_prompt"] = self._prompt
        segs = self._model.transcribe(x, extract_probability=True, **params)
        kept: List[str] = []
        for s in segs:
            if not np.isnan(s.probability) and s.probability < self._min_segment_prob:
                continue
            text = s.text.strip()
            if _normalize(text) in self._blocklist:
                continue
            if text:
                kept.append(text)
        return " ".join(kept)

    def force_final(self) -> str:
        """Call when VAD reports speech_end: decodes and clears whatever's buffered."""
        pcm = bytes(self._buf)
        self._buf = bytearray()
        return self._decode(pcm)

    def reset(self):
        self._buf = bytearray()

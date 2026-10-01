"""
faster-whisper (CTranslate2) batch STT adapter -- same accept_frame/force_final/reset
contract as stt.StreamingSTT and stt_whisper.WhisperSTT (see those modules' docstrings),
so orchestrator.py can swap engines via --stt without any other change. Added to compare
against the whisper.cpp/pywhispercpp adapter now that the whisper family (not Vosk) is
the chosen direction -- same base.en model size, int8 quantization, same prompt, same
guard philosophy as stt_whisper.py.

Whisper is batch regardless of runtime: accept_frame() only buffers audio and always
returns (None, None); the real decode happens once, in force_final().

Hallucination guards -- same three as stt_whisper.py, but faster-whisper exposes richer
per-segment signals natively (no extract_probability flag needed):
  - min-length skip: audio shorter than min_audio_ms is never sent to the model.
  - no-speech probability: faster-whisper's own no_speech_threshold decode param, PLUS a
    post-decode filter on each segment's no_speech_prob (more direct than whisper.cpp's
    geometric-mean token probability).
  - phrase blocklist: same stock hallucinations as stt_whisper.py's BLOCKLIST.
An extra guard not in stt_whisper.py: min_avg_logprob, since faster-whisper exposes
avg_logprob (a real per-segment confidence signal) directly per segment.
"""
import logging
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

from stt_whisper import BLOCKLIST, _normalize

log = logging.getLogger(__name__)

SAMPLE_RATE = 16000
MIN_AUDIO_MS = 200          # below this, whisper hallucinates more than it transcribes
NO_SPEECH_THRESHOLD = 0.5   # stricter than faster-whisper's 0.6 default
MIN_AVG_LOGPROB = -1.0      # faster-whisper's own log_prob_threshold default


class FasterWhisperSTT:
    def __init__(self, model_path: str = "base.en", prompt: str = "", compute_type: str = "int8",
                device: str = "cpu", threads: int = 2, min_audio_ms: int = MIN_AUDIO_MS,
                no_speech_threshold: float = NO_SPEECH_THRESHOLD,
                min_avg_logprob: float = MIN_AVG_LOGPROB, blocklist: Optional[Set[str]] = None,
                model=None):
        """
        model: inject a pre-built faster_whisper.WhisperModel (or test double) instead of
        loading model_path -- used by tests to avoid a real model download/load.
        """
        if model is not None:
            self._model = model
        else:
            from faster_whisper import WhisperModel
            self._model = WhisperModel(model_path, device=device, compute_type=compute_type,
                                       cpu_threads=threads)
        self._prompt = prompt
        self._min_audio_ms = min_audio_ms
        self._no_speech_threshold = no_speech_threshold
        self._min_avg_logprob = min_avg_logprob
        self._blocklist = blocklist if blocklist is not None else BLOCKLIST
        self._buf = bytearray()
        # Per-segment confidence from the most recent _decode() call (text,
        # no_speech_prob, avg_logprob, kept) -- same signal already logged
        # at log.info below, just also kept as structured state so a durable
        # caller (voice_bridge's call-log writer) can read it without
        # scraping logs. Overwritten on the next decode, not cleared by
        # reset() -- a caller reads it immediately after force_final()
        # returns, before any next turn's decode can overwrite it.
        self.last_segments: List[Dict] = []

    def accept_frame(self, frame_bytes: bytes) -> Tuple[Optional[str], Optional[str]]:
        """Buffer only. Whisper is batch, so nothing is decoded (or returned) until force_final()."""
        self._buf.extend(frame_bytes)
        return None, None

    def _decode(self, pcm: bytes) -> str:
        self.last_segments = []
        duration_ms = len(pcm) / 2 / SAMPLE_RATE * 1000
        if duration_ms < self._min_audio_ms:
            return ""
        x = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
        params: Dict = {"language": "en", "no_speech_threshold": self._no_speech_threshold}
        if self._prompt:
            params["initial_prompt"] = self._prompt
        segs, _info = self._model.transcribe(x, **params)
        kept: List[str] = []
        for s in segs:
            # Step 3b, 2026-09-29 (real live call diagnosis): logged
            # BEFORE any filter drops it, so a rejected segment is still
            # visible for review, not silently gone. This IS the
            # confidence floor: a segment whose no_speech_prob/avg_logprob
            # misses either bar is treated as silence, never spoken text,
            # by simply not going into `kept` — the turn-level result is
            # "" (nothing said), same as no speech at all, not a low-
            # confidence guess passed downstream.
            segment_kept = (s.no_speech_prob <= self._no_speech_threshold
                            and s.avg_logprob >= self._min_avg_logprob)
            log.info("stt_segment text=%r no_speech_prob=%.3f avg_logprob=%.3f "
                     "kept=%s", s.text.strip(), s.no_speech_prob, s.avg_logprob,
                     segment_kept)
            self.last_segments.append({
                "text": s.text.strip(), "no_speech_prob": round(s.no_speech_prob, 4),
                "avg_logprob": round(s.avg_logprob, 4), "kept": segment_kept,
            })
            if s.no_speech_prob > self._no_speech_threshold:
                continue
            if s.avg_logprob < self._min_avg_logprob:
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

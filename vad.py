"""
Silero VAD wrapper — frame-by-frame speech/silence detection, CPU-only.

Usage:
    vad = StreamingVAD()
    for frame in audio_frames_20ms:
        event = vad.process_frame(frame)   # "speech_start" | "speech_end" | None
"""

from dataclasses import dataclass
from typing import List, Optional

import numpy as np

# silero-vad's packaged API (as of the silero-vad pip package). If your
# installed version differs, the load/predict calls are the two lines to
# adjust — the rest of this wrapper's interface stays the same.
from silero_vad import load_silero_vad, VADIterator

SAMPLE_RATE = 16000
FRAME_MS = 20
FRAME_SAMPLES = int(SAMPLE_RATE * FRAME_MS / 1000)
WINDOW_SAMPLES = 512  # Silero's required inference window at 16 kHz (32 ms)


@dataclass
class VADConfig:
    # Consecutive silence needed to call end-of-speech. Lower = snappier
    # endpointing, higher = fewer false cutoffs on mid-sentence pauses.
    # 250-300ms is a reasonable starting point for order-taking speech.
    silence_ms: int = 280
    threshold: float = 0.5  # Silero's speech-probability threshold


class StreamingVAD:
    def __init__(self, config: Optional[VADConfig] = None):
        self.config = config or VADConfig()
        self._model = load_silero_vad(onnx=True)
        self._iterator = VADIterator(
            self._model,
            sampling_rate=SAMPLE_RATE,
            threshold=self.config.threshold,
            min_silence_duration_ms=self.config.silence_ms,
        )
        self._in_speech = False
        # Silero accepts exactly WINDOW_SAMPLES per call at 16 kHz, so incoming
        # transport frames (any size) are accumulated here until a full window
        # exists. Holds at most WINDOW_SAMPLES - 1 samples between calls.
        self._buffer = np.zeros(0, dtype=np.float32)
        self._pending: List[str] = []

    def _run_windows(self):
        while len(self._buffer) >= WINDOW_SAMPLES:
            window = self._buffer[:WINDOW_SAMPLES]
            self._buffer = self._buffer[WINDOW_SAMPLES:]
            result = self._iterator(window, return_seconds=False)
            if result is None:
                continue
            if "start" in result and not self._in_speech:
                self._in_speech = True
                self._pending.append("speech_start")
            elif "end" in result and self._in_speech:
                self._in_speech = False
                self._pending.append("speech_end")

    def process_frame(self, frame_bytes: bytes) -> Optional[str]:
        """
        Feed one frame of 16kHz mono 16-bit PCM audio (any length).
        Returns "speech_start", "speech_end", or None.
        """
        audio_int16 = np.frombuffer(frame_bytes, dtype=np.int16)
        audio_float32 = audio_int16.astype(np.float32) / 32768.0
        self._buffer = np.concatenate([self._buffer, audio_float32])
        self._run_windows()
        return self._pending.pop(0) if self._pending else None

    def flush(self) -> Optional[str]:
        """
        Call at end of stream. Zero-pads the sub-window remainder (if any)
        to one final window and returns any event still queued.
        """
        if len(self._buffer):
            pad = WINDOW_SAMPLES - len(self._buffer)
            self._buffer = np.concatenate([self._buffer, np.zeros(pad, dtype=np.float32)])
            self._run_windows()
        return self._pending.pop(0) if self._pending else None

    def reset(self):
        self._iterator.reset_states()
        self._in_speech = False
        self._buffer = np.zeros(0, dtype=np.float32)
        self._pending.clear()

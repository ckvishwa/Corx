"""
Real microphone capture + speaker playback for the Corx<->Lakewood voice
bridge (voice_bridge.py). Kept separate from voice_bridge.py so the bridge
itself stays device-free and unit-testable without hardware or the
`sounddevice` package.

Frames are 20ms mono 16-bit PCM at 16kHz — the exact shape
voice_bridge.listen_turn / Corx's VAD (vad.SAMPLE_RATE) expect.
"""
from __future__ import annotations

import threading
import time
from typing import Iterator, Optional

SAMPLE_RATE = 16000
FRAME_MS = 20
FRAME_SAMPLES = int(SAMPLE_RATE * FRAME_MS / 1000)  # 320 samples/frame


class AudioDeviceError(Exception):
    pass


def _require_sounddevice():
    try:
        import sounddevice as sd
    except ImportError as e:
        raise AudioDeviceError(
            "Real microphone/speaker I/O requires the optional 'sounddevice' "
            "package — install it: pip install sounddevice."
        ) from e
    return sd


def microphone_available() -> bool:
    """Best-effort check so a caller (CLI/GUI) can show a clear 'no
    microphone' state instead of crashing when this sandbox/host has none —
    never raises."""
    try:
        sd = _require_sounddevice()
        devices = sd.query_devices()
        default_in = sd.default.device[0]
        return default_in is not None and default_in >= 0 and len(devices) > 0
    except Exception:
        return False


def capture_frames(stop_event: Optional[threading.Event] = None,
                   max_seconds: Optional[float] = 15.0) -> Iterator[bytes]:
    """Yields 20ms mono PCM16 frames from the default input device at 16kHz,
    until `stop_event` is set or `max_seconds` elapses (whichever first).
    `stop_event=None` means no external stop signal (only the time cap
    applies) — used by the scripted/CLI path; the GUI always passes its own
    End-button event so a turn can be aborted mid-capture."""
    sd = _require_sounddevice()
    start = time.monotonic()
    with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="int16",
                        blocksize=FRAME_SAMPLES) as stream:
        while True:
            if stop_event is not None and stop_event.is_set():
                return
            if max_seconds is not None and time.monotonic() - start >= max_seconds:
                return
            data, _overflowed = stream.read(FRAME_SAMPLES)
            yield data.tobytes()


def play_pcm16(pcm_bytes: bytes, sample_rate: int,
              stop_event: Optional[threading.Event] = None,
              chunk_frames: int = 4096) -> None:
    """Blocking playback of mono PCM16 audio, in chunks so `stop_event` (End
    button, or a barge-in-unsupported abort) can cut it off promptly instead
    of waiting out the whole reply. No-op on empty audio."""
    if not pcm_bytes:
        return
    sd = _require_sounddevice()
    import numpy as np
    samples = np.frombuffer(pcm_bytes, dtype=np.int16)
    chunk_samples = chunk_frames
    with sd.OutputStream(samplerate=sample_rate, channels=1, dtype="int16") as stream:
        for i in range(0, len(samples), chunk_samples):
            if stop_event is not None and stop_event.is_set():
                return
            stream.write(samples[i:i + chunk_samples])

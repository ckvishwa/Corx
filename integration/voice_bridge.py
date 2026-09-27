"""
Corx <-> Lakewood voice bridge — headless (no audio device I/O here; see
audio_io.py for microphone capture / speaker playback and lakewood_demo.py /
gui.py for the two callers that wire this to real audio).

Reuses Corx's own VAD (vad.StreamingVAD), STT (orchestrator.build_stt — a
StreamingSTT-contract object, default faster-whisper base.en/int8), and TTS
(tts.StreamingTTS, Piper) — the same components orchestrator.py's turn loop
uses. Corx's own pizza parser/FSM (fsm.py/reference_fsm.py) is NOT used here:
Lakewood alone owns order state, pricing, corrections, and confirmation, via
lakewood.chat.PersistentChat. This module is the seam between the two —
audio in, text out to Lakewood; Lakewood's reply text out, audio back — and
never touches cart/price/menu logic itself.

One PersistentChat per call: `start_call()` creates it once; every
`process_customer_utterance()` call for that call reuses the same session
(and the same interpreter instance), so Lakewood's own FSM/state/cart
persist turn to turn exactly as `lakewood.chat`/`lakewood.voice` already rely
on.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Iterator, List, Optional

import numpy as np

CORX_ROOT = Path(__file__).resolve().parent.parent
LAKEWOOD_ROOT = CORX_ROOT.parent
for _root in (CORX_ROOT, LAKEWOOD_ROOT):
    if str(_root) not in sys.path:
        sys.path.insert(0, str(_root))

import orchestrator  # noqa: E402  (Corx root module; needs CORX_ROOT on sys.path)
from orchestrator import PreRollBuffer  # noqa: E402
from vad import StreamingVAD  # noqa: E402
from tts import StreamingTTS  # noqa: E402

SAMPLE_RATE = 16000
FRAME_MS = 20
FRAME_BYTES = int(SAMPLE_RATE * FRAME_MS / 1000) * 2  # 16-bit mono
DEFAULT_PREROLL_MS = 300

# Assistant voice: Corx's own chosen Piper voice (same one orchestrator.py's
# --stt harness uses), not Lakewood's lessac voice — "speak result.reply
# through Corx TTS" per the integration spec.
DEFAULT_TTS_VOICE = CORX_ROOT / "models" / "en_US-amy-medium.onnx"
DEFAULT_MODELS_DIR = CORX_ROOT / "models"


def resample_pcm16(pcm_bytes: bytes, src_rate: int, dst_rate: int) -> bytes:
    """Linear-interpolation resample of mono 16-bit PCM — good enough for
    feeding synthesized-caller audio (Piper's 22050Hz output) into Corx's
    VAD/STT, which require 16kHz. Not used on the real-microphone path
    (captured at 16kHz directly)."""
    if src_rate == dst_rate or not pcm_bytes:
        return pcm_bytes
    samples = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32)
    n_dst = int(round(len(samples) * dst_rate / src_rate))
    if n_dst <= 0:
        return b""
    src_x = np.linspace(0.0, 1.0, num=len(samples), endpoint=False)
    dst_x = np.linspace(0.0, 1.0, num=n_dst, endpoint=False)
    resampled = np.interp(dst_x, src_x, samples)
    return resampled.astype(np.int16).tobytes()


def listen_turn(vad: StreamingVAD, stt, frame_iter: Iterable[bytes],
                on_state: Optional[Callable[[str], None]] = None,
                preroll_ms: int = DEFAULT_PREROLL_MS) -> Optional[str]:
    """
    VAD -> STT for one caller turn, with UI-facing state callbacks
    ("listening" / "speech_detected" / "processing") — the same VAD+STT
    feed loop as orchestrator.process_stream (preroll included, via the same
    PreRollBuffer), minus the TurnTimer/stats plumbing that module builds
    for its own offline benchmark reporting, which does not belong here (no
    new benchmark matrix for a live/interactive caller).

    Returns the final transcript, or None if no speech was found before
    `frame_iter` was exhausted (a capture-window timeout, or the caller
    pressed End) — never raises on "nothing said this window".
    """
    vad.reset()
    stt.reset()
    preroll = PreRollBuffer(preroll_ms)
    in_speech = False
    final_chunks: List[str] = []

    def feed(frame: bytes) -> None:
        _partial, final = stt.accept_frame(frame)
        if final:
            final_chunks.append(final)

    if on_state:
        on_state("listening")
    try:
        for frame in frame_iter:
            event = vad.process_frame(frame)
            if in_speech:
                feed(frame)
            else:
                preroll.push(frame)
                if event == "speech_start":
                    in_speech = True
                    if on_state:
                        on_state("speech_detected")
                    for buffered in preroll.drain():
                        feed(buffered)
            if event == "speech_end" and in_speech:
                break
        else:
            event = vad.flush()
            if event == "speech_start" and not in_speech:
                in_speech = True
                if on_state:
                    on_state("speech_detected")

        if not in_speech:
            return None
        if on_state:
            on_state("processing")
        tail = stt.force_final()
        if tail:
            final_chunks.append(tail)
    finally:
        vad.reset()
        stt.reset()

    return " ".join(final_chunks) if final_chunks else None


@dataclass
class BridgeTurn:
    transcript: Optional[str]
    reply: Optional[str]
    calls: list = field(default_factory=list)
    cart: Optional[dict] = None


class CorxLakewoodBridge:
    """Owns the warm, shared Corx VAD/STT/TTS instances (loaded once) and
    the Lakewood interpreter. Device-free and headless — safe to unit-test
    with synthetic frames, and safe to share across calls (StreamingVAD/
    StreamingSTT hold per-call mutable state but `listen_turn` always
    `reset()`s both before and after a turn, matching orchestrator.py's own
    run_turn contract)."""

    def __init__(self, stt_engine: str = orchestrator.DEFAULT_STT_ENGINE,
                models_dir: Optional[Path] = None,
                tts_voice_path: Optional[Path] = None):
        models_dir = Path(models_dir) if models_dir else DEFAULT_MODELS_DIR
        tts_voice_path = Path(tts_voice_path) if tts_voice_path else DEFAULT_TTS_VOICE
        self.vad = StreamingVAD()
        self.stt = orchestrator.build_stt(stt_engine, models_dir)
        self.tts = StreamingTTS(voice_path=str(tts_voice_path))
        from lakewood.chat import make_interpreter
        self.interpreter = make_interpreter()

    def start_call(self, call_id: str, from_number: str = "+10000000000",
                   printer: object | None = None):
        """One PersistentChat per call — see module docstring."""
        from lakewood.chat import PersistentChat
        from lakewood.persistence.memory_repository import InMemorySessionRepository
        from lakewood.config import CONFIG
        return PersistentChat.start(InMemorySessionRepository(), CONFIG.inbound_did,
                                    call_id, from_number, printer=printer)

    def listen_and_transcribe(self, frame_iter: Iterable[bytes],
                              on_state: Optional[Callable[[str], None]] = None
                              ) -> Optional[str]:
        return listen_turn(self.vad, self.stt, frame_iter, on_state=on_state)

    def process_customer_utterance(self, call, text: str) -> BridgeTurn:
        from lakewood.chat import session_snapshot
        result = call.run_turn(self.interpreter, text)
        return BridgeTurn(transcript=text, reply=result.reply, calls=result.calls,
                          cart=session_snapshot(call.chat.session))

    def cart_snapshot(self, call) -> dict:
        from lakewood.chat import session_snapshot
        return session_snapshot(call.chat.session)

    def synthesize(self, text: str) -> bytes:
        """Full PCM16 bytes at self.tts.sample_rate for `text` — headless
        (no playback device here; see audio_io.play_pcm16)."""
        return b"".join(self.tts.synthesize_stream(text))

    @property
    def tts_sample_rate(self) -> int:
        return self.tts.sample_rate


def pcm_to_frames(pcm: bytes, frame_bytes: int = FRAME_BYTES) -> Iterator[bytes]:
    for i in range(0, len(pcm), frame_bytes):
        yield pcm[i:i + frame_bytes]

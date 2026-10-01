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

import json
import os
import sys
import time
import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Iterator, List, Optional

import numpy as np

CORX_ROOT = Path(__file__).resolve().parent.parent
LAKEWOOD_ROOT = CORX_ROOT.parent
for _root in (CORX_ROOT, LAKEWOOD_ROOT):
    if str(_root) not in sys.path:
        sys.path.insert(0, str(_root))

CALL_LOGS_DIR = LAKEWOOD_ROOT / "logs" / "calls"


def _append_call_log(session_id: str, entry: dict) -> None:
    """Durable per-turn trace, one line per turn, flushed immediately (not
    batched/at-exit) -- every caller that reaches `CorxLakewoodBridge.
    process_customer_utterance` (gui.py, livekit_worker.py, lakewood_demo.py,
    rexi_shadow_smoke.py, t077_synthetic_order.py) gets this for free, one
    writer, not five copies. Mirrors `lakewood/phone/twilio_bridge.py`'s own
    `_write_log` shape/intent (same `logs/calls/` directory, open-append-
    close per turn) rather than inventing a second convention."""
    CALL_LOGS_DIR.mkdir(parents=True, exist_ok=True)
    safe_id = session_id or "UNKNOWN-SESSION"
    path = CALL_LOGS_DIR / f"{safe_id}.jsonl"
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False, default=str) + "\n")
        f.flush()

import orchestrator  # noqa: E402  (Corx root module; needs CORX_ROOT on sys.path)
from orchestrator import PreRollBuffer  # noqa: E402
from vad import StreamingVAD  # noqa: E402
from tts import StreamingTTS  # noqa: E402

SAMPLE_RATE = 16000
FRAME_MS = 20
FRAME_BYTES = int(SAMPLE_RATE * FRAME_MS / 1000) * 2  # 16-bit mono
DEFAULT_PREROLL_MS = 300

# 2026-09-29, step 3a (real live call): `orchestrator.WHISPER_MENU_PROMPT`
# is a small hand-written, STALE string — six generic pizza names, no
# wings, no drinks, no quantity phrasing — that predates this store's
# real menu and was never regenerated from it. The actual failed call had
# Whisper mangle exactly the vocabulary that prompt is missing ("6 base
# wings", "gok"/"cook" for coke). `orchestrator.py` deliberately never
# imports Lakewood (see its own module docstring), so the real-menu
# prompt has to be built HERE, the one file that already crosses that
# boundary, and passed in as an override rather than changing the
# orchestrator's own Lakewood-agnostic default.


def build_menu_whisper_prompt() -> str:
    """A faster-whisper `initial_prompt` biasing decode toward this
    store's REAL current vocabulary (`lakewood.menu`, not a hand-copied
    snapshot) — sizes, non-pizza items in natural spoken form, toppings,
    and the specific quantity/unit phrasings that actually got mangled in
    the real call this task fixed ('six-piece wings', 'twelve-piece
    wings', 'two-liter coke'). Kept to a few dozen words — faster-whisper
    only attends to roughly the last 224 tokens of `initial_prompt`, so a
    long prompt would silently lose exactly the words placed first."""
    from lakewood import menu as m

    # SIZES.keys() are SKU codes ("XLARGE") -- .title() alone would give
    # "Xlarge", not a real spoken phrase; a small display map for the two
    # that need one.
    size_spoken = {"XLARGE": "Extra Large", "SICILIAN": "Sicilian"}
    sizes = ", ".join(size_spoken.get(s, s.title()) for s in sorted(m.SIZES))
    toppings = ", ".join(t.title() for t in sorted(m.REGULAR_TOPPINGS | m.PREMIUM_TOPPINGS))
    # Natural spoken forms for the non-pizza SKUs a customer would
    # actually say, not the raw menu.json keys ("6PC WINGS" -> "six-piece
    # wings") — this list is exactly what real STT garbled in the live
    # call this task is fixing.
    items = ("six-piece wings, twelve-piece wings, two-liter coke, "
             "two-liter pepsi, two-liter sprite, can of soda, "
             "garden salad, calzone, stromboli, grinder, wrap, "
             "chicken dinner, cheeseburger, cheesecake")
    dialogue = "pickup, pick up, carry out, delivery, yes, no, that's all"
    return (f"Pizza order for a pizzeria. Sizes: {sizes}. "
            f"Toppings: {toppings}. Other items: {items}. "
            f"Order dialogue: {dialogue}.")


DEFAULT_WHISPER_PROMPT_BUILDER = build_menu_whisper_prompt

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
                preroll_ms: int = DEFAULT_PREROLL_MS,
                timing: Optional[dict] = None) -> Optional[str]:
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
        started = time.perf_counter()
        _partial, final = stt.accept_frame(frame)
        if timing is not None:
            timing["stt_ms"] = timing.get("stt_ms", 0.0) + (time.perf_counter() - started) * 1000
        if final:
            final_chunks.append(final)

    if on_state:
        on_state("listening")
    try:
        for frame in frame_iter:
            started = time.perf_counter()
            event = vad.process_frame(frame)
            if timing is not None:
                timing["vad_ms"] = timing.get("vad_ms", 0.0) + (time.perf_counter() - started) * 1000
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
            started = time.perf_counter()
            event = vad.flush()
            if timing is not None:
                timing["vad_ms"] = timing.get("vad_ms", 0.0) + (time.perf_counter() - started) * 1000
            if event == "speech_start" and not in_speech:
                in_speech = True
                if on_state:
                    on_state("speech_detected")

        if not in_speech:
            return None
        if on_state:
            on_state("processing")
        started = time.perf_counter()
        tail = stt.force_final()
        if timing is not None:
            timing["stt_ms"] = timing.get("stt_ms", 0.0) + (time.perf_counter() - started) * 1000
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
    shadow: Optional[dict] = None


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
        self.stt = orchestrator.build_stt(stt_engine, models_dir,
                                          prompt=build_menu_whisper_prompt())
        self.tts = StreamingTTS(voice_path=str(tts_voice_path))
        from lakewood.chat import make_interpreter
        self.interpreter = make_interpreter()
        self.rexi_shadow = None
        if os.environ.get("REXI_SHADOW_ENABLED") == "1":
            from rexi_nlu.v2.structured import StructuredRexiInterpreter
            self.rexi_shadow = StructuredRexiInterpreter()
        # Set by listen_and_transcribe(); read by process_customer_utterance
        # right after, before any later turn's decode can overwrite it.
        self._last_listen_timing: dict = {}
        self._last_stt_segments: list = []
        # call_id -> durable log-file key (call_id + start timestamp). A
        # bare call_id is NOT a safe filename: production call_ids are
        # unique (LiveKit room uuid, Twilio call_sid), but the synthetic/
        # demo scripts reuse fixed ids ("T077-SYNTHETIC", "GUI-CALL") on
        # every run -- same file, silently overwritten/appended-into
        # across unrelated runs otherwise.
        self._log_keys: dict[str, str] = {}
        # One in-flight turn's log entry, written by process_customer_
        # utterance, flushed to disk by the NEXT synthesize() call (the
        # reply TTS, in every current caller's turn sequence) so the
        # durable record carries real TTS timing instead of a null. If a
        # new turn starts before that flush happens, the stale entry is
        # written immediately first -- a trace is never silently dropped.
        self._pending_log: Optional[tuple[str, dict]] = None

    def start_call(self, call_id: str, from_number: str = "+10000000000",
                   printer: object | None = None):
        """One PersistentChat per call, with the shared confirmed-ticket path."""
        from lakewood.chat import PersistentChat
        from lakewood.persistence.memory_repository import InMemorySessionRepository
        from lakewood.config import CONFIG
        if printer is None and CONFIG.print_enabled:
            from lakewood.printer import configured_ticket_printer
            printer = configured_ticket_printer(CONFIG)
        call = PersistentChat.start(InMemorySessionRepository(), CONFIG.inbound_did,
                                    call_id, from_number, printer=printer)
        self._log_keys[call.chat.session.call_id] = f"{call_id}-{int(time.time() * 1000)}"
        return call

    def listen_and_transcribe(self, frame_iter: Iterable[bytes],
                              on_state: Optional[Callable[[str], None]] = None,
                              timing: Optional[dict] = None
                              ) -> Optional[str]:
        if timing is None:
            timing = {}
        transcript = listen_turn(self.vad, self.stt, frame_iter, on_state=on_state, timing=timing)
        self._last_listen_timing = timing
        self._last_stt_segments = list(getattr(self.stt, "last_segments", []) or [])
        return transcript

    def process_customer_utterance(self, call, text: str) -> BridgeTurn:
        from lakewood.chat import session_snapshot
        shadow_record = None
        if self.rexi_shadow is not None:
            from rexi_nlu.v2.shadow.pipeline import append_jsonl, compare_structured_turn
            from lakewood.interpreter import RuleBasedInterpreter
            if not isinstance(self.interpreter, RuleBasedInterpreter):
                shadow_record = {"status": "SHADOW_SKIPPED_UNSUPPORTED_AUTHORITATIVE_INTERPRETER",
                                 "session_id": call.chat.session.call_id}
                append_jsonl(LAKEWOOD_ROOT / "logs" / "calls" / "rexi_shadow.jsonl", shadow_record)
            else:
                try:
                    shadow_record = compare_structured_turn(text, call.chat.session.call_id,
                                                            call.chat, self.rexi_shadow)
                    append_jsonl(LAKEWOOD_ROOT / "logs" / "calls" / "rexi_shadow.jsonl", shadow_record)
                except Exception as exc:
                    # Observation must never interrupt the authoritative voice turn.
                    shadow_record = {"status": "SHADOW_ERROR", "error_type": type(exc).__name__}
                    append_jsonl(LAKEWOOD_ROOT / "logs" / "calls" / "rexi_shadow.jsonl",
                                 {"status": "SHADOW_ERROR", "session_id": call.chat.session.call_id,
                                  "text_hash": hashlib.sha256(text.encode("utf-8")).hexdigest(),
                                  "error_type": type(exc).__name__})
        app_started = time.perf_counter()
        result = call.run_turn(self.interpreter, text)
        app_ms = (time.perf_counter() - app_started) * 1000
        cart_after = session_snapshot(call.chat.session)
        self._stage_turn_log(call, text, result, cart_after, app_ms)
        return BridgeTurn(transcript=text, reply=result.reply, calls=result.calls,
                          cart=cart_after, shadow=shadow_record)

    def _stage_turn_log(self, call, text: str, result, cart_after: dict,
                        app_ms: float) -> None:
        """GATE A durable per-turn trace (2026-10-01). Builds this turn's
        log entry and stages it as `self._pending_log` rather than writing
        it immediately -- `synthesize()` (the reply TTS, called by every
        current caller right after this method returns) fills in
        tts_ms/tts_first_audio_ms and performs the actual disk write. If a
        STALE pending entry is still sitting here (the previous turn's
        reply was never synthesized -- never observed in any current
        caller, but not assumed), it is flushed now, with null TTS timing,
        rather than silently dropped.

        STT confidence (`avg_logprob`/`no_speech_prob`) comes from whatever
        the most recent `listen_and_transcribe()` call captured off
        `self.stt.last_segments`; empty/absent when the caller fed text
        directly without going through real STT."""
        if self._pending_log is not None:
            self._flush_pending_log()
        segments = self._last_stt_segments or []
        kept = [s for s in segments if s.get("kept")]
        scored = kept or segments
        session_id = getattr(call.chat.session, "call_id", None) or "UNKNOWN-SESSION"
        log_key = self._log_keys.get(session_id, session_id)
        entry = {
            "ts": time.time(),
            "session_id": session_id,
            "transcript": text,
            "stt_segments": segments,
            "avg_logprob": min((s["avg_logprob"] for s in scored), default=None),
            "no_speech_prob": max((s["no_speech_prob"] for s in scored), default=None),
            "action": [c.get("tool") for c in result.calls],
            "calls": result.calls,
            "cart_after": cart_after,
            "reply": result.reply,
            "timing_ms": {
                "vad_ms": round(self._last_listen_timing.get("vad_ms", 0.0), 1),
                "stt_ms": round(self._last_listen_timing.get("stt_ms", 0.0), 1),
                "app_ms": round(app_ms, 1),
                "tts_ms": None,
                "tts_first_audio_ms": None,
            },
        }
        self._pending_log = (log_key, entry)

    def _flush_pending_log(self) -> None:
        if self._pending_log is None:
            return
        log_key, entry = self._pending_log
        self._pending_log = None
        _append_call_log(log_key, entry)

    def cart_snapshot(self, call) -> dict:
        from lakewood.chat import session_snapshot
        return session_snapshot(call.chat.session)

    def synthesize(self, text: str) -> bytes:
        """Full PCM16 bytes at self.tts.sample_rate for `text` — headless
        (no playback device here; see audio_io.play_pcm16).

        GATE A (2026-10-01): also times this Piper synth call (total ms,
        time-to-first-audio-chunk ms) and, if a turn log is staged
        (`self._pending_log`, set by `_stage_turn_log` right before every
        current caller's reply-synthesis call), fills those numbers in and
        flushes the entry to disk. A synthesize() call BEFORE any turn ran
        (the greeting/disclosure, or a caller synthesizing the CALLER's own
        synthetic speech) finds no pending entry and is a pure no-op here —
        never produces a spurious log line."""
        started = time.perf_counter()
        first_chunk_at: Optional[float] = None
        chunks: List[bytes] = []
        for chunk in self.tts.synthesize_stream(text):
            if first_chunk_at is None:
                first_chunk_at = time.perf_counter()
            chunks.append(chunk)
        finished = time.perf_counter()
        if self._pending_log is not None:
            log_key, entry = self._pending_log
            entry["timing_ms"]["tts_ms"] = round((finished - started) * 1000, 1)
            entry["timing_ms"]["tts_first_audio_ms"] = (
                round((first_chunk_at - started) * 1000, 1) if first_chunk_at is not None else None)
            self._pending_log = None
            _append_call_log(log_key, entry)
        return b"".join(chunks)

    @property
    def tts_sample_rate(self) -> int:
        return self.tts.sample_rate


def pcm_to_frames(pcm: bytes, frame_bytes: int = FRAME_BYTES) -> Iterator[bytes]:
    for i in range(0, len(pcm), frame_bytes):
        yield pcm[i:i + frame_bytes]

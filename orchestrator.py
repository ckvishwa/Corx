"""
Corx orchestrator — wires VAD + streaming STT + your FSM + streaming
TTS into one turn loop, instrumented end to end.

This version runs against a WAV file for local testing, before any
telephony is involved. Once the timing here proves out against the 600ms
target, swap read_frames_from_wav() for frames coming off a LiveKit SIP
audio track — everything else in this loop stays the same.

Run:
    python orchestrator.py path/to/test_call.wav
"""

import argparse
import sys
import time
import wave
from collections import deque
from pathlib import Path
from typing import Callable, Dict, Iterable, Iterator, List, Optional, Tuple
from weakref import WeakKeyDictionary

from vad import StreamingVAD
from stt import StreamingSTT
from tts import StreamingTTS
from latency_harness import TurnTimer
from fsm import OrderTurnHandler
from reference_fsm import build_reference_handler

FRAME_MS = 20
SAMPLE_RATE = 16000
FRAME_BYTES = int(SAMPLE_RATE * FRAME_MS / 1000) * 2  # 16-bit mono
DEFAULT_PREROLL_MS = 300
DEFAULT_RUNS = 3

# ---------------------------------------------------------------------
# STT engine selection (--stt). Added for Phase 1: the Phase 0 bake-off
# (benchmarks/phase0_stt_bakeoff.py; see benchmarks/phase0_results.json and
# _results_s2.json) cleared both speakers' 0.20 degraded-WER bar comfortably
# with whisper base.en+prompt, only just touched it with tiny.en.
#
# faster-whisper-base.en+prompt (CTranslate2) became the default after this: same accuracy
# ballpark as pywhispercpp's base.en (both clear the WER bar; faster-whisper measurably lower
# on the 50-phrase benchmark, 26-27/40 vs 21-22/40 committed correctly) AND ~2x faster
# meaningful-response at every tested concurrency level (1/2/4 -- see docker/README.md /
# session notes for the full matrix). pywhispercpp stays installed and selectable via --stt
# for comparison; it is not being dropped, just no longer the default.
# ---------------------------------------------------------------------
WHISPER_MENU_PROMPT = ("Pizza order. Sizes: small, medium, large. Pizzas: pepperoni, cheese, sausage, "
                       "supreme, veggie, hawaiian. Toppings: extra onions, mushrooms, green peppers, "
                       "olives, pineapple, ham, sauce.")

# batch=True marks an engine whose accept_frame() never returns partials/finals and whose
# real decode cost lands entirely in force_final() -- i.e. it needs ack_first=True so the
# caller isn't left in silence for the whole decode.
STT_ENGINES = {
    "vosk-small": {"batch": False, "ggml": None},
    "whisper-tiny.en+prompt": {"batch": True, "ggml": "ggml-tiny.en-q8_0.bin"},
    "whisper-base.en+prompt": {"batch": True, "ggml": "ggml-base.en-q8_0.bin"},
    # Same model size/quantization/prompt/guard philosophy as whisper-base.en+prompt, different
    # runtime (CTranslate2 via faster-whisper instead of whisper.cpp via pywhispercpp) -- added
    # to compare the two now that the whisper family, not Vosk, is the chosen direction.
    "faster-whisper-base.en+prompt": {"batch": True, "ggml": None},
}
DEFAULT_STT_ENGINE = "faster-whisper-base.en+prompt"


def build_stt(engine: str, models_dir: Path, threads: Optional[int] = None):
    """Construct the StreamingSTT-contract object for --stt engine (see stt.py's docstring
    for the accept_frame/force_final/reset contract every engine here must satisfy).

    threads: override the engine's own default thread count (whisper-family engines default
    to 2). Vosk has no such param and ignores this. Pass 1 when building pooled instances for
    a bounded-concurrency worker (docker/worker.py) -- see docker/README.md "thread caps":
    each instance defaulting to 2 threads, times N concurrent instances, oversubscribes a
    CPU-quota'd container fast.
    """
    if engine not in STT_ENGINES:
        raise ValueError(f"unknown --stt engine {engine!r}; choose from {sorted(STT_ENGINES)}")
    if engine == "vosk-small":
        return StreamingSTT(model_path=str(models_dir / "vosk-model-small-en-us-0.15"))
    kwargs = {} if threads is None else {"threads": threads}
    if engine == "faster-whisper-base.en+prompt":
        from stt_faster_whisper import FasterWhisperSTT
        return FasterWhisperSTT(model_path="base.en", prompt=WHISPER_MENU_PROMPT, **kwargs)
    from stt_whisper import WhisperSTT
    ggml = STT_ENGINES[engine]["ggml"]
    return WhisperSTT(model_path=str(models_dir / "whisper" / ggml), prompt=WHISPER_MENU_PROMPT, **kwargs)


def is_batch_engine(engine: str) -> bool:
    return STT_ENGINES[engine]["batch"]


# ---------------------------------------------------------------------
# INTEGRATION POINT 1 — speculative retrieval on partial transcripts.
# Wire this to your lakewood MenuCandidateRetriever. Keep it read-only:
# warm caches, don't touch the cart. Safe to call repeatedly per turn.
# ---------------------------------------------------------------------
def on_partial(text: str, store_id: str):
    # TODO: from lakewood.retrieval import MenuCandidateRetriever
    # candidates = retriever.search(text, store_id=store_id)
    pass


# ---------------------------------------------------------------------
# INTEGRATION POINT 2 — the real turn, at end-of-speech.
# run_turn() takes an fsm.OrderTurnHandler. Build one from Lakewood-backed
# objects that satisfy the Protocols in intent.py (Corx never imports
# Lakewood):
#   OrderTurnHandler(interpreter=<wraps interpreter.propose>,
#                    validator=..., authorizer=<wraps authorize_cart_mutation>,
#                    session=<wraps session.commit>, responder=...)
# Until then, reference_fsm.build_reference_handler() (testing only).
# ---------------------------------------------------------------------


class PreRollBuffer:
    """
    Rolling window of the most recent frames seen while idle. VAD only fires
    speech_start after a window of speech has been scored, so the audio that
    triggered it is already in the past; replaying this buffer into STT
    recovers the start of the first word.
    """

    def __init__(self, preroll_ms: int = DEFAULT_PREROLL_MS, frame_ms: int = FRAME_MS):
        self._frames: deque = deque(maxlen=max(1, -(-preroll_ms // frame_ms)))

    def push(self, frame: bytes) -> None:
        self._frames.append(frame)

    def drain(self) -> List[bytes]:
        frames = list(self._frames)
        self._frames.clear()
        return frames


def read_frames_from_wav(path: str):
    with wave.open(path, "rb") as wf:
        assert wf.getframerate() == SAMPLE_RATE, f"WAV must be {SAMPLE_RATE}Hz mono 16-bit"
        assert wf.getnchannels() == 1, "WAV must be mono"
        while True:
            frame = wf.readframes(FRAME_BYTES // 2)
            if not frame:
                break
            yield frame


def process_stream(frames: Iterable[bytes], vad: StreamingVAD, stt: StreamingSTT,
                   turn: TurnTimer, store_id: str,
                   preroll_ms: int = DEFAULT_PREROLL_MS,
                   on_speech_end: Optional[Callable[[], None]] = None) -> Tuple[Optional[str], dict]:
    """
    VAD -> STT half of a turn. Returns (final_text, stats). Frames seen
    before speech_start are held in a pre-roll buffer and fed to STT, in
    order and exactly once, when speech_start fires.

    on_speech_end, if given, runs right after the VAD closes the turn and BEFORE
    stt.force_final() -- the ack-first hook point. A batch engine's decode (whisper:
    hundreds of ms to ~1.3s) happens inside force_final(), so anything that must reach
    the caller without waiting on that decode (a neutral "Okay." acknowledgement) has
    to fire here, not after.
    """
    preroll = PreRollBuffer(preroll_ms)
    in_speech = False
    ended_by = None
    final_chunks: List[str] = []
    vad_ms: List[float] = []
    stt_ms: List[float] = []
    total_bytes = 0

    def feed(frame: bytes) -> None:
        t = time.perf_counter()
        partial, final = stt.accept_frame(frame)
        stt_ms.append((time.perf_counter() - t) * 1000)
        if partial:
            turn.mark_partial()
            on_partial(partial, store_id)
        if final:
            # Accumulate: an engine can legitimately emit more than one 'final' inside
            # a turn (Vosk's own endpointer closing a segment early; a chunked batch
            # decoder). Overwriting here silently dropped whichever segment came first.
            final_chunks.append(final)

    def start_speech() -> None:
        nonlocal in_speech
        in_speech = True
        turn.mark("vad_speech_start")
        for buffered in preroll.drain():
            feed(buffered)

    for frame in frames:
        total_bytes += len(frame)
        t = time.perf_counter()
        event = vad.process_frame(frame)
        vad_ms.append((time.perf_counter() - t) * 1000)

        if in_speech:
            feed(frame)
        else:
            preroll.push(frame)
            if event == "speech_start":
                start_speech()

        if event == "speech_end" and in_speech:
            ended_by = "vad"
            break

    if ended_by is None:
        event = vad.flush()
        if event == "speech_start" and not in_speech:
            start_speech()
        if in_speech:
            ended_by = "vad" if event == "speech_end" else "eof"

    if in_speech:
        turn.mark("vad_speech_end")
        if on_speech_end is not None:
            on_speech_end()
        # Always flush, even if a mid-turn final already fired: audio spoken after
        # that final still belongs to this turn and must not be dropped.
        tail = stt.force_final()
        if tail:
            final_chunks.append(tail)
        turn.mark("stt_final")

    final_text = " ".join(final_chunks) if final_chunks else None

    stats = {
        "audio_duration_ms": round(total_bytes / 2 / SAMPLE_RATE * 1000, 1),
        "speech_ended_by": ended_by,
        "vad_frame_ms": vad_ms,
        "stt_frame_ms": stt_ms,
    }
    return final_text, stats


def _p(values: List[float], pct: float) -> float:
    s = sorted(values)
    return s[min(len(s) - 1, int(len(s) * pct / 100))] if s else 0.0


def stream_response(tts: StreamingTTS, segments: List[str]) -> Iterator[bytes]:
    """Synthesize each segment independently, in order (first = short acknowledgement)."""
    for segment in segments:
        yield from tts.synthesize_stream(segment)


def pcm_to_frames(pcm: bytes) -> Iterator[bytes]:
    """Chunk 16 kHz mono PCM16 bytes into transport frames (last one may be short)."""
    for i in range(0, len(pcm), FRAME_BYTES):
        yield pcm[i:i + FRAME_BYTES]


DEFAULT_ACK_TEXT = "Okay."

# The ack text is fixed per call, so re-synthesizing it through Piper on every single turn is
# pure waste -- and it matters under concurrent load (Phase 2 load test). Cache the synthesized
# PCM chunks per (tts instance, text) and replay them on every later turn instead. Keyed by a
# WeakKeyDictionary on the tts instance so a short-lived StreamingTTS (e.g. in a test) doesn't
# leak its cache entry forever.
_ack_audio_cache: "WeakKeyDictionary[StreamingTTS, Dict[str, List[bytes]]]" = WeakKeyDictionary()


def _synthesize_ack(tts: StreamingTTS, text: str) -> List[bytes]:
    per_tts = _ack_audio_cache.setdefault(tts, {})
    cached = per_tts.get(text)
    if cached is None:
        cached = list(tts.synthesize_stream(text))
        per_tts[text] = cached
    return cached


def run_turn(frames: Iterator[bytes], vad: StreamingVAD, stt: StreamingSTT, tts: StreamingTTS,
             fsm: OrderTurnHandler, call_id: str, store_id: str = "test-store",
             persist: bool = True, preroll_ms: int = DEFAULT_PREROLL_MS,
             ack_first: bool = False, ack_text: str = DEFAULT_ACK_TEXT) -> Optional[dict]:
    """
    One caller turn. `frames` must be an iterator: the turn consumes it up to the
    VAD's speech_end, so the next turn continues where this one stopped.
    Returns None only when the VAD found no speech in the remaining audio (stream exhausted).
    If the VAD fired but the recognizer produced no words (a click, a breath), that is still a
    turn: it is returned with fsm_status "no_transcript", the handler and TTS are not touched,
    and the caller keeps listening.

    ack_first: speak a neutral, content-free acknowledgement (ack_text) the instant the VAD
    closes the turn, before the STT decode even starts. Needed for a batch engine (whisper)
    whose decode lands entirely after speech_end -- without this the caller hears dead air for
    the whole decode+FSM time. Marks "ack_first_chunk" (time-to-first-audio) separately from
    "tts_first_chunk" (time-to-meaningful-response, the real read-back/clarify/etc. reply) --
    report the two separately, never collapsed into one "latency" number.

    Suppressed (even when ack_first=True) if fsm.pending OR fsm.awaiting is already set walking
    into this turn -- both mean the PREVIOUS turn left something open that this turn is very
    likely continuing, not starting fresh:
      pending  - an incomplete/held intent (a missing slot); the caller is probably finishing
                 the same thought after a pause ("large..." "...actually medium pepperoni").
      awaiting - a complete order was just read back and the system is waiting on yes/no; a
                 caller who pauses before answering (VAD splits it into two turns) does NOT
                 need a second "Okay." injected between the question they were just asked and
                 the answer they're still forming.
    Only catches turn 2+ of a split order -- turn 1 always acks, since nothing yet shows it's
    part of a longer order. Measured mid-order ack rate: ~41% before the pending check alone,
    ~37% after it (pending suppression catches incomplete-intent splits but not read-back-
    pause splits, which turned out to be the larger remaining share -- see session notes).
    Adding the awaiting check trades away the "Okay." a caller would otherwise hear while
    still thinking about their yes/no answer for the small chance they hear nothing at all in
    that same pause (a mid-sentence hesitation "before" the actual reply). Not verified to
    reduce the rate to zero -- a caller can still pause mid-item before either state is set
    (e.g. between two items in one long confirmed multi-item statement); the delay-then-cancel
    alternative (hold the ack ~150ms, cancel if speech resumes) would catch that case too but
    needs cross-turn audio buffering this architecture doesn't have yet -- bigger change, not
    done here.
    """
    turn = TurnTimer(call_id=call_id, store_id=store_id)
    vad.reset()
    stt.reset()
    ack_first_effective = ack_first and fsm.pending is None and fsm.awaiting is None

    def emit_ack() -> None:
        for _chunk in _synthesize_ack(tts, ack_text):
            turn.mark("ack_first_chunk")
            break  # send_to_caller(chunk) goes here once wired to telephony

    try:
        final_text, stats = process_stream(frames, vad, stt, turn, store_id, preroll_ms,
                                           on_speech_end=emit_ack if ack_first_effective else None)
        if stats["speech_ended_by"] is None:
            return None
        result = None
        if final_text:
            result = fsm.handle(final_text)  # integration point 2
            turn.mark("fsm_done")

            # Streaming TTS for the real (meaningful) response -- mark time-to-first-audio-
            # chunk of THIS reply, which is what the caller waits on once the ack (if any) has
            # already been played. Only the first segment is on the critical path; later
            # segments are synthesized while it plays.
            for _chunk in stream_response(tts, result.segments):
                turn.mark("tts_first_chunk")
                break  # send_to_caller(chunk) goes here once wired to telephony
    finally:
        vad.reset()
        stt.reset()

    vad_ms, stt_ms = stats.pop("vad_frame_ms"), stats.pop("stt_frame_ms")
    stats.update({
        "vad_frame_ms_p50": round(_p(vad_ms, 50), 3),
        "vad_frame_ms_p95": round(_p(vad_ms, 95), 3),
        "vad_frame_ms_max": round(max(vad_ms, default=0.0), 3),
        "stt_frame_ms_p50": round(_p(stt_ms, 50), 3),
        "stt_frame_ms_p95": round(_p(stt_ms, 95), 3),
        "endpoint_silence_ms": vad.config.silence_ms,
        "preroll_ms": preroll_ms,
        "fsm_status": result.status if result else "no_transcript",
        "response_segments": result.segments if result else [],
        "first_segment_words": len(result.segments[0].split()) if result else 0,
        "unparsed_spans": [sp.text for sp in result.intent.unparsed] if result else [],
        "connectors": [sp.text for sp in result.intent.connectors] if result else [],
        "fillers": [sp.text for sp in result.intent.fillers] if result else [],
        "closings": [sp.text for sp in result.intent.closings] if result else [],
    })
    return turn.finish(transcript=final_text or "", response=result.response if result else "",
                       extra=stats, persist=persist)


def run_turns(frames: Iterable[bytes], vad: StreamingVAD, stt: StreamingSTT, tts: StreamingTTS,
              fsm: OrderTurnHandler, call_id: str, persist: bool = True,
              preroll_ms: int = DEFAULT_PREROLL_MS, max_turns: int = 6,
              ack_first: bool = False, ack_text: str = DEFAULT_ACK_TEXT) -> List[dict]:
    """
    Run as many turns as the frame stream contains, WITHOUT resetting the handler.
    VAD ending a turn early (mid-sentence pause) simply starts the next turn on the
    remaining audio, and the handler merges the held, incomplete order into it.
    """
    stream = iter(frames)
    records: List[dict] = []
    for n in range(1, max_turns + 1):
        rec = run_turn(stream, vad, stt, tts, fsm, call_id=f"{call_id}-t{n}", persist=persist,
                       preroll_ms=preroll_ms, ack_first=ack_first, ack_text=ack_text)
        if rec is None:
            break
        records.append(rec)
    return records


def run_conversation(wav_path: str, vad: StreamingVAD, stt: StreamingSTT, tts: StreamingTTS,
                     fsm: OrderTurnHandler, call_id: str, persist: bool = True,
                     preroll_ms: int = DEFAULT_PREROLL_MS, max_turns: int = 6,
                     ack_first: bool = False, ack_text: str = DEFAULT_ACK_TEXT) -> List[dict]:
    """Fresh handler state, then every turn found in one 16 kHz mono WAV."""
    fsm.reset()
    return run_turns(read_frames_from_wav(wav_path), vad, stt, tts, fsm, call_id, persist,
                     preroll_ms, max_turns, ack_first, ack_text)


def warm_up(wav_path: str, vad: StreamingVAD, stt: StreamingSTT, tts: StreamingTTS) -> None:
    """One full pass, never logged, so first-call costs (ONNX/Vosk/Piper lazy init) are excluded."""
    run_conversation(wav_path, vad, stt, tts, build_reference_handler(), call_id="warm-up",
                     persist=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("wav")
    ap.add_argument("--runs", type=int, default=DEFAULT_RUNS)
    ap.add_argument("--preroll-ms", type=int, default=DEFAULT_PREROLL_MS)
    ap.add_argument("--stt", choices=sorted(STT_ENGINES), default=DEFAULT_STT_ENGINE)
    ap.add_argument("--no-ack-first", action="store_true",
                    help="disable the ack-first prototype even for a batch (whisper) engine")
    args = ap.parse_args()

    models_dir = Path(__file__).parent / "models"
    ack_first = is_batch_engine(args.stt) and not args.no_ack_first

    vad = StreamingVAD()
    stt = build_stt(args.stt, models_dir)
    tts = StreamingTTS(voice_path=str(models_dir / "en_US-amy-medium.onnx"))
    fsm = build_reference_handler()

    warm_up(args.wav, vad, stt, tts)
    for i in range(args.runs):
        records = run_conversation(args.wav, vad, stt, tts, fsm, call_id=f"local-test-{i + 1:03d}",
                                   preroll_ms=args.preroll_ms, ack_first=ack_first)
        if not records:
            print(f"run {i + 1}: No speech detected in file.")
        for rec in records:
            first_audio = rec.get("first_audio_wait_ms")
            meaningful = rec.get("post_speech_wait_ms")
            # Two separate figures, never blended: with ack_first, first_audio is the
            # near-instant "Okay.", meaningful is the real reply after STT+FSM finish.
            bits = []
            if first_audio is not None:
                bits.append(f"time-to-first-audio={first_audio:.1f}ms")
            bits.append(f"time-to-meaningful-response={meaningful:.1f}ms" if meaningful is not None
                       else "(nothing recognized, no reply)")
            print(f"run {i + 1}: {rec['transcript']!r} -> [{rec['fsm_status']}] {rec['response']!r}  "
                  + " ".join(bits))

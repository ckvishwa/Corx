"""
Latency instrumentation harness — same core as before, extended with
first-class support for partial-transcript checkpoints, since that's the
piece that actually proves whether streaming STT is hiding latency versus
a batch engine.

Usage inside orchestrator.py's turn loop:

    turn = TurnTimer(call_id=call_id)
    ...
    turn.mark("vad_speech_start")
    turn.mark_partial()              # call once per partial transcript received
    turn.mark_partial()
    turn.mark("vad_speech_end")
    turn.mark("stt_final")
    turn.mark("fsm_done")
    turn.mark("tts_first_chunk")
    turn.finish(transcript=..., response=...)

The point of mark_partial(): "vad_speech_start_to_first_partial_ms" tells
you how much of the STT work happened *while the caller was still
talking* — time that's invisible to them versus time they're actually
waiting in silence after they stop.
"""

import json
import time
import threading
from pathlib import Path
from dataclasses import dataclass, field

LOG_PATH = Path("latency_log.jsonl")
_lock = threading.Lock()


@dataclass
class TurnTimer:
    call_id: str
    store_id: str = "unknown"
    _t0: float = field(default_factory=time.perf_counter)
    _marks: dict = field(default_factory=dict)
    _partial_count: int = 0

    def mark(self, stage: str) -> float:
        elapsed_ms = (time.perf_counter() - self._t0) * 1000
        self._marks[stage] = round(elapsed_ms, 2)
        return elapsed_ms

    def mark_partial(self) -> float:
        """Call once per partial transcript. Auto-numbers so repeated
        partials in one turn don't collide as dict keys."""
        self._partial_count += 1
        return self.mark(f"stt_partial_{self._partial_count}")

    def finish(self, transcript: str = "", response: str = "", extra: dict | None = None,
               persist: bool = True):
        stages = list(self._marks.items())  # insertion order preserved
        deltas = {}
        prev_time = 0.0
        prev_name = "turn_start"
        for name, t in stages:
            deltas[f"{prev_name}_to_{name}_ms"] = round(t - prev_time, 2)
            prev_time = t
            prev_name = name

        record = {
            "ts": time.time(),
            "call_id": self.call_id,
            "store_id": self.store_id,
            "transcript": transcript,
            "response": response,
            "checkpoints_ms": self._marks,
            "stage_deltas_ms": deltas,
            "partial_count": self._partial_count,
            "total_ms": prev_time,
        }
        # What the caller experiences as silence once they stop talking.
        # Excludes the VAD endpoint silence (extra["endpoint_silence_ms"]),
        # which is audio time and is not spent when a WAV is fed fast.
        # Two DIFFERENT numbers, never collapsed into one "latency": with ack_first,
        # first_audio_wait_ms is when the caller hears anything at all (the neutral
        # ack); post_speech_wait_ms is when they hear the actual answer to what they
        # said (read-back/clarify/etc.) -- for a batch STT engine these can differ by
        # its whole decode time.
        if "vad_speech_end" in self._marks and "ack_first_chunk" in self._marks:
            record["first_audio_wait_ms"] = round(
                self._marks["ack_first_chunk"] - self._marks["vad_speech_end"], 2)
        if "vad_speech_end" in self._marks and "tts_first_chunk" in self._marks:
            record["post_speech_wait_ms"] = round(
                self._marks["tts_first_chunk"] - self._marks["vad_speech_end"], 2)
        if extra:
            record.update(extra)

        if persist:
            with _lock:
                with LOG_PATH.open("a") as f:
                    f.write(json.dumps(record) + "\n")

        return record


def _percentile(values, pct):
    if not values:
        return None
    s = sorted(values)
    k = (len(s) - 1) * (pct / 100)
    f, c = int(k), min(int(k) + 1, len(s) - 1)
    if f == c:
        return s[f]
    return s[f] + (s[c] - s[f]) * (k - f)


def _stage_ms(record: dict, start: str, end: str):
    c = record.get("checkpoints_ms", {})
    return c[end] - c[start] if start in c and end in c else None


def analyze(log_path: Path = LOG_PATH):
    if not log_path.exists():
        print(f"No log file at {log_path} yet - run some test calls first.")
        return

    all_records = [json.loads(line) for line in log_path.read_text().splitlines() if line.strip()]
    # Records from before post-speech tracking existed lack this field.
    records = [r for r in all_records if "post_speech_wait_ms" in r]
    if not records:
        print("No usable turns in log (need records with post_speech_wait_ms).")
        return
    skipped = len(all_records) - len(records)
    print(f"Analyzed {len(records)} turns (warm-up passes are never logged)"
          + (f"; ignored {skipped} older records without post-speech data" if skipped else "") + "\n")

    def col(fn):
        vals = [v for v in (fn(r) for r in records) if v is not None]
        return vals

    stages = [
        ("Ack TTS (speech_end -> ack chunk)", lambda r: _stage_ms(r, "vad_speech_end", "ack_first_chunk")),
        ("STT finalize (speech_end -> stt_final)", lambda r: _stage_ms(r, "vad_speech_end", "stt_final")),
        ("FSM (stt_final -> fsm_done)", lambda r: _stage_ms(r, "stt_final", "fsm_done")),
        ("TTS first chunk (fsm_done -> chunk)", lambda r: _stage_ms(r, "fsm_done", "tts_first_chunk")),
        ("TIME-TO-FIRST-AUDIO (speech_end -> ack chunk)", lambda r: r.get("first_audio_wait_ms")),
        ("TIME-TO-MEANINGFUL-RESPONSE (speech_end -> reply chunk)", lambda r: r["post_speech_wait_ms"]),
        ("Total (turn start -> reply chunk)", lambda r: r["total_ms"]),
    ]

    print(f"{'Stage':42s} {'p50 (ms)':>10s} {'p95 (ms)':>10s} {'max (ms)':>10s}")
    print("-" * 74)
    vad_p50 = col(lambda r: r.get("vad_frame_ms_p95"))
    if vad_p50:
        print(f"{'VAD compute per 20ms frame (p95 of frames)':42s} "
              f"{_percentile(vad_p50,50):10.2f} {_percentile(vad_p50,95):10.2f} {max(vad_p50):10.2f}")
    for name, fn in stages:
        vals = col(fn)
        if vals:
            print(f"{name:42s} {_percentile(vals,50):10.1f} {_percentile(vals,95):10.1f} {max(vals):10.1f}")
    print("-" * 74)

    audio = col(lambda r: r.get("audio_duration_ms"))
    sil = col(lambda r: r.get("endpoint_silence_ms"))
    if audio:
        print(f"Audio fed until speech_end (not latency):{_percentile(audio,50):.0f} ms")
    if sil:
        print(f"VAD endpoint silence (audio time):   {sil[0]:.0f} ms  "
              f"<- caller also waits this long before speech_end fires; NOT in the numbers above")
    first = col(lambda r: _stage_ms(r, "vad_speech_start", "stt_partial_1"))
    if first:
        print(f"speech_start -> first partial:       {_percentile(first,50):.1f} ms (fast-fed WAV, not real time)")
    print("\nNote: WAVs are fed faster than real time, so Total includes file processing and is not "
          "caller-perceived. Report TIME-TO-FIRST-AUDIO and TIME-TO-MEANINGFUL-RESPONSE separately, "
          "never blended into one 'latency' figure -- with ack_first (batch STT engines) they can "
          "differ by the whole decode time. Target 600ms is for meaningful-response; a fast ack alone "
          "does not clear the bar.")


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "analyze":
        analyze()
    else:
        print("Import TurnTimer into orchestrator.py, run test calls, then:")
        print("  python latency_harness.py analyze")

"""
Minimal warm, shared-model worker pool: builds each pool slot's VAD/STT/TTS ONCE (not per
call), then dispatches N concurrent calls onto a small ThreadPoolExecutor via asyncio.

Deliberately small -- this is the skeleton Task 6's LiveKit agent will build on top of, not
a production call router. It has no network listener (see docker/README.md: no server exists
anywhere in this codebase); it takes a fixed list of calls, runs them, and prints one JSON
report. Model weights are still loaded once per pool slot and reused across every call routed
to that slot, which is the actual point -- call_once.py's one-fresh-process-per-call design
was never production-representative, this is closer.

Why a THREAD pool, not a process pool or literal shared instance: StreamingVAD/StreamingSTT
hold per-call mutable state (accept_frame/reset()) and are not safe for two calls to touch at
once -- each pool slot gets its OWN instances (loaded once, in its own thread, on first use),
so slots never share state, only the CPU budget. threads (not asyncio tasks) are needed
because the actual decode work is CPU-bound native code (whisper.cpp/ctranslate2/onnxruntime),
which releases the GIL during compute -- asyncio alone wouldn't parallelize any of it.

Every pooled model instance is built with threads=1 / intra_op_threads=1 -- see
docker/README.md "thread caps": each instance defaulting to its own library's default (2, or
onnxruntime's CPU-count autodetect) multiplied by N concurrent instances oversubscribes a
CPU-quota'd container badly (measured: 25 OS threads for a SINGLE decode before this fix).
pool_size is the actual thread budget; per-instance thread counts stay at 1 so pool_size
threads is the ceiling on live compute threads, matching the CPU quota instead of exceeding it.

Usage (inside the container):
    python3 docker/worker.py --engine whisper-base.en+prompt --concurrency 4 --pool-size 2
"""
import argparse
import asyncio
import dataclasses
import json
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path("/app")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "benchmarks"))

TAIL_SILENCE_MS = 700
_local = threading.local()


def _warm(engine: str, models_dir: Path) -> None:
    """Build this worker thread's VAD/STT/TTS ONCE. Idempotent per thread -- a second call on
    an already-warm thread (e.g. concurrency > pool_size, so a slot serves multiple calls) is
    a no-op, not a reload."""
    if getattr(_local, "warm", False):
        return
    import orchestrator
    from tts import StreamingTTS
    from vad import StreamingVAD

    _local.vad = StreamingVAD()
    _local.stt = orchestrator.build_stt(engine, models_dir, threads=1)
    _local.tts = StreamingTTS(voice_path=str(models_dir / "en_US-amy-medium.onnx"),
                              intra_op_threads=1, inter_op_threads=1)
    _local.warm = True


def _call_sync(engine: str, models_dir: Path, stream_id: str, order_wav: str, confirm_wav: str,
               reference: str, expected_order: dict, codec: bool) -> dict:
    """Runs on a pool worker thread. Assumes _warm() already ran on this thread (run_pool
    guarantees this by warming every slot before any real call is submitted)."""
    import orchestrator
    from reference_fsm import build_reference_handler
    from scoring import item_recovery, wer
    from telephony import load_recording

    t_wall0 = time.perf_counter()
    result = {"stream_id": stream_id, "error": None}
    try:
        _warm(engine, models_dir)   # no-op if already warm; safety net if warm-up was skipped
        vad, stt, tts = _local.vad, _local.stt, _local.tts
        fsm = build_reference_handler()   # cheap, rule-based -- unlike vad/stt/tts, rebuilt per call
        ack_first = orchestrator.is_batch_engine(engine)

        # Which pool slot (OS thread) served this call, and whether it's the first call that
        # slot has served -- the ack PCM is synthesized once per (tts instance, text) and
        # cached (orchestrator._synthesize_ack), so the first call on a slot pays a real
        # synth cost (tens of ms) and every later call on the SAME slot replays cached audio
        # in microseconds. Both are correct, not a bug -- recorded here so the report can
        # show them as two different things instead of one misleadingly-blended number.
        _local.calls_served = getattr(_local, "calls_served", 0) + 1
        is_first_call_on_slot = _local.calls_served == 1
        result["thread_id"] = threading.get_ident()
        result["is_first_call_on_slot"] = is_first_call_on_slot

        def load_clip(path: str) -> bytes:
            pcm, _rate = load_recording(path, codec=codec)
            return pcm + bytes(32 * TAIL_SILENCE_MS)

        order_pcm = load_clip(order_wav)
        confirm_pcm = load_clip(confirm_wav)
        order_recs = orchestrator.run_turns(
            orchestrator.pcm_to_frames(order_pcm), vad, stt, tts, fsm,
            call_id=f"worker-{stream_id}-order", persist=False, ack_first=ack_first,
        )
        yes_recs = orchestrator.run_turns(
            orchestrator.pcm_to_frames(confirm_pcm), vad, stt, tts, fsm,
            call_id=f"worker-{stream_id}-yes", persist=False, ack_first=ack_first, max_turns=1,
        )
        all_recs = order_recs + yes_recs

        hyp = " ".join(r["transcript"] for r in order_recs if r.get("transcript"))
        errors, n_ref, w = wer(reference, hyp)
        committed = [dataclasses.asdict(it) for it in fsm.session.committed]
        rec = item_recovery(expected_order["items"], committed, [])
        final_status = next((r["fsm_status"] for r in reversed(all_recs)
                            if r["fsm_status"] != "no_transcript"), "no_speech")

        result.update({
            "engine": engine, "ack_first": ack_first, "turns": len(all_recs),
            "hypothesis": hyp, "wer": round(w, 3), "committed_ok": rec["all_recovered"],
            "final_status": final_status,
            "ttfa_ms": [r["first_audio_wait_ms"] for r in all_recs if "first_audio_wait_ms" in r],
            "ttmr_ms": [r["post_speech_wait_ms"] for r in all_recs if "post_speech_wait_ms" in r],
        })
    except Exception:
        result["error"] = traceback.format_exc()

    result["total_s"] = round(time.perf_counter() - t_wall0, 3)
    return result


CallArgs = Tuple[str, str, str, str, dict, bool]   # stream_id, order_wav, confirm_wav, reference, expected_order, codec


async def run_pool(engine: str, models_dir: Path, pool_size: int,
                   calls: List[CallArgs]) -> Tuple[float, List[dict]]:
    """Returns (cold_start_s, results). cold_start_s is the ONE-TIME cost of warming every
    pool slot -- deliberately measured and returned separately, never mixed into a per-call
    number, so per-call ttfa_ms/ttmr_ms/total_s below are steady-state, not cold."""
    executor = ThreadPoolExecutor(max_workers=pool_size)
    loop = asyncio.get_running_loop()

    t_cold0 = time.perf_counter()
    # Submit exactly pool_size warm-up tasks so every thread the executor will ever create
    # gets warmed before any real call is submitted -- ThreadPoolExecutor creates threads
    # lazily up to max_workers as tasks arrive, so this forces all of them into existence now.
    await asyncio.gather(*[loop.run_in_executor(executor, _warm, engine, models_dir)
                          for _ in range(pool_size)])
    cold_start_s = time.perf_counter() - t_cold0

    results = await asyncio.gather(*[
        loop.run_in_executor(executor, _call_sync, engine, models_dir, *c) for c in calls
    ])
    executor.shutdown(wait=True)
    return cold_start_s, list(results)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", required=True)
    ap.add_argument("--concurrency", type=int, required=True)
    ap.add_argument("--pool-size", type=int, default=2,
                    help="max live compute threads -- match this to the container's --cpus quota")
    ap.add_argument("--models-dir", default="/models")
    ap.add_argument("--audio-dir", default="/audio")
    ap.add_argument("--manifest", default="/audio/manifest_real.json")
    ap.add_argument("--no-degrade", action="store_true",
                    help="source WAVs are already 8kHz mu-law degraded -- do not round-trip again")
    args = ap.parse_args()

    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    usable = [e for e in manifest if not e.get("rerecord_pending")]
    if len(usable) < args.concurrency:
        print(json.dumps({"error": f"need {args.concurrency} usable manifest entries, "
                                   f"found {len(usable)}"}))
        sys.exit(2)
    picked = usable[:args.concurrency]
    codec = not args.no_degrade

    calls: List[CallArgs] = [
        (str(i), f"{args.audio_dir}/{e['wav']}", f"{args.audio_dir}/yes.wav",
         e["reference"], e["expected_order"], codec)
        for i, e in enumerate(picked)
    ]

    pool_size = min(args.pool_size, args.concurrency)
    cold_start_s, results = asyncio.run(run_pool(args.engine, Path(args.models_dir), pool_size, calls))

    print(json.dumps({
        "cold_start_s": round(cold_start_s, 3), "pool_size": pool_size,
        "concurrency": args.concurrency, "engine": args.engine, "results": results,
    }))


if __name__ == "__main__":
    main()

"""
Runs ONE call (one order recording + its "yes" confirmation) through the full pipeline
(VAD -> STT -> reference FSM -> TTS) inside this container, and prints ONE JSON line to
stdout. Meant to be invoked via `docker exec` by the host-side load-test driver (see
docker/run_4call_loadtest.ps1) -- see docker/README.md for why the driver stays outside
the container while this script runs inside it.

Honesty note (see docker/README.md "what this does and does not measure"): there is no
persistent server in this codebase, so every invocation of this script is a fresh process
that builds its own VAD/STT/TTS/FSM instances from scratch. "cold_start_s" below IS the
real, honestly-measured cost of that -- it is not a stand-in for a warm-handler number,
because this codebase has no warm handler to measure. Flagged, not invented.

Usage (inside the container):
    python3 docker/call_once.py --stream-id 0 --order-wav /audio/real_u01_single_toppings.wav \
        --confirm-wav /audio/yes.wav --reference "..." --expected-order-json '{"items": [...]}' \
        --engine whisper-base.en+prompt --models-dir /models
"""
import argparse
import dataclasses
import json
import sys
import time
import traceback
from pathlib import Path

ROOT = Path("/app")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "benchmarks"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stream-id", required=True)
    ap.add_argument("--order-wav", required=True)
    ap.add_argument("--confirm-wav", required=True)
    ap.add_argument("--reference", required=True)
    ap.add_argument("--expected-order-json", required=True)
    ap.add_argument("--engine", default=None)
    ap.add_argument("--models-dir", default="/models")
    ap.add_argument("--no-degrade", action="store_true",
                    help="the source WAV is already 8kHz mu-law degraded -- resample only, "
                        "do NOT round-trip it through the codec a second time")
    args = ap.parse_args()

    t_wall0 = time.perf_counter()
    result = {"stream_id": args.stream_id, "error": None}
    try:
        import orchestrator
        from reference_fsm import build_reference_handler
        from scoring import item_recovery, wer
        from telephony import load_recording
        from tts import StreamingTTS
        from vad import StreamingVAD

        engine = args.engine or orchestrator.DEFAULT_STT_ENGINE
        models_dir = Path(args.models_dir)

        t_cold0 = time.perf_counter()
        vad = StreamingVAD()
        stt = orchestrator.build_stt(engine, models_dir)
        tts = StreamingTTS(voice_path=str(models_dir / "en_US-amy-medium.onnx"))
        fsm = build_reference_handler()
        cold_start_s = time.perf_counter() - t_cold0

        ack_first = orchestrator.is_batch_engine(engine)
        codec = not args.no_degrade
        TAIL_SILENCE_MS = 700

        def load_clip(path: str) -> bytes:
            pcm, _rate = load_recording(path, codec=codec)
            return pcm + bytes(32 * TAIL_SILENCE_MS)

        order_pcm = load_clip(args.order_wav)
        confirm_pcm = load_clip(args.confirm_wav)

        order_recs = orchestrator.run_turns(
            orchestrator.pcm_to_frames(order_pcm), vad, stt, tts, fsm,
            call_id=f"docker-{args.stream_id}-order", persist=False, ack_first=ack_first,
        )
        yes_recs = orchestrator.run_turns(
            orchestrator.pcm_to_frames(confirm_pcm), vad, stt, tts, fsm,
            call_id=f"docker-{args.stream_id}-yes", persist=False, ack_first=ack_first, max_turns=1,
        )
        all_recs = order_recs + yes_recs

        hyp = " ".join(r["transcript"] for r in order_recs if r.get("transcript"))
        errors, n_ref, w = wer(args.reference, hyp)
        expected_order = json.loads(args.expected_order_json)
        committed = [dataclasses.asdict(it) for it in fsm.session.committed]
        rec = item_recovery(expected_order["items"], committed, [])
        final_status = next((r["fsm_status"] for r in reversed(all_recs)
                            if r["fsm_status"] != "no_transcript"), "no_speech")

        result.update({
            "cold_start_s": round(cold_start_s, 3),
            "engine": engine,
            "ack_first": ack_first,
            "turns": len(all_recs),
            "hypothesis": hyp,
            "wer": round(w, 3),
            "committed_ok": rec["all_recovered"],
            "final_status": final_status,
            "ttfa_ms": [r["first_audio_wait_ms"] for r in all_recs if "first_audio_wait_ms" in r],
            "ttmr_ms": [r["post_speech_wait_ms"] for r in all_recs if "post_speech_wait_ms" in r],
        })
    except Exception:
        result["error"] = traceback.format_exc()

    result["total_s"] = round(time.perf_counter() - t_wall0, 3)
    print(json.dumps(result))


if __name__ == "__main__":
    main()

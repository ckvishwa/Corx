"""
Run every manifest utterance through the full pipeline (VAD -> STT -> reference
FSM -> TTS) and report WER, item-level order recovery, and post-speech latency,
per Vosk model and per vocabulary mode (open vs grammar).

Synthetic mode (default): manifest.json + WAVs from make_synthetic.py. Clean
Piper speech - only validates the harness, says nothing about real accuracy.

    python benchmarks/run_benchmark.py
    python benchmarks/run_benchmark.py --vosk-model models/vosk-model-small-en-us-0.15 \
        --vosk-model models/vosk-model-en-us-0.22-lgraph --grammar benchmarks/menu_vocab.json

Real mode (--real): human recordings only; nothing is synthesized. Reads
manifest_real.json and, from benchmarks/utterances/, for each entry:
  * its recording (entry["wav"], e.g. real_u01_single_toppings.wav), and
  * a spoken "yes" for the read-back (entry["confirm_wav"], default yes.wav).
Any WAV soundfile can open, any sample rate; it is mixed to mono and put through
an 8 kHz mu-law round trip back to 16 kHz (skip with --already-degraded if the
files already went through a phone codec). The order clip is fed first, then the
"yes" clip, into one conversation, so each order is scored end to end. Each clip
gets 700 ms of digital silence appended so the VAD can close the turn; no audio
is generated. If any recording is missing the run stops before doing anything.

    python benchmarks/run_benchmark.py --real

Real-mode options:
  --no-degrade (alias --real-no-degrade)  skip the mu-law round trip: recordings are only resampled to
                                          16 kHz, to separate "the STT model is weak" from "the phone
                                          degradation hurts". Results go to results_real_nodegrade.json.
  --recordings-dir DIR                    read the recordings from DIR instead of benchmarks/utterances/
                                          (see convert_recordings.py for making wideband 16 kHz WAVs).
A warning is printed when the recordings carry almost no energy above 4 kHz: they are then already
narrowband, and "no degrade" is not wideband.
"""

import argparse
import dataclasses
import json
import statistics
import sys
import time
import wave
from pathlib import Path
from typing import Dict, List, Optional

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).parent))

import orchestrator  # noqa: E402
from reference_fsm import build_reference_handler  # noqa: E402
from scoring import item_recovery, percentile, wer  # noqa: E402
from stt import StreamingSTT, load_grammar  # noqa: E402
from tts import StreamingTTS  # noqa: E402
from vad import StreamingVAD  # noqa: E402

UTT_DIR = Path(__file__).parent / "utterances"
DEFAULT_MODEL = ROOT / "models" / "vosk-model-small-en-us-0.15"
REAL_MANIFEST = UTT_DIR / "manifest_real.json"
DEFAULT_CONFIRM_WAV = "yes.wav"
TAIL_SILENCE_MS = 700


def wav_duration_ms(path: Path) -> float:
    with wave.open(str(path), "rb") as wf:
        return wf.getnframes() / wf.getframerate() * 1000


def _final_status(recs: List[dict]) -> str:
    """Last real outcome; a trailing no_transcript blip (VAD fired, no words) is not an outcome."""
    real = [r for r in recs if r["fsm_status"] != "no_transcript"]
    return real[-1]["fsm_status"] if real else "no_speech"


def _waits(recs: List[dict]) -> List[float]:
    return [r["post_speech_wait_ms"] for r in recs if "post_speech_wait_ms" in r]


def _ack_waits(recs: List[dict]) -> List[float]:
    """time-to-first-audio (ack_first only); see _waits() for time-to-meaningful-response.
    Kept as a SEPARATE series throughout -- never averaged together into one 'latency'."""
    return [r["first_audio_wait_ms"] for r in recs if "first_audio_wait_ms" in r]


def _finalize(recs: List[dict]) -> List[float]:
    """vad_speech_end -> stt_final: how long the recognizer takes to close out a turn."""
    out = []
    for r in recs:
        c = r.get("checkpoints_ms", {})
        if "vad_speech_end" in c and "stt_final" in c:
            out.append(c["stt_final"] - c["vad_speech_end"])
    return out


def _score(entry: dict, fsm, transcripts: List[str]) -> Dict:
    """WER + item-level recovery of what the pipeline understood from the order audio."""
    hyp = " ".join(transcripts)
    errors, n_ref, w = wer(entry["reference"], hyp)
    intent = fsm.last_intent
    parsed = [dataclasses.asdict(it) for it in intent.items] if intent else []
    rec = item_recovery(entry["expected_order"]["items"], parsed, [s.text for s in fsm.unparsed_log])
    return {
        "id": entry["id"],
        "reference": entry["reference"],
        "turn_transcripts": transcripts,
        "hypothesis": hyp,
        "errors": errors,
        "ref_words": n_ref,
        "wer": w,
        "fields_found": rec["found"],
        "fields_required": rec["required"],
        "order_errors": rec["errors"],
        "all_fields": rec["all_recovered"],
        "unparsed_spans": [s.text for s in fsm.unparsed_log],
        "connectors": [s.text for s in fsm.connector_log],
    }


def evaluate(entry: dict, vad, stt, tts, repeats: int, preroll_ms: int) -> Dict:
    wav = UTT_DIR / entry["wav"]
    post, total = [], []
    first_records: List[dict] = []
    first_fsm = None
    for i in range(repeats):
        fsm = build_reference_handler()
        recs = orchestrator.run_conversation(str(wav), vad, stt, tts, fsm,
                                             call_id=f"bench-{entry['id']}-{i}",
                                             persist=False, preroll_ms=preroll_ms)
        post += _waits(recs)
        total += [r["total_ms"] for r in recs if "post_speech_wait_ms" in r]
        if i == 0:
            first_records, first_fsm = recs, fsm

    out = _score(entry, first_fsm, [r["transcript"] for r in first_records])
    fed = first_records[0]["audio_duration_ms"] if first_records else None
    end = entry.get("speech_end_ms")
    # VAD ended the first turn before the caller finished speaking.
    split = None if (end is None or fed is None) else fed < end
    out.update({
        "turns": len(first_records),
        "split": split,
        "final_status": _final_status(first_records),
        "post_speech_wait_ms": post,
        "total_ms": total,
        "wav_ms": round(wav_duration_ms(wav)),
    })
    return out


# ----------------------------------------------------------------- real mode

def confirm_path(entry: dict, rec_dir: Optional[Path] = None) -> Path:
    return (rec_dir or UTT_DIR) / entry.get("confirm_wav", DEFAULT_CONFIRM_WAV)


def missing_recordings(entries: List[dict], rec_dir: Optional[Path] = None) -> List[Path]:
    base = rec_dir or UTT_DIR
    needed = {base / e["wav"] for e in entries} | {confirm_path(e, rec_dir) for e in entries}
    return sorted(p for p in needed if not p.exists())


def load_clip(path: Path, codec: bool) -> bytes:
    from telephony import load_recording

    pcm, _rate = load_recording(str(path), codec=codec)
    return pcm + bytes(32 * TAIL_SILENCE_MS)  # 16 kHz PCM16: 32 bytes/ms of silence


def _simulate_truthful_confirmation(entry: dict, vad, stt, tts, order_pcm: bytes, preroll_ms: int,
                                    ack_first: bool, call_prefix: str) -> Dict:
    """
    Two safety metrics, not one -- see docker/README.md-style honesty framing applied here:
    blind_yes (the benchmark's normal path, above) always plays a recorded "yes" regardless of
    whether the read-back was right. truthful simulates a caller who actually listens: compare
    the read-back's STRUCTURED order (what the system will commit if told yes) against
    expected_order; answer "yes" by text if they match, "no" by text if they don't, and stop --
    no further correction, matching a caller who just hangs up confused rather than debugging
    the system's mistake for it. Runs the order audio a second time into a FRESH handler so it
    never shares state with the blind_yes path above.
    """
    fsm = build_reference_handler()
    order_recs = orchestrator.run_turns(orchestrator.pcm_to_frames(order_pcm), vad, stt, tts, fsm,
                                        call_prefix + "-truthful-order", persist=False,
                                        preroll_ms=preroll_ms, ack_first=ack_first)
    readback_items: List[dict] = []
    if fsm.awaiting is not None:
        readback_items = [dataclasses.asdict(it) for it in fsm.awaiting.items]
        matches = item_recovery(entry["expected_order"]["items"], readback_items, [])["all_recovered"]
        fsm.handle("yes" if matches else "no")   # text-simulated caller, no audio/STT involved
    committed = [dataclasses.asdict(it) for it in fsm.session.committed]
    ok = item_recovery(entry["expected_order"]["items"], committed, [])["all_recovered"]
    final_status = "committed" if committed else ("confirm" if fsm.awaiting is not None
                   else "clarify" if fsm.pending is not None else "no_confirm_reached")
    return {
        "truthful_committed_ok": ok,
        "truthful_unsafe": (not ok) and bool(committed),
        "truthful_final_status": final_status,
        "truthful_readback_items": readback_items,
        "truthful_committed_items": committed,
    }


def evaluate_real(entry: dict, vad, stt, tts, repeats: int, preroll_ms: int, codec: bool,
                  rec_dir: Optional[Path] = None, ack_first: bool = False) -> Dict:
    order_pcm = load_clip((rec_dir or UTT_DIR) / entry["wav"], codec)
    yes_pcm = load_clip(confirm_path(entry, rec_dir), codec)
    post: List[float] = []
    ack: List[float] = []
    finalize: List[float] = []
    frame_p95: List[float] = []
    first: Optional[Dict] = None
    for i in range(repeats):
        fsm = build_reference_handler()
        call = f"real-{entry['id']}-{i}"
        order_recs = orchestrator.run_turns(orchestrator.pcm_to_frames(order_pcm), vad, stt, tts, fsm,
                                            call + "-order", persist=False, preroll_ms=preroll_ms,
                                            ack_first=ack_first)
        scored = _score(entry, fsm, [r["transcript"] for r in order_recs])  # before the "yes"
        yes_recs = orchestrator.run_turns(orchestrator.pcm_to_frames(yes_pcm), vad, stt, tts, fsm,
                                          call + "-yes", persist=False, preroll_ms=preroll_ms, max_turns=1,
                                          ack_first=ack_first)
        all_recs = order_recs + yes_recs
        post += _waits(all_recs)
        ack += _ack_waits(all_recs)
        finalize += _finalize(all_recs)
        frame_p95 += [r["stt_frame_ms_p95"] for r in all_recs if "stt_frame_ms_p95" in r]
        if i == 0:
            committed = [dataclasses.asdict(it) for it in fsm.session.committed]
            ok = item_recovery(entry["expected_order"]["items"], committed, [])["all_recovered"]
            final_status = _final_status(all_recs)
            truthful = _simulate_truthful_confirmation(entry, vad, stt, tts, order_pcm, preroll_ms,
                                                       ack_first, call + "-t0")
            scored.update({
                "confirm_transcript": yes_recs[0]["transcript"] if yes_recs else None,
                "turns": len(all_recs),
                "clarification_turns": sum(r["fsm_status"] == "clarify" for r in all_recs),
                "final_status": final_status,
                "empty_turns": sum(r["fsm_status"] == "no_transcript" for r in all_recs),
                "committed_ok": ok,
                "committed_items": committed,
                "blind_yes_unsafe": (not ok) and final_status == "committed",
                **truthful,
            })
            first = scored
    first["post_speech_wait_ms"] = post
    first["first_audio_wait_ms"] = ack
    first["stt_finalize_ms"] = finalize
    first["stt_frame_ms_p95"] = frame_p95
    return first


# ----------------------------------------------------------------- reporting

def _aggregate(results: List[dict]) -> Dict:
    all_post = [v for r in results for v in r["post_speech_wait_ms"]]
    all_ack = [v for r in results for v in r.get("first_audio_wait_ms", [])]
    err, words = sum(r["errors"] for r in results), sum(r["ref_words"] for r in results)
    out = {
        "corpus_wer": err / words if words else None,
        "mean_utterance_wer": statistics.mean(r["wer"] for r in results),
        "orders_exactly_recovered": f"{sum(r['all_fields'] for r in results)}/{len(results)}",
        # time-to-meaningful-response (the real read-back/clarify/etc. reply)
        "post_speech_p50": percentile(all_post, 50),
        "post_speech_p95": percentile(all_post, 95),
        "n_turns": len(all_post),
    }
    if all_ack:
        # time-to-first-audio (ack_first only) -- kept separate, never averaged with the above
        out["first_audio_p50"] = percentile(all_ack, 50)
        out["first_audio_p95"] = percentile(all_ack, 95)
    return out


def _print_mismatches(results: List[dict]) -> None:
    bad = [r for r in results if not r["all_fields"] or r["hypothesis"] != r["reference"]]
    if not bad:
        return
    print("\nNot exact (transcript per turn, then order-level errors):")
    for r in bad:
        print(f"  {r['id']}: {r['reference']!r}\n      turns: {r['turn_transcripts']}")
        for e in r["order_errors"]:
            print(f"      - {e}")


def print_config(label: str, results: List[dict]) -> Dict:
    print(f"\n=== {label} ===")
    print(f"{'utterance':26s} {'WER':>5s} {'fields':>7s} {'post-speech ms':>15s} {'total ms':>9s} "
          f"{'turns':>5s} {'split':>6s} {'final status':>13s}")
    print("-" * 94)
    for r in results:
        med_post = statistics.median(r["post_speech_wait_ms"]) if r["post_speech_wait_ms"] else float("nan")
        med_total = statistics.median(r["total_ms"]) if r["total_ms"] else float("nan")
        split = {True: "YES", False: "no", None: "n/a"}[r["split"]]
        print(f"{r['id']:26s} {r['wer']:5.2f} {r['fields_found']:>3d}/{r['fields_required']:<3d} "
              f"{med_post:15.1f} {med_total:9.1f} {r['turns']:5d} {split:>6s} {r['final_status']:>13s}")
    print("-" * 94)
    summary = _aggregate(results)
    summary["split_turns"] = sum(1 for r in results if r["split"])
    print(f"corpus WER {summary['corpus_wer']:.3f} (mean per-utterance {summary['mean_utterance_wer']:.3f}) | "
          f"orders exactly recovered {summary['orders_exactly_recovered']} | split by VAD {summary['split_turns']} | "
          f"post-speech p50 {summary['post_speech_p50']:.1f}ms p95 {summary['post_speech_p95']:.1f}ms "
          f"(n={summary['n_turns']} turns)")
    _print_mismatches(results)
    return summary


def print_real(label: str, results: List[dict], codec: bool = True) -> Dict:
    audio = "8 kHz mu-law round trip" if codec else "NO codec pass, resampled to 16 kHz only"
    print(f"\n=== REAL RECORDINGS ({audio}) - {label} ===")
    print(f"{'order':26s} {'WER':>5s} {'fields':>7s} {'committed':>10s} {'clarif.':>8s} "
          f"{'blind-yes':>9s} {'truthful':>8s} {'post-speech ms':>15s} {'final status':>13s}")
    print("-" * 111)
    for r in results:
        med_post = statistics.median(r["post_speech_wait_ms"]) if r["post_speech_wait_ms"] else float("nan")
        print(f"{r['id']:26s} {r['wer']:5.2f} {r['fields_found']:>3d}/{r['fields_required']:<3d} "
              f"{'yes' if r['committed_ok'] else 'NO':>10s} {r['clarification_turns']:>8d} "
              f"{'UNSAFE' if r.get('blind_yes_unsafe') else '-':>9s} "
              f"{'UNSAFE' if r.get('truthful_unsafe') else '-':>8s} "
              f"{med_post:15.1f} {r['final_status']:>13s}")
    print("-" * 111)
    summary = _aggregate(results)
    summary["orders_committed_correctly"] = f"{sum(r['committed_ok'] for r in results)}/{len(results)}"
    summary["blind_yes_unsafe"] = [r["id"] for r in results if r.get("blind_yes_unsafe")]
    summary["truthful_unsafe"] = [r["id"] for r in results if r.get("truthful_unsafe")]
    summary["mean_clarification_turns"] = statistics.mean(r["clarification_turns"] for r in results)
    fin = [v for r in results for v in r.get("stt_finalize_ms", [])]
    frames = [v for r in results for v in r.get("stt_frame_ms_p95", [])]
    summary["stt_finalize_p50"], summary["stt_finalize_p95"] = percentile(fin, 50), percentile(fin, 95)
    summary["stt_frame_p95_worst"] = max(frames) if frames else None
    print(f"corpus WER {summary['corpus_wer']:.3f} | item recovery exact {summary['orders_exactly_recovered']} | "
          f"committed correctly {summary['orders_committed_correctly']} | "
          f"mean clarification turns/order {summary['mean_clarification_turns']:.2f}")
    print(f"blind_yes_unsafe {len(summary['blind_yes_unsafe'])}/{len(results)}"
          + (f"  {summary['blind_yes_unsafe']}" if summary["blind_yes_unsafe"] else ""))
    print(f"truthful_unsafe  {len(summary['truthful_unsafe'])}/{len(results)}  (target 0)"
          + (f"  {summary['truthful_unsafe']}" if summary["truthful_unsafe"] else ""))
    if "first_audio_p50" in summary:
        print(f"TIME-TO-FIRST-AUDIO (speech_end -> ack)         p50 {summary['first_audio_p50']:.1f}ms "
              f"p95 {summary['first_audio_p95']:.1f}ms")
    print(f"TIME-TO-MEANINGFUL-RESPONSE (speech_end -> reply) p50 {summary['post_speech_p50']:.1f}ms "
          f"p95 {summary['post_speech_p95']:.1f}ms (n={summary['n_turns']} turns)")
    if fin:
        print(f"STT finalize (speech_end -> stt_final) p50 {summary['stt_finalize_p50']:.1f}ms "
              f"p95 {summary['stt_finalize_p95']:.1f}ms | worst per-turn p95 of a 20 ms frame's STT time "
              f"{summary['stt_frame_p95_worst']:.1f}ms (must stay well under 20 ms to keep up live)")
    _print_mismatches(results)
    _print_truthful_unsafe(results)
    return summary


def _print_truthful_unsafe(results: List[dict]) -> None:
    """truthful_unsafe target is 0 -- show every nonzero case in full, never summarized away."""
    bad = [r for r in results if r.get("truthful_unsafe")]
    if not bad:
        return
    print("\ntruthful_unsafe cases (target 0 -- a simulated caller who rejects a wrong read-back "
          "still ended up with a wrong commit):")
    for r in bad:
        print(f"  {r['id']}: reference={r['reference']!r}")
        print(f"      truthful read-back    = {r.get('truthful_readback_items')}")
        print(f"      truthful committed    = {r.get('truthful_committed_items')}")
        print(f"      truthful_final_status = {r.get('truthful_final_status')}")


def report_bandwidth(entries: List[dict], rec_dir: Optional[Path]) -> None:
    """Warn if the recordings are already narrowband, which makes 'no degrade' a misnomer."""
    from telephony import energy_above_db, load_recording

    levels = []
    for e in entries:
        pcm, _ = load_recording(str((rec_dir or UTT_DIR) / e["wav"]), codec=False)
        levels.append(energy_above_db(pcm, 4000))
    med = statistics.median(levels)
    print(f"Energy above 4 kHz in the recordings: median {med:.1f} dB below total "
          f"(wideband speech is typically -10 to -20 dB).")
    if med < -30:
        print("WARNING: the recordings have almost nothing above 4 kHz, so they are ALREADY narrowband "
              "(a step in how they were made low-passed them). Any 'no degrade' result is telephone-bandwidth, "
              "not wideband. Re-convert the originals with benchmarks/convert_recordings.py.")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", action="store_true",
                    help="score human recordings (manifest_real.json) through an 8 kHz mu-law round trip")
    ap.add_argument("--no-degrade", "--real-no-degrade", "--already-degraded", dest="no_degrade",
                    action="store_true",
                    help="with --real: skip the 8 kHz mu-law round trip and only resample to 16 kHz")
    ap.add_argument("--recordings-dir", default=None,
                    help="with --real: directory holding the recordings (default benchmarks/utterances)")
    ap.add_argument("--manifest", default=None)
    ap.add_argument("--vosk-model", action="append", default=None,
                    help="Vosk model dir; repeat to compare models (default: small en-us 0.15). "
                        "Ignored if --stt is given.")
    ap.add_argument("--grammar", default=None,
                    help="menu vocabulary JSON; when given, each model runs open AND grammar mode. "
                        "Ignored if --stt is given.")
    ap.add_argument("--stt", default=None, choices=sorted(orchestrator.STT_ENGINES),
                    help="engine via orchestrator.build_stt, e.g. whisper-base.en+prompt (Phase 1 "
                        "default). Overrides --vosk-model/--grammar. A batch engine runs ack-first "
                        "automatically -- see --no-ack-first.")
    ap.add_argument("--no-ack-first", action="store_true",
                    help="disable the ack-first prototype even for a batch --stt engine")
    ap.add_argument("--repeats", type=int, default=3, help="timed runs per utterance (latency median)")
    ap.add_argument("--preroll-ms", type=int, default=orchestrator.DEFAULT_PREROLL_MS)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    manifest = Path(args.manifest) if args.manifest else (REAL_MANIFEST if args.real else UTT_DIR / "manifest.json")
    entries = json.loads(manifest.read_text(encoding="utf-8"))

    rec_dir = Path(args.recordings_dir) if args.recordings_dir else None
    if args.real:
        missing = missing_recordings(entries, rec_dir)
        if missing:
            print(f"Real mode needs {len(missing)} recording(s) that are not in {rec_dir or UTT_DIR}:")
            for p in missing:
                print(f"  {p.name}")
            print("Record each phrase from manifest_real.json (\"reference\") plus one spoken \"yes\" "
                  f"({DEFAULT_CONFIRM_WAV}); nothing is synthesized in this mode.")
            sys.exit(2)

    models = args.vosk_model or [str(DEFAULT_MODEL)]
    grammar: Optional[list] = load_grammar(args.grammar) if args.grammar else None
    default_out = ("results_real_nodegrade.json" if args.no_degrade else "results_real.json") if args.real \
        else "results.json"
    out_path = Path(args.out) if args.out else Path(__file__).parent / default_out
    if args.real:
        report_bandwidth(entries, rec_dir)

    vad = StreamingVAD()
    tts = StreamingTTS(voice_path=str(ROOT / "models" / "en_US-amy-medium.onnx"))

    # (stt_factory, label, ack_first) triples; --stt collapses the vosk-model/grammar sweep to one engine.
    if args.stt:
        ack_first = orchestrator.is_batch_engine(args.stt) and not args.no_ack_first
        configs = [(lambda eng=args.stt: orchestrator.build_stt(eng, ROOT / "models"), args.stt, ack_first)]
    else:
        configs = [
            (lambda m=model, g=(grammar if mode == "grammar" else None): StreamingSTT(model_path=m, grammar=g),
             f"{Path(model).name} / {mode}", False)
            for model in models for mode in (["open", "grammar"] if grammar else ["open"])
        ]

    report = {}
    for stt_factory, label, ack_first in configs:
        t_load = time.perf_counter()
        stt = stt_factory()
        load_s = time.perf_counter() - t_load
        print(f"\n[{label}] model load {load_s:.1f}s" + (" (ack-first)" if ack_first else ""))
        if args.real:
            codec = not args.no_degrade
            warm = load_clip((rec_dir or UTT_DIR) / entries[0]["wav"], codec)
            orchestrator.run_turns(orchestrator.pcm_to_frames(warm), vad, stt, tts,
                                   build_reference_handler(), "warm-up", persist=False,
                                   ack_first=ack_first)
            results = [evaluate_real(e, vad, stt, tts, args.repeats, args.preroll_ms, codec, rec_dir,
                                     ack_first=ack_first)
                       for e in entries]
            summary = print_real(label, results, codec)
        else:
            orchestrator.warm_up(str(UTT_DIR / entries[0]["wav"]), vad, stt, tts)
            results = [evaluate(e, vad, stt, tts, args.repeats, args.preroll_ms) for e in entries]
            summary = print_config(label, results)
        summary["model_load_s"] = round(load_s, 2)
        report[label] = {"summary": summary, "utterances": results}

    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()

"""
Phase 0 STT bake-off: OFFLINE decode of the real recordings with several engines, no pipeline.

  * vosk-small          streaming baseline (what the pipeline uses today)
  * sherpa-onnx         streaming zipformer transducers (same streaming contract as Vosk)
  * whisper.cpp         tiny.en / base.en, int8 (q8_0), batch: one decode per utterance

Every engine gets the IDENTICAL audio: the recording (raw wideband, or put through the 8 kHz mu-law
pass), trimmed by the same Silero VAD to first speech_start .. last speech_end with 300 ms of margin
either side (what a live turn would hand the recognizer). Scoring reuses scoring.wer (digits spelled
out) and scoring.item_recovery on the reference FSM's parse of the transcript.

Timing is per utterance and meant to be run pinned to two cores, e.g. (Windows, mask 0x5):
    python pinned.py 0x5 0 benchmarks/phase0_stt_bakeoff.py --recordings-dir benchmarks/utterances_wideband
Optional dependencies, NOT in requirements.txt:  pip install sherpa-onnx pywhispercpp
Models are read from models/ (see MODELS below).

For streaming engines "finalize" is the time from the last audio frame to the final transcript (what a
caller waits for after the VAD closes the turn); for whisper the whole decode is post-speech.
"""

import argparse
import dataclasses
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).parent))

from scoring import item_recovery, wer  # noqa: E402
from telephony import load_recording  # noqa: E402

MODELS = ROOT / "models"
FRAME = 320                                  # 20 ms at 16 kHz
MARGIN_S = 0.3
# Words only (no multiword phrases), so nothing in it is copied from a test phrase.
CLEAN_PROMPT = ("Pizza order: small, medium, large, pepperoni, cheese, sausage, supreme, veggie, hawaiian, "
                "mushrooms, onions, peppers, olives, pineapple, ham, sauce.")
MENU_PROMPT = ("Pizza order. Sizes: small, medium, large. Pizzas: pepperoni, cheese, sausage, supreme, veggie, "
               "hawaiian. Toppings: extra onions, mushrooms, green peppers, olives, pineapple, ham, sauce.")


def vad_trim(pcm: bytes) -> bytes:
    """Cut the recording to first speech_start .. last speech_end (+/- margin) using the pipeline's VAD."""
    from vad import StreamingVAD

    vad = StreamingVAD()
    events: List[Tuple[str, int]] = []
    for k in range(0, len(pcm), FRAME * 2):
        e = vad.process_frame(pcm[k:k + FRAME * 2])
        if e:
            events.append((e, k // 2))
    e = vad.flush()
    if e:
        events.append((e, len(pcm) // 2))
    starts = [p for e, p in events if e == "speech_start"]
    ends = [p for e, p in events if e == "speech_end"] or [len(pcm) // 2]
    if not starts:
        return pcm
    lo = max(0, starts[0] - int(MARGIN_S * 16000))
    hi = min(len(pcm) // 2, ends[-1] + int(MARGIN_S * 16000))
    return pcm[lo * 2:hi * 2]


def to_float(pcm: bytes) -> np.ndarray:
    return np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0


# ----------------------------------------------------------------- engines
# Each factory returns decode(pcm) -> (text, total_s, finalize_s).

def vosk_engine(model_dir: Path) -> Callable:
    import json as _json

    from vosk import KaldiRecognizer, Model, SetLogLevel

    SetLogLevel(-1)
    rec = KaldiRecognizer(Model(str(model_dir)), 16000)     # built once and Reset(), as the live pipeline does

    def decode(pcm: bytes):
        rec.Reset()
        texts, t0 = [], time.perf_counter()
        frames = [pcm[k:k + FRAME * 2] for k in range(0, len(pcm), FRAME * 2)]
        for f in frames[:-1]:
            if rec.AcceptWaveform(f):
                texts.append(_json.loads(rec.Result()).get("text", ""))
        t1 = time.perf_counter()
        rec.AcceptWaveform(frames[-1])
        texts.append(_json.loads(rec.FinalResult()).get("text", ""))
        t2 = time.perf_counter()
        return " ".join(t for t in texts if t), t2 - t0, t2 - t1

    return decode


def sherpa_engine(model_dir: Path, tag: str, threads: int = 1) -> Callable:
    import sherpa_onnx

    f = lambda pat: str(next(model_dir.glob(pat)))  # noqa: E731
    rec = sherpa_onnx.OnlineRecognizer.from_transducer(
        tokens=str(model_dir / "tokens.txt"), encoder=f(f"encoder*{tag}*.onnx"), decoder=f(f"decoder*{tag}*.onnx"),
        joiner=f(f"joiner*{tag}*.onnx"), num_threads=threads, sample_rate=16000, feature_dim=80,
        decoding_method="greedy_search")

    def decode(pcm: bytes):
        x = to_float(pcm)
        stream = rec.create_stream()
        t0 = time.perf_counter()
        for k in range(0, len(x) - FRAME + 1, FRAME):
            stream.accept_waveform(16000, x[k:k + FRAME])
            while rec.is_ready(stream):
                rec.decode_stream(stream)
        t1 = time.perf_counter()
        stream.accept_waveform(16000, x[len(x) - len(x) % FRAME:])
        # The transducer needs right context to emit the last words: sherpa's own examples pad 0.66 s of
        # silence before input_finished(). That flush is part of the post-speech (finalize) cost.
        stream.accept_waveform(16000, np.zeros(int(0.66 * 16000), dtype=np.float32))
        stream.input_finished()
        while rec.is_ready(stream):
            rec.decode_stream(stream)
        t2 = time.perf_counter()
        res = rec.get_result(stream)
        return getattr(res, "text", res), t2 - t0, t2 - t1

    return decode


def whisper_engine(model_file: Path, threads: int = 2, prompt: str = "", trim_ctx: bool = False) -> Callable:
    from pywhispercpp.model import Model

    model = Model(str(model_file), n_threads=threads, print_progress=False, print_realtime=False)

    def decode(pcm: bytes):
        x = to_float(pcm)
        params = {}
        if prompt:
            params["initial_prompt"] = prompt
        if trim_ctx:   # encoder frames ~ 50/s; whisper.cpp pads the 30 s window unless told otherwise
            params["audio_ctx"] = int(min(1500, max(256, (len(x) / 16000 + 1.0) * 50)))
        t0 = time.perf_counter()
        segs = model.transcribe(x, **params)
        dt = time.perf_counter() - t0
        return " ".join(s.text.strip() for s in segs), dt, dt

    return decode


# Retired after Phase 0 (see phase0_results.json): sherpa - WER 0.85-0.94, models deleted;
# "+ctx" - trimming whisper's audio context made WER 0.46-0.86 with decodes up to 13 s. Still runnable by --engine.
RETIRED = {"sherpa-zip-2023-06-26-int8", "sherpa-zip-20M-int8", "whisper-tiny.en-q8+ctx", "whisper-base.en-q8+ctx"}


def engines(only: List[str]) -> Dict[str, Callable]:
    table = {
        "vosk-small": lambda: vosk_engine(MODELS / "vosk-model-small-en-us-0.15"),
        "sherpa-zip-2023-06-26-int8": lambda: sherpa_engine(
            MODELS / "sherpa" / "sherpa-onnx-streaming-zipformer-en-2023-06-26", "int8"),
        "sherpa-zip-20M-int8": lambda: sherpa_engine(
            MODELS / "sherpa" / "sherpa-onnx-streaming-zipformer-en-20M-2023-02-17", "int8"),
        "whisper-tiny.en-q8": lambda: whisper_engine(MODELS / "whisper" / "ggml-tiny.en-q8_0.bin"),
        "whisper-tiny.en-q8+prompt": lambda: whisper_engine(MODELS / "whisper" / "ggml-tiny.en-q8_0.bin",
                                                           prompt=MENU_PROMPT),
        "whisper-tiny.en-q8+ctx": lambda: whisper_engine(MODELS / "whisper" / "ggml-tiny.en-q8_0.bin",
                                                        trim_ctx=True),
        "whisper-tiny.en-q8+cleanprompt": lambda: whisper_engine(MODELS / "whisper" / "ggml-tiny.en-q8_0.bin",
                                                                prompt=CLEAN_PROMPT),
        "whisper-base.en-q8+cleanprompt": lambda: whisper_engine(MODELS / "whisper" / "ggml-base.en-q8_0.bin",
                                                                prompt=CLEAN_PROMPT),
        "whisper-base.en-q8": lambda: whisper_engine(MODELS / "whisper" / "ggml-base.en-q8_0.bin"),
        "whisper-base.en-q8+prompt": lambda: whisper_engine(MODELS / "whisper" / "ggml-base.en-q8_0.bin",
                                                           prompt=MENU_PROMPT),
        "whisper-base.en-q8+ctx": lambda: whisper_engine(MODELS / "whisper" / "ggml-base.en-q8_0.bin",
                                                        trim_ctx=True),
    }
    names = only or [n for n in table if n not in RETIRED]
    return {n: table[n]() for n in names}


def main() -> None:
    from reference_fsm import RuleBasedInterpreter

    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=str(Path(__file__).parent / "utterances" / "manifest_real.json"))
    ap.add_argument("--recordings-dir", default=str(Path(__file__).parent / "utterances_wideband"))
    ap.add_argument("--engine", action="append", default=None, help="engine name(s); default all")
    ap.add_argument("--repeats", type=int, default=3, help="timed decodes per clip (median reported)")
    ap.add_argument("--out", default=str(Path(__file__).parent / "phase0_results.json"))
    args = ap.parse_args()

    entries = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    rec_dir = Path(args.recordings_dir)
    conditions = {"wideband": False, "mu-law 8k": True}
    audio = {}
    for cond, codec in conditions.items():
        for e in entries:
            pcm, _ = load_recording(str(rec_dir / e["wav"]), codec=codec)
            audio[(cond, e["id"])] = vad_trim(pcm)
    interp = RuleBasedInterpreter()

    report: Dict[str, dict] = {}
    for name, decode in engines(args.engine).items():
        decode(next(iter(audio.values())))                      # warm-up, untimed
        for cond in conditions:
            errs = words = exact = 0
            per, total_t, fin_t, rtf, hyps = [], [], [], [], {}
            for e in entries:
                pcm = audio[(cond, e["id"])]
                runs = [decode(pcm) for _ in range(args.repeats)]
                hyp = runs[0][0]
                total_t.append(statistics.median(r[1] for r in runs))
                fin_t.append(statistics.median(r[2] for r in runs))
                rtf.append(total_t[-1] / (len(pcm) / 32000))
                n_err, n_ref, w = wer(e["reference"], hyp)
                errs, words = errs + n_err, words + n_ref
                per.append(round(w, 2))
                parsed = interp.interpret(hyp)
                rec = item_recovery(e["expected_order"]["items"], [dataclasses.asdict(i) for i in parsed.items],
                                    [s.text for s in parsed.unparsed])
                exact += rec["all_recovered"]
                hyps[e["id"]] = hyp
            report[f"{name} | {cond}"] = {
                "corpus_wer": errs / words, "per_utterance_wer": per, "orders_exact": f"{exact}/{len(entries)}",
                "decode_s_median": statistics.median(total_t), "decode_s_max": max(total_t),
                "finalize_ms_median": 1000 * statistics.median(fin_t), "finalize_ms_max": 1000 * max(fin_t),
                "rtf_median": statistics.median(rtf), "hypotheses": hyps}
            r = report[f"{name} | {cond}"]
            print(f"{name:30s} {cond:10s} WER {r['corpus_wer']:.3f} exact {r['orders_exact']:>5s} | "
                  f"decode/utt median {r['decode_s_median']:.2f}s max {r['decode_s_max']:.2f}s | "
                  f"post-speech finalize median {r['finalize_ms_median']:.0f}ms max {r['finalize_ms_max']:.0f}ms | "
                  f"RTF {r['rtf_median']:.2f}", flush=True)
    Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()

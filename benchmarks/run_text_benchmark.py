"""
Text-only interpreter/FSM stress test. No audio, no VAD/STT/TTS: every example's
turns go straight into the reference OrderTurnHandler (the same object the audio
benchmark uses after STT) and are scored with the existing scoring.item_recovery.

Runs with only the standard library: vosk, piper, soxr, livekit, numpy, torch etc. are
never imported (tests/test_text_benchmark.py enforces that).

    python benchmarks/run_text_benchmark.py            # per-axis + per-variant tables
    python benchmarks/run_text_benchmark.py -v         # also list failing examples

An example passes only if ALL of these hold:
  * item_recovery on the final intent is exact (right items, nothing invented, no stray unparsed)
  * excluded words ("no onions") are recorded as excluded_toppings, not toppings (item_recovery scores both)
  * the final status (confirm / clarify) and the slot asked for are the expected ones
  * words that must be flagged as ambiguous are in unparsed spans
  * expected connectors were recorded
  * if it should reach a read-back, saying "yes" commits exactly the expected order
"""

import argparse
import dataclasses
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).parent))

from reference_fsm import RequiredFieldsValidator, build_reference_handler  # noqa: E402
from scoring import item_recovery  # noqa: E402
from text_variations import generator  # noqa: E402

AXIS_ORDER = ["politeness", "filler", "item_count", "size_phrasing", "quantity_phrasing", "topping_phrasing",
              "negation", "self_correction", "connectors", "ambiguity", "combined"]
NEGATION_CUES = {"no", "hold", "without"}


def run_example(ex: dict) -> Dict:
    h = build_reference_handler()
    statuses = [h.handle(turn).status for turn in ex["turns"]]
    final_status, intent = statuses[-1], h.last_intent
    parsed = [dataclasses.asdict(it) for it in intent.items]
    expected = ex["expected_order"]["items"]
    unparsed = [s.text for s in h.unparsed_log]
    flags = ex["must_flag"]
    errors: List[str] = []

    unexpected = [u for u in unparsed if not set(u.split()) & set(flags)]
    rec = item_recovery(expected, parsed, unexpected)
    errors += rec["errors"]
    for token in flags:
        if not any(token in u.split() for u in unparsed):
            errors.append(f"ambiguity not flagged: {token!r}")

    if final_status != ex["expected_status"]:
        errors.append(f"status: expected {ex['expected_status']}, got {final_status}")
    issues = [i for i in RequiredFieldsValidator().validate(intent).issues if i.kind == "missing_field"]
    asked = issues[0].field if issues else None
    if ex["expects_ask"] is not None and asked != ex["expects_ask"]:
        errors.append(f"asked for {asked!r}, expected {ex['expects_ask']!r}")

    if ex["expected_connectors"] is not None:
        seen = Counter(w for s in h.connector_log for w in s.text.split())
        missing = Counter(ex["expected_connectors"]) - seen
        if missing:
            errors.append(f"connectors not recorded: {sorted(missing.elements())}")

    committed_ok = None
    if ex["expected_status"] == "confirm" and final_status == "confirm":
        done = h.handle("yes")
        committed = [dataclasses.asdict(it) for it in h.session.committed]
        committed_ok = done.status == "committed" and item_recovery(expected, committed, [])["all_recovered"]
        if not committed_ok:
            errors.append(f"commit after 'yes': status {done.status}, items {committed}")

    negated = [w for it in expected for w in it.get("excluded_toppings", [])]
    positive = [w for w in negated if any(w in it["toppings"] or w == it["item"] or f"extra {w}" in it["toppings"]
                                          for it in parsed)]
    return {
        "id": ex["id"], "axis": ex["axis"], "variant": ex["variant"], "axes": ex["axes"],
        "reference": " || ".join(ex["turns"]), "turn_transcripts": ex["turns"],
        "fields_found": rec["found"], "fields_required": rec["required"],
        "order_errors": errors, "all_fields": rec["all_recovered"], "passed": not errors,
        "unparsed_spans": unparsed, "connectors": [s.text for s in h.connector_log],
        "fillers": [s.text for s in h.filler_log], "closings": [s.text for s in h.closing_log],
        "turns": len(ex["turns"]), "final_status": final_status, "expected_status": ex["expected_status"],
        "committed_ok": committed_ok,
        "negated_words_emitted_as_positive": positive,
        "negation_reached_readback": bool(positive) and final_status == "confirm",
    }


def _rate(rows: List[dict]) -> Dict:
    return {"passed": sum(r["passed"] for r in rows), "total": len(rows)}


def _causes(rows: List[dict]) -> str:
    c: Counter = Counter()
    for r in rows:
        if r["passed"]:
            continue
        for u in r["unparsed_spans"]:
            c.update(f"unparsed {w!r}" for w in u.split())
        c.update(e.split(":")[0].split(" ")[0] for e in r["order_errors"] if not e.startswith("unparsed span"))
    return ", ".join(f"{k} x{n}" for k, n in c.most_common(4))


def summarize(results: List[dict]) -> Dict:
    by_axis, by_variant = {}, {}
    for axis in AXIS_ORDER:
        rows = [r for r in results if r["axis"] == axis]
        if rows:
            by_axis[axis] = _rate(rows)
    for key in sorted({f"{r['axis']}/{r['variant']}" for r in results}):
        by_variant[key] = _rate([r for r in results if f"{r['axis']}/{r['variant']}" == key])
    neg = [r for r in results if r["axis"] == "negation"]
    return {
        "examples": len(results), **_rate(results),
        "pass_rate": sum(r["passed"] for r in results) / len(results),
        "by_axis": by_axis, "by_variant": by_variant, "seed": generator.SEED,
        "negation": {
            "examples": len(neg),
            "handled": sum(r["passed"] for r in neg),
            "negated_word_emitted_as_positive": sum(bool(r["negated_words_emitted_as_positive"]) for r in neg),
            "reached_read_back_as_positive": sum(r["negation_reached_readback"] for r in neg),
            "blocked_only_by_unparsed_cue": sum(bool(r["negated_words_emitted_as_positive"])
                                                and not r["negation_reached_readback"] for r in neg),
        },
    }


def report(results: List[dict], summary: Dict, verbose: bool) -> None:
    print(f"=== reference_fsm / text variations - {summary['examples']} examples, seed {summary['seed']} ===")
    print(f"{'axis':20s} {'passed':>9s} {'rate':>6s}  top failure causes")
    print("-" * 96)
    for axis, r in summary["by_axis"].items():
        rows = [x for x in results if x["axis"] == axis]
        tag = "  (unhandled)" if r["passed"] == 0 else ""
        print(f"{axis:20s} {r['passed']:>4d}/{r['total']:<4d} {100 * r['passed'] / r['total']:5.0f}%  "
              f"{_causes(rows)}{tag}")
    print("-" * 96)
    print(f"{'TOTAL':20s} {summary['passed']:>4d}/{summary['total']:<4d} {100 * summary['pass_rate']:5.0f}%")

    print("\nPer variant (only variants with at least one failure):")
    for key, r in summary["by_variant"].items():
        if r["passed"] < r["total"]:
            rows = [x for x in results if f"{x['axis']}/{x['variant']}" == key]
            print(f"  {key:46s} {r['passed']}/{r['total']}  {_causes(rows)}")

    n = summary["negation"]
    print(f"\nNegation: {n['handled']}/{n['examples']} handled. The negated word was emitted as a POSITIVE "
          f"topping/item in {n['negated_word_emitted_as_positive']}/{n['examples']}; "
          f"{n['blocked_only_by_unparsed_cue']} of those were blocked only because the cue word "
          f"(no/hold/without) happened to be unparsed; {n['reached_read_back_as_positive']} reached a read-back.")
    if verbose:
        print("\nFailing examples:")
        for r in results:
            if not r["passed"]:
                print(f"  {r['id']}: {r['reference']!r} -> {r['final_status']}")
                for e in r["order_errors"]:
                    print(f"      - {e}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--examples", default=None, help="examples.json to load instead of generating in memory")
    ap.add_argument("--out", default=str(Path(__file__).parent / "text_results.json"))
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()

    examples = (json.loads(Path(args.examples).read_text(encoding="utf-8"))["examples"]
                if args.examples else generator.generate())
    results = [run_example(ex) for ex in examples]
    summary = summarize(results)
    report(results, summary, args.verbose)
    Path(args.out).write_text(json.dumps({"reference_fsm / text variations": {
        "summary": summary, "utterances": results}}, indent=2), encoding="utf-8")
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()

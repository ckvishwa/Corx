import dataclasses
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "benchmarks"))

import prompt_sheet as P  # noqa: E402
import run_benchmark  # noqa: E402
from reference_fsm import RuleBasedInterpreter  # noqa: E402
from scoring import item_recovery  # noqa: E402


def entries():
    return P.build("s2", 40, P.DEFAULT_SEED)["entries"]


def test_sheet_is_deterministic_and_the_right_size():
    a, b = entries(), entries()
    assert a == b and 30 <= len(a) <= 50


def test_phrases_are_distinct_single_turn_complete_orders_across_the_wanted_axes():
    es = entries()
    assert len({e["reference"].lower() for e in es}) == len(es)
    assert len({e["wav"] for e in es}) == len(es)
    assert {e["axis"] for e in es} >= {"politeness", "item_count", "quantity_phrasing", "topping_phrasing",
                                       "negation", "size_phrasing"}
    assert not {e["axis"] for e in es} & {"filler", "self_correction", "ambiguity"}


def test_a_perfect_transcript_of_every_phrase_yields_exactly_the_expected_order():
    """Uses the existing item_recovery, so an STT error is the only thing that can fail a phrase."""
    interp = RuleBasedInterpreter()
    for e in entries():
        parsed = interp.interpret(e["reference"])
        rec = item_recovery(e["expected_order"]["items"], [dataclasses.asdict(i) for i in parsed.items],
                            [s.text for s in parsed.unparsed])
        assert rec["all_recovered"], (e["reference"], rec["errors"])


def test_manifest_is_readable_by_the_real_mode_benchmark(tmp_path):
    es = entries()
    missing = run_benchmark.missing_recordings(es, tmp_path)
    assert {p.name for p in missing} == {e["wav"] for e in es} | {"s2_yes.wav"}


def test_sheet_text_lists_every_file_and_the_yes_take():
    text = P.sheet_text("s2", entries())
    assert all(e["wav"] in text for e in entries()) and "s2_yes.wav" in text
    assert "convert_recordings.py" in text


def test_tidy_reading_text():
    assert P.tidy("a supreme pizza , a small one  with mushrooms") == "A supreme pizza, a small one with mushrooms"

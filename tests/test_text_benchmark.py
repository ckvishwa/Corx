import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "benchmarks"))

import run_text_benchmark as R  # noqa: E402
import scoring  # noqa: E402
from reference_fsm import RuleBasedInterpreter, build_reference_handler  # noqa: E402
from text_variations import generator  # noqa: E402

AXES = {"politeness", "filler", "item_count", "size_phrasing", "quantity_phrasing", "topping_phrasing",
        "negation", "self_correction", "connectors", "ambiguity", "combined"}


# ---------------------------------------------------------------- generator

def test_generator_is_deterministic_and_the_checked_in_file_is_current():
    assert generator.generate() == generator.generate()
    on_disk = json.loads((ROOT / "benchmarks/text_variations/examples.json").read_text(encoding="utf-8"))
    assert on_disk["seed"] == generator.SEED and on_disk["examples"] == generator.generate()


def test_generator_size_and_axis_coverage():
    ex = generator.generate()
    assert 100 <= len(ex) <= 150
    assert {e["axis"] for e in ex} == AXES
    assert len({e["id"] for e in ex}) == len(ex)
    for axis in AXES:
        assert sum(e["axis"] == axis for e in ex) >= 10, axis


def test_multi_turn_examples_are_lists_of_turns():
    ex = generator.generate()
    multi = [e for e in ex if len(e["turns"]) > 1]
    assert len(multi) >= 8 and all(isinstance(e["turns"], list) for e in ex)
    assert all(e["axis"] in ("self_correction", "connectors", "negation") for e in multi)


def test_expected_answers_describe_true_meaning_not_current_behaviour():
    by_variant = {}
    for e in generator.generate():
        by_variant.setdefault(f"{e['axis']}/{e['variant']}", []).append(e)
    for e in by_variant["quantity_phrasing/couple"]:
        assert all(i["quantity"] == 2 for i in e["expected_order"]["items"])       # "a couple" = 2
    for e in by_variant["quantity_phrasing/plural_none"]:
        assert e["expects_ask"] == "quantity" and e["expected_status"] == "clarify"
    for e in by_variant["size_phrasing/omitted_asks"]:
        assert e["expects_ask"] == "size" and e["expected_status"] == "clarify"
    for e in by_variant["quantity_phrasing/each"]:
        assert [i["quantity"] for i in e["expected_order"]["items"]] == [1, 1]
    for key in ("negation/no", "negation/hold_the", "negation/without", "negation/with_no",
                "negation/without_any", "negation/or_list"):
        for e in by_variant[key]:
            for i in e["expected_order"]["items"]:
                assert i["excluded_toppings"] and not set(i["excluded_toppings"]) & set(i["toppings"])   # excluded, never added
    for e in by_variant["ambiguity/and_bare_type"]:
        assert e["must_flag"] and e["expected_status"] == "clarify"
    for e in by_variant["self_correction/turn_fragment_then_actually"]:
        assert e["expected_order"]["items"][0]["size"] == e["turns"][1].split()[1]  # the corrected size wins


def test_generated_text_matches_its_own_spec():
    for e in generator.generate():
        text = " ".join(e["turns"]).lower()
        for i in e["expected_order"]["items"]:
            if i["item"] and e["axis"] not in ("self_correction",):
                assert i["item"] in text, (e["id"], text)


# ------------------------------------------------------------------- runner

def test_runner_reuses_the_existing_scoring_function():
    assert R.item_recovery is scoring.item_recovery


def test_runner_needs_only_the_standard_library():
    code = (
        "import sys\n"
        "for m in ['vosk','piper','silero_vad','torch','onnxruntime','soxr','livekit','scipy','soundfile','numpy']:\n"
        "    sys.modules[m] = None\n"
        f"sys.path[:0] = [{str(ROOT)!r}, {str(ROOT / 'benchmarks')!r}]\n"
        "import run_text_benchmark as R\n"
        "from text_variations import generator\n"
        "res = [R.run_example(e) for e in generator.generate()]\n"
        "assert 'orchestrator' not in sys.modules and 'stt' not in sys.modules and 'tts' not in sys.modules\n"
        "print(len(res))\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=str(ROOT))
    assert out.returncode == 0, out.stderr[-800:]
    assert out.stdout.strip() == str(len(generator.generate()))


def test_a_supported_example_passes_end_to_end_including_the_yes_commit():
    ex = next(e for e in generator.generate() if e["id"].startswith("item_count/2_items"))
    r = R.run_example(ex)
    assert r["passed"] and r["committed_ok"] and r["order_errors"] == []


def test_results_file_has_the_same_shape_as_results_json(tmp_path, monkeypatch):
    out = tmp_path / "text_results.json"
    monkeypatch.setattr(sys, "argv", ["run_text_benchmark.py", "--out", str(out)])
    R.main()
    data = json.loads(out.read_text(encoding="utf-8"))
    (label, body), = data.items()
    assert set(body) == {"summary", "utterances"}
    row = body["utterances"][0]
    for key in ("id", "reference", "turn_transcripts", "fields_found", "fields_required", "order_errors",
                "all_fields", "unparsed_spans", "connectors", "turns", "final_status"):
        assert key in row
    assert body["summary"]["examples"] == len(body["utterances"])
    assert set(body["summary"]["by_axis"]) == AXES


# ----------------------------------------------- negation: the safety net

def _negation_results(multi_turn):
    return [R.run_example(e) for e in generator.generate()
            if e["axis"] == "negation" and (len(e["turns"]) > 1) == multi_turn]


def test_every_negation_example_passes_including_across_a_clarification_turn():
    """Replaces the strict xfail that documented the gap (negation lost when a slot was asked for)."""
    single, multi = _negation_results(False), _negation_results(True)
    assert len(single) == 12 and len(multi) == 4
    for r in single + multi:
        assert r["passed"], (r["turn_transcripts"], r["order_errors"])
        assert not r["negation_reached_readback"] and r["negated_words_emitted_as_positive"] == []


def test_silently_dropping_the_negated_word_is_scored_as_a_failure():
    """A parser that just ignores 'no onions' must not look correct."""
    class DropNegation(RuleBasedInterpreter):
        def interpret(self, transcript, pending=None):
            words = [w for w in transcript.split() if w.lower() not in ("no", "hold", "without", "the")]
            return super().interpret(" ".join(w for w in words if w.lower() not in NEGATED), pending)

    ex = next(e for e in generator.generate() if e["id"] == "negation/without/01")
    NEGATED = {ex["expected_order"]["items"][0]["excluded_toppings"][0]}

    def patched():
        h = build_reference_handler()
        h.interpreter = DropNegation()
        return h

    orig = R.build_reference_handler
    R.build_reference_handler = patched
    try:
        r = R.run_example(ex)
    finally:
        R.build_reference_handler = orig
    assert r["final_status"] == "confirm"                     # it sailed through to a read-back...
    assert not r["passed"] and any("excluded" in e for e in r["order_errors"])   # ...and is still a failure


def test_interpreter_generalizes_across_other_random_draws_of_the_same_templates():
    """The checked-in seed is what the fixes were written against; other seeds catch instance-level bugs
    (found two real ones: negation scope leaking into a new pizza, and an ambiguous size boundary)."""
    for seed in range(1, 9):
        for ex in generator.generate(seed):
            r = R.run_example(ex)
            assert r["passed"], (seed, r["reference"], r["order_errors"])

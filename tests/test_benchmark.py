import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "benchmarks"))

from scoring import item_recovery, normalize, percentile, wer  # noqa: E402
from stt import load_grammar  # noqa: E402

def test_normalize_keeps_unk_and_apostrophes():
    assert normalize("I'd like [unk], please!") == ["i'd", "like", "[unk]", "please"]


def test_wer_counts_sub_del_ins():
    assert wer("a b c d", "a b c d") == (0, 4, 0.0)
    assert wer("a b c d", "a x c") == (2, 4, 0.5)   # 1 sub + 1 del
    assert wer("a b", "a b c")[0] == 1               # insertion
    assert wer("a b", "")[2] == 1.0


def test_percentile():
    assert percentile([1, 2, 3, 4, 5], 50) == 3
    assert percentile([], 50) is None


def test_load_grammar_flattens_dedupes_and_adds_unk(tmp_path):
    p = tmp_path / "v.json"
    p.write_text(json.dumps({"a": ["Large", "small"], "b": ["large", " and "]}), encoding="utf-8")
    assert load_grammar(str(p)) == ["large", "small", "and", "[unk]"]


def test_manifest_is_consistent():
    from dataclasses import asdict

    from reference_fsm import RuleBasedInterpreter

    entries = json.loads((ROOT / "benchmarks/utterances/manifest.json").read_text(encoding="utf-8"))
    assert len(entries) == 10
    assert sum(len(e["expected_order"]["items"]) >= 2 for e in entries) >= 2
    assert sum(bool(e["synth"]["pause_ms"]) for e in entries) >= 1
    for e in entries:
        assert (ROOT / "benchmarks/utterances" / e["wav"]).exists()
        parsed = [asdict(i) for i in RuleBasedInterpreter().interpret(e["reference"]).items]
        assert item_recovery(e["expected_order"]["items"], parsed, [])["all_recovered"], e["id"]


def _item(q=None, size=None, item=None, toppings=()):
    return {"quantity": q, "size": size, "item": item, "toppings": list(toppings)}


def test_item_recovery_exact():
    exp = [_item(1, "large", "pepperoni"), _item(1, "medium", "cheese", ["extra sauce"])]
    r = item_recovery(exp, exp, [])
    assert r["all_recovered"] and r["found"] == r["required"] == 7


def test_item_recovery_rejects_size_word_alone_u08_false_pass():
    exp = [_item(None, "medium", "pepperoni")]
    r = item_recovery(exp, [_item(None, "medium")], [])
    assert not r["all_recovered"] and (r["found"], r["required"]) == (1, 2)


def test_item_recovery_size_not_borrowed_across_items():
    exp = [_item(1, "large", "pepperoni"), _item(1, "medium", "cheese")]
    parsed = [_item(1, "large", "pepperoni"), _item(1, None, "cheese")]
    r = item_recovery(exp, parsed, [])
    assert not r["all_recovered"] and r["found"] == 5 and r["required"] == 6


def test_item_recovery_flags_invented_fields_extras_and_unparsed():
    exp = [_item(None, "large", "cheese")]
    assert any("invented" in e for e in item_recovery(exp, [_item(1, "large", "cheese")], [])["errors"])
    assert any("extra parsed item" in e for e in
               item_recovery(exp, [_item(None, "large", "cheese"), _item(None, "small")], [])["errors"])
    assert not item_recovery(exp, [_item(None, "large", "cheese")], ["love"])["all_recovered"]


def test_normalize_spells_out_small_digits_so_engines_are_scored_alike():
    assert normalize("2 Large pizzas, 1 small.") == ["two", "large", "pizzas", "one", "small"]
    assert wer("two large pepperoni pizzas", "2 large pepperoni pizzas")[0] == 0
    assert normalize("30 pizzas")[0] == "30"          # only 0-20 are spelled out

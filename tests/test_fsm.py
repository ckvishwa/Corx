import ast
import re
from pathlib import Path

import orchestrator
from intent import (AuthDecision, CartAuthorizer, ConfirmationClassifier, IntentInterpreter,
                    IntentValidator, OrderItem, OrderSession, ResponseBuilder)
from reference_fsm import (KNOWN, InMemorySession, RequiredFieldsValidator, RuleBasedConfirmation,
                           RuleBasedInterpreter, SimpleAuthorizer, TemplateResponder,
                           build_reference_handler, tokenize)

# Transcripts produced by the real pipeline on test_call_fixed.wav.
REAL_TRANSCRIPT = "one love cheese pizza with extra onions of pepperoni"
FIRST_RUN_TRANSCRIPT = "love cheese pizza with extra onions of pepperoni"


def parse(text, pending=None):
    return RuleBasedInterpreter().interpret(text, pending)


def committed(h):
    return h.session.committed


def place(h, *utterances):
    """Say each utterance, then the caller's 'yes' to the read-back."""
    for u in utterances:
        r = h.handle(u)
    return r, h.handle("yes")


# ---------------------------------------------------------------- boundary

def test_reference_impls_satisfy_protocols():
    assert isinstance(RuleBasedInterpreter(), IntentInterpreter)
    assert isinstance(RequiredFieldsValidator(), IntentValidator)
    assert isinstance(SimpleAuthorizer(), CartAuthorizer)
    assert isinstance(InMemorySession(), OrderSession)
    assert isinstance(TemplateResponder(), ResponseBuilder)
    assert isinstance(RuleBasedConfirmation(), ConfirmationClassifier)


def test_corx_boundary_does_not_import_lakewood():
    root = Path(__file__).resolve().parent.parent
    for name in ("intent.py", "fsm.py", "reference_fsm.py", "orchestrator.py"):
        tree = ast.parse((root / name).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            mods = ([a.name for a in node.names] if isinstance(node, ast.Import)
                    else [node.module or ""] if isinstance(node, ast.ImportFrom) else [])
            assert not any(m.split(".")[0] == "lakewood" for m in mods), (name, mods)


# ------------------------------------------- hard rule: no silent drops

def test_only_love_is_unparsed_in_real_transcript_and_it_is_never_spoken_back():
    h = build_reference_handler()
    r = h.handle(REAL_TRANSCRIPT)
    assert [s.text for s in r.intent.unparsed] == ["love"]          # "of" is now a connector
    assert [s.text for s in r.intent.connectors] == ["with", "of"]
    assert r.status == "clarify"
    assert r.response == "Sorry. What size would you like for the cheese pizza?"
    assert "love" not in r.response.lower()
    assert committed(h) == []
    assert [s.text for s in h.unparsed_log] == ["love"]              # still logged
    assert [s.text for s in h.connector_log] == ["with", "of"]
    assert r.intent.items == [OrderItem(1, None, "cheese", ["extra onions", "pepperoni"])]


def test_first_run_transcript_reports_only_love():
    r = build_reference_handler().handle(FIRST_RUN_TRANSCRIPT)
    assert [s.text for s in r.intent.unparsed] == ["love"]
    assert r.status == "clarify"


def test_unparsed_words_are_never_spoken_back_for_any_clarification():
    for text, bad in [(REAL_TRANSCRIPT, "love"), ("one large cheese pizza banana", "banana"),
                      ("two zzz large", "zzz"), ("large cheese pizza yeti with extra onions", "yeti")]:
        r = build_reference_handler().handle(text)
        assert r.status == "clarify"
        assert not re.search(rf"\b{bad}\b", r.response.lower()), (text, r.response)
        assert bad in [s.text for s in r.intent.unparsed]


def test_unparsed_words_still_block_commit_even_when_every_slot_is_filled():
    h = build_reference_handler()
    r = h.handle("one large cheese pizza banana")
    assert r.status == "clarify" and "anything else" in r.response
    assert committed(h) == [] and h.awaiting is None


def test_unparsed_only_clarification_holds_the_complete_item_instead_of_dropping_it():
    """
    Was: unparsed-only clarification dropped ALL held items (pending=None), on the theory that
    the caller would be asked to "say your order again" and a repeat would double them. That
    lost real order content when the caller's next utterance was a CONTINUATION rather than a
    repeat (see test_negation_and_reference.py's s2_p09/p37/p38 reproductions). Now: the
    complete item is held, the caller is asked "anything else" (not told to repeat), and a
    literal repeat is deduplicated instead of appended twice.
    """
    h = build_reference_handler()
    h.handle("one large cheese pizza banana")
    assert h.pending is not None
    assert h.pending.items == [OrderItem(1, "large", "cheese", [])]

    # A genuine continuation (a second, different item) is preserved, not scored as a whole
    # new order that silently drops the first one.
    r = h.handle("one small pepperoni")
    assert r.status == "confirm"
    assert r.intent.items == [OrderItem(1, "large", "cheese", []), OrderItem(1, "small", "pepperoni", [])]


def test_unparsed_only_clarification_then_a_literal_repeat_does_not_double_the_item():
    h = build_reference_handler()
    h.handle("one large cheese pizza banana")
    r = h.handle("one large cheese pizza")
    assert r.status == "confirm"
    assert r.intent.items == [OrderItem(1, "large", "cheese", [])]


def test_missing_slot_clarification_holds_items_and_asks_only_that_slot():
    h = build_reference_handler()
    r = h.handle("one cheese pizza banana")
    assert r.response == "Sorry. What size would you like for the cheese pizza?"
    assert h.pending.items == [OrderItem(1, None, "cheese", [])]
    assert [s.text for s in h.unparsed_log] == ["banana"]


# ------------------------------------------------ connectors

def test_connectors_are_recorded_not_dropped_not_unparsed():
    intent = parse("one large pepperoni and one medium cheese with extra sauce")
    assert [s.text for s in intent.connectors] == ["and", "with"]
    assert intent.unparsed == []
    assert [s.text for s in parse("one large pepperoni plus one small cheese").connectors] == ["plus"]
    assert len(parse("one large pepperoni plus one small cheese").items) == 2
    assert len(parse("one large pepperoni also one small cheese").items) == 2


def test_of_and_on_join_toppings_without_changing_structure():
    items = parse("one large cheese pizza with extra onions of pepperoni").items
    assert items == [OrderItem(1, "large", "cheese", ["extra onions", "pepperoni"])]
    items = parse("one large cheese pizza with extra onions on pepperoni").items
    assert items == [OrderItem(1, "large", "cheese", ["extra onions", "pepperoni"])]


def test_words_outside_the_connector_list_stay_unparsed_and_block():
    intent = parse("one large pepperoni or cheese")
    assert [s.text for s in intent.unparsed] == ["or cheese"]    # "or" + the now-ambiguous "cheese"
    assert build_reference_handler().handle("one large pepperoni or cheese").status == "clarify"


def test_isolated_connector_is_unparsed():
    assert [s.text for s in parse("and").unparsed] == ["and"]
    assert [s.text for s in parse("of").unparsed] == ["of"]
    assert [s.text for s in parse("love of hate").unparsed] == ["love of hate"]   # contiguous -> one span


def test_connector_at_edge_next_to_an_entity_is_accepted():
    intent = parse("and one large cheese pizza")
    assert intent.unparsed == [] and [s.text for s in intent.connectors] == ["and"]


def test_every_unknown_token_lands_in_an_unparsed_span():
    for text in [REAL_TRANSCRIPT, FIRST_RUN_TRANSCRIPT, "two banana large pepperoni zzz",
                 "[unk] large cheese", "large cheese pizza with extra onions and pineapple the yeti"]:
        toks = tokenize(text)
        intent = parse(text)
        in_spans = [t for s in intent.unparsed for t in toks[s.start:s.end]]
        for t in toks:
            if t not in KNOWN and not t.isdigit():
                assert t in in_spans, (text, t)


def test_dangling_modifier_is_unparsed_not_dropped():
    assert [s.text for s in parse("one large cheese with extra").unparsed] == ["extra"]
    assert [s.text for s in parse("one large cheese with green").unparsed] == ["green"]


def test_ambiguous_second_pizza_type_is_surfaced_not_guessed():
    intent = parse("one large pepperoni and cheese")
    assert [s.text for s in intent.unparsed] == ["cheese"]
    assert len(intent.items) == 1 and intent.items[0].toppings == []


# ------------------------------------------ hard rule: no defaulted fields

def test_size_is_never_defaulted():
    h = build_reference_handler()
    r = h.handle("one cheese pizza")
    assert r.intent.items[0].size is None
    assert r.status == "clarify" and "What size" in r.response
    assert committed(h) == []


def test_no_count_at_all_is_not_defaulted_and_asks():
    h = build_reference_handler()
    r = h.handle("large with sausage")          # nothing countable: no number, article, noun or pizza type
    assert r.intent.items[0].quantity is None
    assert r.status == "clarify" and "How many" in r.response


# ------------------------------- decision 1: singular noun = quantity 1

def test_article_a_is_quantity_one_and_asks_nothing():
    h = build_reference_handler()
    r = h.handle("a large pepperoni")
    assert r.intent.items == [OrderItem(1, "large", "pepperoni", [])]
    assert r.status == "confirm"               # straight to read-back, no clarification


def test_bare_singular_pizza_without_article_is_quantity_one_and_asks_nothing():
    h = build_reference_handler()
    r = h.handle("large pepperoni pizza")
    assert r.intent.items == [OrderItem(1, "large", "pepperoni", [])]
    assert r.status == "confirm"


def test_plural_pizzas_without_a_count_still_asks():
    assert parse("pepperoni pizzas").items[0].quantity is None
    h = build_reference_handler()
    r = h.handle("large pepperoni pizzas")
    assert r.intent.items[0].quantity is None
    assert r.status == "clarify" and "How many" in r.response
    assert h.pending is not None and committed(h) == []


def test_bare_singular_pizza_type_is_quantity_one():
    assert parse("large pepperoni").items == [OrderItem(1, "large", "pepperoni", [])]
    assert build_reference_handler().handle("medium supreme").status == "confirm"


def test_toppings_alone_do_not_imply_a_quantity():
    assert parse("one large with pepperoni").items[0].quantity == 1            # explicit
    assert parse("large with pepperoni").items[0].quantity is None             # only a topping


def test_pizza_type_in_a_topping_list_is_not_a_second_pizza():
    items = parse("large cheese pizza with pepperoni").items
    assert len(items) == 1 and items[0].quantity == 1


def test_implied_quantity_can_be_changed_after_a_no():
    h = build_reference_handler()
    assert h.handle("large pepperoni").status == "confirm"       # read back as 1
    h.handle("no")
    r = h.handle("two")
    assert r.status == "confirm"
    assert r.intent.items == [OrderItem(2, "large", "pepperoni", [])]
    assert "2 large pepperoni pizzas" in r.response


def test_explicit_number_wins_over_noun_number():
    assert parse("two large pepperoni pizzas").items[0].quantity == 2
    assert parse("three large pepperoni pizza").items[0].quantity == 3


# -------------------------- decision 2: mandatory read-back before commit

def test_clean_single_turn_order_is_read_back_before_commit():
    h = build_reference_handler()
    r = h.handle("two large pepperoni pizzas")          # complete, valid, authorized, one turn
    assert r.status == "confirm"
    assert committed(h) == []                           # NOT committed yet
    assert "2 large pepperoni pizzas" in r.response and "Is that right?" in r.response
    assert h.awaiting is not None

    r2 = h.handle("yes")
    assert r2.status == "committed"
    assert committed(h) == [OrderItem(2, "large", "pepperoni", [])]
    assert h.awaiting is None


def test_nothing_reaches_the_session_before_yes():
    class SpySession(InMemorySession):
        def __init__(self):
            super().__init__()
            self.calls = 0

        def commit(self, intent):
            self.calls += 1
            super().commit(intent)

    h = build_reference_handler()
    h.session = SpySession()
    h.handle("one large cheese pizza")
    assert h.session.calls == 0
    h.handle("yes")
    assert h.session.calls == 1


def test_no_to_read_back_commits_nothing_and_holds_the_order():
    h = build_reference_handler()
    h.handle("one large cheese pizza")
    r = h.handle("no")
    assert r.status == "clarify" and "What should I change?" in r.response
    assert committed(h) == [] and h.awaiting is None
    assert h.pending.items == [OrderItem(1, "large", "cheese", [])]


def test_correction_after_read_back_merges_and_is_read_back_again():
    h = build_reference_handler()
    h.handle("one large cheese pizza")
    r = h.handle("actually medium")
    assert r.status == "confirm" and committed(h) == []
    assert r.intent.items == [OrderItem(1, "medium", "cheese", [])]
    h.handle("yes")
    assert committed(h) == [OrderItem(1, "medium", "cheese", [])]


def test_yes_without_a_read_back_commits_nothing():
    h = build_reference_handler()
    r = h.handle("yes")
    assert committed(h) == [] and r.status == "clarify"      # "yes" is unparsed, surfaced


def test_authorizer_is_rechecked_at_commit_time():
    class FlipAuthorizer:
        def __init__(self):
            self.calls = 0

        def authorize(self, intent):
            self.calls += 1
            return AuthDecision(self.calls == 1, "cart changed")

    h = build_reference_handler()
    h.authorizer = FlipAuthorizer()
    assert h.handle("one large cheese pizza").status == "confirm"
    r = h.handle("yes")
    assert r.status == "denied" and "cart changed" in r.response and committed(h) == []


def test_confirmation_classifier():
    c = RuleBasedConfirmation()
    for yes in ["yes", "yeah", "yes please", "that's right", "correct", "yep that's correct", "okay"]:
        assert c.classify(yes) == "yes", yes
    for no in ["no", "nope", "no thanks", "that's not right", "wrong"]:
        assert c.classify(no) == "no", no
    for other in ["", "actually medium", "yes and one more cheese", "no onions please", "large"]:
        assert c.classify(other) == "other", other


# --------------------- decision 3: short acknowledgement as its own segment

def test_first_segment_is_a_short_ack_for_every_outcome_and_independent_of_order_size():
    h = build_reference_handler()
    small = h.handle("one large cheese pizza")
    h.reset()
    big = h.handle("two large pepperoni pizzas and one small sausage pizza with mushrooms and green peppers")
    assert small.status == big.status == "confirm"
    assert small.segments[0] == big.segments[0]
    assert len(big.segments[1]) > 3 * len(small.segments[0])          # the detail is long...
    results = [small, big,
               build_reference_handler().handle(REAL_TRANSCRIPT),     # clarify with unparsed
               build_reference_handler().handle("50 large pepperoni"),  # denied
               build_reference_handler().handle("please")]            # no_input
    h2 = build_reference_handler()
    h2.handle("one large cheese pizza")
    results.append(h2.handle("no"))                                    # rejected
    results.append(h2.handle("one large cheese pizza"))
    results.append(h2.handle("yes"))                                   # committed
    for r in results:
        assert len(r.segments) >= 2, r
        assert len(r.segments[0].split()) <= 2, (r.status, r.segments)


def test_stream_response_synthesizes_segments_independently_and_lazily():
    class RecordingTTS:
        def __init__(self):
            self.calls = []

        def synthesize_stream(self, text):
            self.calls.append(text)
            yield b"a"
            yield b"b"

    tts = RecordingTTS()
    stream = orchestrator.stream_response(tts, ["Got it.", "That's a very long read-back. Is that right?"])
    assert next(stream) == b"a"
    assert tts.calls == ["Got it."]            # first audio needs only the acknowledgement
    assert list(stream) == [b"b", b"a", b"b"]
    assert tts.calls == ["Got it.", "That's a very long read-back. Is that right?"]


# ------------------------------------------------ item-level association

def test_multi_item_association():
    items = parse("one large pepperoni and one medium cheese with extra sauce").items
    assert items == [OrderItem(1, "large", "pepperoni", []),
                     OrderItem(1, "medium", "cheese", ["extra sauce"])]


def test_pizza_type_words_after_with_are_toppings():
    items = parse("large cheese pizza with extra onions and pepperoni").items
    assert items == [OrderItem(1, "large", "cheese", ["extra onions", "pepperoni"])]


# -------------------------------- decision 1 (earlier): u08 pending / correction

def test_u08_two_turns_resolve_to_one_order_medium_pepperoni():
    h = build_reference_handler()

    r1 = h.handle("large")
    assert r1.status == "clarify" and committed(h) == []      # held, not committed
    assert "What kind of pizza would you like for the large one?" in r1.response
    assert h.pending is not None

    r2 = h.handle("actually medium pepperoni")
    assert r2.intent.items == [OrderItem(1, "medium", "pepperoni", [])]      # ONE item, large replaced
    assert committed(h) == []                                                # read back first
    assert r2.status == "confirm" and "1 medium pepperoni pizza" in r2.response

    r3 = h.handle("yes")
    assert r3.status == "committed"
    assert committed(h) == [OrderItem(1, "medium", "pepperoni", [])]
    assert h.pending is None and h.awaiting is None


def test_u08_two_turns_with_quantity_commits_exactly_one_correct_order():
    h = build_reference_handler()
    h.handle("large")
    r, done = place(h, "actually one medium pepperoni")
    assert r.status == "confirm" and done.status == "committed"
    assert committed(h) == [OrderItem(1, "medium", "pepperoni", [])]


def test_u08_single_utterance_correction_is_one_item():
    assert parse("large actually medium pepperoni").items == [OrderItem(1, "medium", "pepperoni", [])]


def test_held_fragment_without_correction_is_not_guessed_away():
    h = build_reference_handler()
    h.handle("large")
    r = h.handle("one medium pepperoni")          # no "actually": conflicting size => new item
    assert r.intent.items == [OrderItem(None, "large", None, []), OrderItem(1, "medium", "pepperoni", [])]
    assert r.status == "clarify" and "What kind of pizza would you like for the large one?" in r.response
    assert committed(h) == []


def test_held_fragment_is_completed_by_non_conflicting_followup():
    h = build_reference_handler()
    h.handle("one large")
    r, done = place(h, "pepperoni")
    assert r.status == "confirm" and done.status == "committed"
    assert committed(h) == [OrderItem(1, "large", "pepperoni", [])]


# ------------------------------------------------- authorization / misc

def test_authorizer_denial_commits_nothing_and_says_why():
    h = build_reference_handler()
    r = h.handle("50 large pepperoni")
    assert r.status == "denied" and "quantity 50" in r.response
    assert committed(h) == [] and h.pending is None and h.awaiting is None


def test_empty_utterance_is_no_input_and_touches_nothing():
    h = build_reference_handler()
    r = h.handle("please")
    assert r.status == "no_input" and h.pending is None and committed(h) == []


def test_silent_turn_after_fragment_re_asks_and_keeps_held_context():
    h = build_reference_handler()
    h.handle("large")
    r = h.handle("please")
    assert r.status == "clarify" and "What kind of pizza" in r.response
    assert h.pending.items == [OrderItem(None, "large", None, [])]


def test_reset_clears_state():
    h = build_reference_handler()
    h.handle("one large cheese pizza")
    h.reset()
    assert h.pending is None and h.awaiting is None and h.last_intent is None and h.unparsed_log == []


# --------------------------- end to end: VAD splits a turn, FSM merges it

class FakeVAD:
    """Turn 1 speech = frames 2..5, turn 2 speech = frames 8..11; counter survives reset()."""

    class config:
        silence_ms = 280

    def __init__(self):
        self.i = 0

    def process_frame(self, frame):
        i, self.i = self.i, self.i + 1
        return {2: "speech_start", 5: "speech_end", 8: "speech_start", 11: "speech_end"}.get(i)

    def flush(self):
        return None

    def reset(self):
        pass


class FakeSTT:
    def __init__(self, finals):
        self.finals = list(finals)

    def accept_frame(self, frame):
        return None, None

    def force_final(self):
        return self.finals.pop(0)

    def reset(self):
        pass


class FakeTTS:
    def synthesize_stream(self, text):
        yield b"\x00\x00"


def test_run_conversation_merges_turns_split_by_vad(monkeypatch):
    frames = [bytes([i]) * 640 for i in range(15)]
    monkeypatch.setattr(orchestrator, "read_frames_from_wav", lambda path: iter(frames))
    h = build_reference_handler()
    recs = orchestrator.run_conversation("ignored.wav", FakeVAD(), FakeSTT(["large", "actually medium pepperoni"]),
                                         FakeTTS(), h, call_id="t", persist=False)
    assert [r["transcript"] for r in recs] == ["large", "actually medium pepperoni"]
    assert [r["fsm_status"] for r in recs] == ["clarify", "confirm"]
    assert h.last_intent.items == [OrderItem(1, "medium", "pepperoni", [])]
    assert all("post_speech_wait_ms" in r for r in recs)
    assert recs[0]["unparsed_spans"] == [] and recs[1]["connectors"] == []
    assert all(r["first_segment_words"] <= 2 for r in recs)


def test_a_vad_blip_with_no_words_does_not_end_the_conversation(monkeypatch):
    """Was the r04 bug: VAD fired on a click, Vosk returned nothing, and the rest of the recording was dropped."""
    frames = [bytes([i]) * 640 for i in range(15)]
    monkeypatch.setattr(orchestrator, "read_frames_from_wav", lambda path: iter(frames))

    class CountingTTS(FakeTTS):
        calls = 0

        def synthesize_stream(self, text):
            CountingTTS.calls += 1
            yield b"\x00\x00"

    h = build_reference_handler()
    recs = orchestrator.run_conversation("ignored.wav", FakeVAD(), FakeSTT(["", "one large cheese pizza"]),
                                         CountingTTS(), h, call_id="t", persist=False)
    assert [r["fsm_status"] for r in recs] == ["no_transcript", "confirm"]
    assert [r["transcript"] for r in recs] == ["", "one large cheese pizza"]
    assert "post_speech_wait_ms" not in recs[0] and "post_speech_wait_ms" in recs[1]
    assert CountingTTS.calls == 1                       # nothing is said in reply to a blip
    assert h.last_intent.items[0].item == "cheese"


def test_exhausted_stream_still_ends_the_conversation(monkeypatch):
    frames = [bytes([i]) * 640 for i in range(15)]
    monkeypatch.setattr(orchestrator, "read_frames_from_wav", lambda path: iter(frames))
    recs = orchestrator.run_conversation("ignored.wav", FakeVAD(), FakeSTT(["large", "actually medium pepperoni"]),
                                         FakeTTS(), build_reference_handler(), call_id="t", persist=False)
    assert len(recs) == 2          # a third pass over silence returns None and stops

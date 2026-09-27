import pytest

from intent import OrderItem
from reference_fsm import RuleBasedInterpreter, build_reference_handler


def parse(text, pending=None):
    return RuleBasedInterpreter().interpret(text, pending)


def item(q=None, size=None, kind=None, toppings=(), excluded=()):
    return OrderItem(q, size, kind, list(toppings), list(excluded))


# ------------------------------------------------------------------ negation

@pytest.mark.parametrize("cue", ["no", "without", "minus", "hold the", "skip the", "hold", "with no"])
def test_every_negation_cue_routes_to_excluded_toppings(cue):
    intent = parse(f"a large veggie pizza {cue} onions")
    assert intent.items == [item(1, "large", "veggie", excluded=["onions"])]
    assert intent.unparsed == []                       # not emitted as a topping, cue not left unparsed


def test_exclusion_is_a_real_field_not_a_positive_topping():
    it = parse("a large veggie pizza without onions").items[0]
    assert it.excluded_toppings == ["onions"] and it.toppings == []


def test_pizza_type_words_can_be_excluded_without_becoming_a_second_pizza():
    intent = parse("a large pepperoni pizza with no cheese")
    assert intent.items == [item(1, "large", "pepperoni", excluded=["cheese"])]
    assert parse("a large supreme without pepperoni").items == [item(1, "large", "supreme", excluded=["pepperoni"])]


def test_negation_applies_across_a_list_and_multiword_toppings():
    assert parse("a large veggie pizza without onions and mushrooms").items[0].excluded_toppings == [
        "onions", "mushrooms"]
    assert parse("a large veggie pizza without green peppers").items[0].excluded_toppings == ["green peppers"]
    assert parse("a large veggie pizza with no extra onions").items[0].excluded_toppings == ["extra onions"]


def test_positive_and_negative_toppings_on_the_same_item():
    it = parse("a large veggie pizza with olives no onions").items[0]
    assert (it.toppings, it.excluded_toppings) == (["olives"], ["onions"])
    it = parse("a large veggie pizza without onions with mushrooms").items[0]
    assert (it.toppings, it.excluded_toppings) == (["mushrooms"], ["onions"])       # "with" ends the negation


def test_negation_does_not_leak_into_the_next_item():
    a, b = parse("a large veggie pizza without onions and a small cheese pizza with mushrooms").items
    assert (a.excluded_toppings, a.toppings) == (["onions"], [])
    assert (b.excluded_toppings, b.toppings) == ([], ["mushrooms"])


def test_a_cue_with_no_topping_after_it_is_not_a_negation_and_stays_unparsed():
    intent = parse("a large veggie pizza no banana")
    assert [s.text for s in intent.unparsed] == ["no banana"] and intent.items[0].excluded_toppings == []
    assert [s.text for s in parse("no").unparsed] == ["no"]
    assert [s.text for s in parse("a large veggie pizza no").unparsed] == ["no"]


def test_exclusions_are_read_back_out_loud():
    h = build_reference_handler()
    r = h.handle("a large veggie pizza with no onions")
    assert r.status == "confirm"
    assert "1 large veggie pizza, no onions" in r.response
    assert "with onions" not in r.response
    r2 = build_reference_handler().handle("a large veggie pizza with olives without onions and mushrooms")
    assert "1 large veggie pizza with olives, no onions and no mushrooms" in r2.response


def test_a_positive_topping_reads_back_differently_from_an_exclusion():
    """The safety net: if a parse ever mixes them up, the caller hears the difference."""
    said_no = build_reference_handler().handle("a large veggie pizza without onions").response
    said_yes = build_reference_handler().handle("a large veggie pizza with onions").response
    assert said_no != said_yes and "no onions" in said_no and "with onions" in said_yes


def test_exclusion_is_committed_as_an_exclusion():
    h = build_reference_handler()
    h.handle("a large veggie pizza without onions")
    assert h.handle("yes").status == "committed"
    assert h.session.committed == [item(1, "large", "veggie", excluded=["onions"])]


def test_negation_survives_a_clarification_turn():
    """Was the strict-xfail gap: the clarification path used to launder 'no onions' into 'with onions'."""
    h = build_reference_handler()
    r1 = h.handle("a veggie pizza with no onions")
    assert r1.status == "clarify" and "What size" in r1.response
    assert h.pending.items == [item(1, None, "veggie", excluded=["onions"])]
    r2 = h.handle("large")
    assert r2.status == "confirm"
    assert "1 large veggie pizza, no onions" in r2.response and "with onions" not in r2.response
    h.handle("yes")
    assert h.session.committed == [item(1, "large", "veggie", excluded=["onions"])]


def test_an_exclusion_can_be_added_after_the_read_back():
    h = build_reference_handler()
    assert h.handle("a large veggie pizza").status == "confirm"
    r = h.handle("no onions")                        # NOT a bare "no": classified as more input
    assert r.status == "confirm" and r.intent.items == [item(1, "large", "veggie", excluded=["onions"])]
    assert "no onions" in r.response


# ---- requested AND excluded

@pytest.mark.parametrize("text", [
    "a large hawaiian pizza with ham without ham",
    "a large hawaiian pizza without ham with ham",
    "a large hawaiian pizza with extra ham without ham",
    "a large hawaiian pizza with ham no ham",
])
def test_exclusion_wins_when_a_topping_is_both_requested_and_excluded_in_one_utterance(text):
    it = parse(text).items[0]
    assert it.toppings == [] and it.excluded_toppings == ["ham"]


def test_an_explicit_correction_marker_lets_the_later_statement_win():
    """Exclusion-wins is only the default for an unmarked conflict; 'actually' says which one is the change."""
    assert parse("a large hawaiian pizza without ham actually with ham").items[0].toppings == ["ham"]
    assert parse("a large hawaiian pizza without ham actually with ham").items[0].excluded_toppings == []
    it = parse("a large hawaiian pizza with ham actually without ham").items[0]
    assert it.toppings == [] and it.excluded_toppings == ["ham"]


def test_the_conflict_is_stated_in_the_read_back():
    r = build_reference_handler().handle("a large hawaiian pizza with ham without ham")
    assert r.status == "confirm" and "no ham" in r.response and "with ham" not in r.response


def test_a_later_turn_can_reverse_an_earlier_exclusion_and_vice_versa():
    h = build_reference_handler()
    h.handle("a large hawaiian pizza without ham")
    r = h.handle("with ham")                          # a new statement about ham replaces the old one
    assert r.intent.items == [item(1, "large", "hawaiian", toppings=["ham"])]

    h = build_reference_handler()
    h.handle("a large hawaiian pizza with ham")
    r = h.handle("without ham")
    assert r.intent.items == [item(1, "large", "hawaiian", excluded=["ham"])]

    h = build_reference_handler()
    h.handle("a large hawaiian pizza without ham")
    r = h.handle("without pineapple")
    assert r.intent.items[0].excluded_toppings == ["ham", "pineapple"]


# ------------------------------------------------------- referential "one"

def test_a_large_one_refers_to_the_pizza_already_named_not_a_new_item():
    """The exact case Track B found."""
    intent = parse("I'd like a supreme pizza , a small one with mushrooms")
    assert intent.items == [item(1, "small", "supreme", ["mushrooms"])]
    assert intent.unparsed == []


def test_a_size_one_without_an_article():
    assert parse("a supreme pizza, large one").items == [item(1, "large", "supreme")]


def test_make_that_a_large_one_resizes_the_established_item():
    h = build_reference_handler()
    assert h.handle("a medium supreme pizza").status == "confirm"
    r = h.handle("make that a large one")
    assert r.status == "confirm" and r.intent.items == [item(1, "large", "supreme")]
    assert "1 large supreme pizza" in r.response
    h.handle("yes")
    assert h.session.committed == [item(1, "large", "supreme")]


def test_ill_take_a_large_one_instead_resizes_the_established_item():
    h = build_reference_handler()
    h.handle("a medium supreme pizza")
    r = h.handle("I'll take a large one instead")
    assert r.status == "confirm" and r.intent.items == [item(1, "large", "supreme")]


def test_a_large_one_in_the_same_utterance_as_a_sized_item_needs_a_marker():
    intent = parse("a medium supreme pizza actually a large one")
    assert intent.items == [item(1, "large", "supreme")]
    intent = parse("a large pepperoni pizza and a small one")     # another pizza, or a resize? ambiguous
    assert len(intent.items) == 1 and intent.items[0].size == "large"
    assert [s.text for s in intent.unparsed] == ["a small one"]


def test_a_large_one_with_nothing_established_is_one_incomplete_item():
    h = build_reference_handler()
    r = h.handle("a large one")
    assert r.intent.items == [item(1, "large", None)] and r.status == "clarify"
    assert "What kind of pizza" in r.response


def test_numeric_one_is_still_a_count():
    assert parse("one large pepperoni and one small cheese").items == [
        item(1, "large", "pepperoni"), item(1, "small", "cheese")]
    assert parse("large one pepperoni").items[0].item == "pepperoni"


def test_make_that_is_a_correction_marker_and_a_bare_make_is_unparsed():
    h = build_reference_handler()
    h.handle("a large cheese pizza")
    assert h.handle("make that medium").intent.items == [item(1, "medium", "cheese")]
    assert [s.text for s in parse("make a large cheese").unparsed] == ["make"]


# ------------------------------------- deliberate choices on cue flexibility

def test_a_determiner_between_cue_and_topping_is_accepted():
    """DECISION: flexible for 'any'/'the' - pure determiners, unambiguous, safe to skip."""
    for text in ["a large veggie pizza without any onions", "a large veggie pizza with no any onions",
                 "a large veggie pizza hold any onions", "a large veggie pizza no the onions"]:
        intent = parse(text)
        assert intent.items == [item(1, "large", "veggie", excluded=["onions"])], text
        assert intent.unparsed == [], text


def test_without_any_onions_reads_back_as_an_exclusion():
    r = build_reference_handler().handle("a large veggie pizza without any onions")
    assert r.status == "confirm" and "1 large veggie pizza, no onions" in r.response


def test_a_cue_and_determiner_with_no_topping_stay_unparsed_and_blocked():
    intent = parse("a large veggie pizza without any")
    assert [s.text for s in intent.unparsed] == ["without any"]
    assert build_reference_handler().handle("a large veggie pizza without any").status == "clarify"


def test_or_inside_a_negation_list_means_neither_and_is_recorded_as_a_connector():
    """DECISION: negation distributes over 'or' ('no onions or mushrooms' = neither) - safe to accept."""
    intent = parse("a large veggie pizza no onions or mushrooms")
    assert intent.items == [item(1, "large", "veggie", excluded=["onions", "mushrooms"])]
    assert intent.unparsed == [] and [s.text for s in intent.connectors] == ["or"]
    three = parse("a large supreme pizza without onions or mushrooms or olives").items[0]
    assert three.excluded_toppings == ["onions", "mushrooms", "olives"]
    r = build_reference_handler().handle("a large veggie pizza no onions or mushrooms")
    assert r.status == "confirm" and "no onions and no mushrooms" in r.response


def test_or_anywhere_else_stays_unparsed_and_blocked():
    """DECISION: outside a negation list 'or' is a real ambiguity, so it blocks."""
    for text, flagged in [("a large veggie pizza with onions or mushrooms", "or"),
                          ("a large pepperoni or cheese", "or cheese"),
                          ("a large veggie pizza no onions or", "or"),
                          ("a large veggie pizza no onions or banana", "or banana")]:
        assert flagged in [s.text for s in parse(text).unparsed], text
        assert build_reference_handler().handle(text).status == "clarify", text


def test_or_list_after_a_positive_topping_does_not_turn_positive_toppings_negative():
    it = parse("a large veggie pizza with olives no onions or mushrooms").items[0]
    assert (it.toppings, it.excluded_toppings) == (["olives"], ["onions", "mushrooms"])


# ------------------------------------------------------ correction precedence

def test_precedence_marker_makes_the_later_statement_win_across_slots():
    for marker in ["actually", "make that", "make it", "wait", "no wait", "sorry", "I mean"]:
        assert parse(f"a large pepperoni pizza {marker} medium").items == [item(1, "medium", "pepperoni")], marker
    assert parse("a large pepperoni pizza actually cheese").items == [item(1, "large", "cheese")]
    assert parse("two large pepperoni pizzas wait just one").items[0].quantity == 1
    assert parse("a large pepperoni pizza, I'd take a medium instead").items == [item(1, "medium", "pepperoni")]


def test_precedence_marker_works_across_turns_too():
    for marker in ["actually", "make that", "wait", "no wait", "sorry", "I mean"]:
        h = build_reference_handler()
        h.handle("a large pepperoni pizza")
        r = h.handle(f"{marker} medium")
        assert r.intent.items == [item(1, "medium", "pepperoni")], marker
        assert r.status == "confirm"
    h = build_reference_handler()
    h.handle("a large pepperoni pizza")
    assert h.handle("medium instead").intent.items == [item(1, "medium", "pepperoni")]


def test_precedence_without_a_marker_size_type_and_stated_quantity_are_not_overridden():
    """A conflicting unmarked statement opens a NEW item so the caller is asked, not guessed at."""
    h = build_reference_handler()
    h.handle("large")
    r = h.handle("one medium pepperoni")
    assert r.intent.items == [item(None, "large", None), item(1, "medium", "pepperoni")]
    assert r.status == "clarify"
    assert parse("a large pepperoni pizza a medium pepperoni pizza").items == [
        item(1, "large", "pepperoni"), item(1, "medium", "pepperoni")]


def test_precedence_without_a_marker_an_explicit_number_replaces_only_an_implied_quantity():
    h = build_reference_handler()
    h.handle("large pepperoni")                     # quantity 1 is only implied
    assert h.handle("no").status == "clarify"
    assert h.handle("two").intent.items == [item(2, "large", "pepperoni")]


def test_precedence_a_later_turn_replaces_an_earlier_toppings_statement_without_a_marker():
    h = build_reference_handler()
    h.handle("a large hawaiian pizza without ham")
    assert h.handle("with ham").intent.items == [item(1, "large", "hawaiian", toppings=["ham"])]


# ------------------------------------------------------------ 7b: recorded words

@pytest.mark.parametrize("filler", ["um", "uh", "ahh", "ah", "er", "hmm", "you know", "like"])
def test_fillers_are_recorded_not_blocking_and_do_not_change_the_order(filler):
    for text in [f"{filler} a large pepperoni pizza", f"a large {filler} pepperoni pizza",
                 f"a large pepperoni pizza {filler}", f"a large pepperoni {filler} pizza with onions"]:
        intent = parse(text)
        assert intent.unparsed == [], text
        assert intent.items[0].size == "large" and intent.items[0].item == "pepperoni", text
        assert [s.text for s in intent.fillers] == [filler], text


def test_fillers_are_transparent_to_list_joining_and_quantities():
    assert parse("one large pepperoni and um one small cheese").items == [
        item(1, "large", "pepperoni"), item(1, "small", "cheese")]
    assert parse("a large uh pepperoni, hmm no onions").items == [item(1, "large", "pepperoni", excluded=["onions"])]


def test_like_is_a_filler_only_when_it_is_not_the_verb():
    assert parse("I'd like a large cheese pizza").fillers == []
    assert parse("I would like a large cheese pizza").fillers == []
    assert [s.text for s in parse("a large like cheese pizza").fillers] == ["like"]


def test_a_lone_you_or_know_is_not_a_filler():
    assert [s.text for s in parse("a large you cheese pizza").unparsed] == ["you"]
    assert [s.text for s in parse("a large know cheese pizza").unparsed] == ["know"]


def test_a_turn_of_only_fillers_is_no_input_and_touches_nothing():
    h = build_reference_handler()
    r = h.handle("um uh you know")
    assert r.status == "no_input" and h.pending is None
    h.handle("large")
    assert h.handle("um").status == "clarify" and h.pending.items == [item(None, "large", None)]


def test_fillers_do_not_break_the_yes_no_read_back():
    h = build_reference_handler()
    h.handle("a large cheese pizza")
    assert h.handle("um yes").status == "committed"
    h = build_reference_handler()
    h.handle("a large cheese pizza")
    assert h.handle("uh you know no").status == "clarify" and h.session.committed == []


def test_fillers_and_closings_are_logged():
    h = build_reference_handler()
    h.handle("um a large cheese pizza thanks")
    assert [s.text for s in h.filler_log] == ["um"] and [s.text for s in h.closing_log] == ["thanks"]


@pytest.mark.parametrize("closing", ["thanks", "thank you"])
def test_closing_remarks_are_recorded_and_never_block(closing):
    r = build_reference_handler().handle(f"a large cheese pizza {closing}")
    assert r.status == "confirm" and [s.text for s in r.intent.closings] == [closing]
    assert r.intent.unparsed == []
    assert build_reference_handler().handle(f"{closing} a large cheese pizza").status == "confirm"


def test_thank_alone_is_not_a_closing():
    assert [s.text for s in parse("a large cheese pizza thank").unparsed] == ["thank"]


def test_a_couple_is_two():
    assert parse("a couple of large pepperoni pizzas").items == [item(2, "large", "pepperoni")]
    assert parse("a couple large pepperoni").items == [item(2, "large", "pepperoni")]
    assert parse("can I get a couple of medium veggie with extra onions").items == [
        item(2, "medium", "veggie", ["extra onions"])]
    assert [s.text for s in parse("a couple of large pepperoni pizzas").connectors] == ["of"]
    assert [s.text for s in parse("a large couple pizza").unparsed] == ["couple"]     # not "a couple"


def test_one_each_applies_the_count_to_every_item_listed():
    assert parse("large pepperoni and medium cheese one each").items == [
        item(1, "large", "pepperoni"), item(1, "medium", "cheese")]
    assert parse("large pepperoni pizzas and medium cheese pizzas, two each").items == [
        item(2, "large", "pepperoni"), item(2, "medium", "cheese")]
    three = parse("large pepperoni, medium cheese and small sausage, one each").items
    assert [i.quantity for i in three] == [1, 1, 1]


def test_each_that_contradicts_a_stated_quantity_is_flagged_not_guessed():
    intent = parse("one large pepperoni and two small cheese, one each")
    assert [s.text for s in intent.unparsed] == ["one each"]
    assert [i.quantity for i in intent.items] == [1, 2]
    assert [s.text for s in parse("large pepperoni each").unparsed] == ["each"]


def test_add_is_a_topping_introducer_like_with():
    assert parse("a small sausage pizza add mushrooms").items == [item(1, "small", "sausage", ["mushrooms"])]
    assert parse("a small sausage pizza and add extra olives").items == [
        item(1, "small", "sausage", ["extra olives"])]
    assert parse("a large veggie pizza add onions and mushrooms").items[0].toppings == ["onions", "mushrooms"]
    assert [s.text for s in parse("a small sausage pizza add mushrooms").connectors] == ["add"]


def test_add_can_also_open_an_extra_item_in_a_follow_up_turn():
    h = build_reference_handler()
    h.handle("a large pepperoni pizza")
    r = h.handle("add a small cheese")
    assert r.intent.items == [item(1, "large", "pepperoni"), item(1, "small", "cheese")]


def test_add_with_nothing_to_add_is_unparsed():
    assert [s.text for s in parse("add").unparsed] == ["add"]
    assert [s.text for s in parse("a large cheese pizza add banana").unparsed] == ["banana"]


def test_also_adds_another_pizza_and_ends_any_topping_or_negation_scope():
    """Found by the combined axis: 'without cheese also cheese pizza' swallowed the second pizza."""
    intent = parse("small pepperoni pizza add sauce without cheese also cheese pizza add pineapple without sauce")
    assert intent.items == [item(1, "small", "pepperoni", ["sauce"], ["cheese"]),
                            item(1, None, "cheese", ["pineapple"], ["sauce"])]
    assert intent.unparsed == []
    assert parse("a large pepperoni pizza with onions also cheese").items == [
        item(1, "large", "pepperoni", ["onions"]), item(1, None, "cheese")]


def test_and_and_plus_still_flag_a_second_bare_pizza_type_as_ambiguous():
    """'pepperoni and cheese pizza' can be ONE pizza with two toppings, so only 'also' is unambiguous."""
    assert [s.text for s in parse("a large pepperoni pizza and cheese").unparsed] == ["cheese"]
    assert [s.text for s in parse("a large pepperoni pizza plus cheese").unparsed] == ["cheese"]


def test_compound_pizza_names_are_never_toppings_so_they_start_a_new_item():
    """Found by 40-seed generalization run: 'without sauce and supreme' swallowed 'supreme' as an exclusion."""
    intent = parse("medium cheese with mushrooms and onions without sauce and supreme with olives without pepperoni")
    assert intent.items == [item(1, "medium", "cheese", ["mushrooms", "onions"], ["sauce"]),
                            item(1, None, "supreme", ["olives"], ["pepperoni"])]
    assert intent.unparsed == []


def test_a_topping_capable_type_after_an_exclusion_without_a_joiner_is_flagged_not_swallowed():
    """STT has no commas: 'no cheese sausage pizza' could be a list or a new pizza, so it must not guess."""
    intent = parse("small hawaiian pizza no cheese sausage pizza")
    assert intent.items[0].excluded_toppings == ["cheese"] and [s.text for s in intent.unparsed] == ["sausage"]


def test_a_size_word_after_an_unsized_typed_pizza_is_ambiguous_and_flagged():
    """'cheese pizza medium pepperoni' - the size could belong to either pizza (no commas in STT)."""
    intent = parse("cheese pizza medium pepperoni pizza")
    assert [s.text for s in intent.unparsed] == ["medium pepperoni"] and intent.items[0].size is None
    assert len(intent.items) == 1
    assert parse("cheese pizza and medium pepperoni pizza").items == [
        item(1, None, "cheese"), item(1, "medium", "pepperoni")]
    h = build_reference_handler()
    h.handle("a cheese pizza")            # a held item answered in the NEXT turn is still a plain fill
    assert h.handle("large").intent.items == [item(1, "large", "cheese")]


def test_casual_openers_are_glue_but_a_bare_to_is_not():
    """Casual "I'm gonna get ..." phrasing. 'to' must stay unparsed: it is how STT mishears 'two'."""
    intent = parse("i'm gonna get two large pepperoni pizzas and one small sausage pizza with mushroom")
    assert intent.unparsed == []
    assert intent.items == [item(2, "large", "pepperoni"), item(1, "small", "sausage", ["mushroom"])]
    assert [s.text for s in parse("to large pepperoni pizzas").unparsed] == ["to"]


def test_r03_real_utterance_with_ahh_opener_parses_clean():
    """Recording r03, confirmed by ear: 'ahh' is a recorded filler, 'can I get' is glue."""
    intent = parse("ahh can i get two large pepperoni pizzas and one small sausage pizza with mushroom")
    assert intent.unparsed == []
    assert [s.text for s in intent.fillers] == ["ahh"]
    assert intent.items == [item(2, "large", "pepperoni"), item(1, "small", "sausage", ["mushroom"])]

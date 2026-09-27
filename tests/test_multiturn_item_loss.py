"""
Regression coverage for the 3 unsafe commits found in the 50-phrase benchmark
(s2_p09_item_count, s2_p37_combined, s2_p38_combined) and the fix in fsm.py:
OrderTurnHandler now holds pending whenever intent.items is non-empty (not only when a slot
is missing), and _drop_repeats_of_pending prevents that from doubling a literal repeat.

Root cause (see fsm.py, reference_fsm.py TemplateResponder.clarify): a turn whose ONLY
validation issue was unparsed leftover words used to drop pending entirely, on the theory
that the caller would be told to repeat the whole order. That's correct when the item was
trivial and the caller does literally repeat it (test_unparsed_only_clarification_then_a_
literal_repeat_does_not_double_the_item in test_fsm.py) -- but wrong when the caller's next
utterance is a CONTINUATION (a different item) rather than a repeat: the already-complete,
correctly-parsed item was silently discarded, and the continuation was then scored as if it
were the caller's ENTIRE order.
"""
import dataclasses

from intent import OrderItem
from reference_fsm import build_reference_handler


def items(h):
    return h.last_intent.items if h.last_intent else []


def committed(h):
    return [dataclasses.asdict(i) for i in h.session.committed]


# ------------------------------------------------------------------ s2_p09 reproduction
# "I'd like medium cheese, small pepperoni" -- STT (both engines) split this into two turns
# by the comma pause; turn 1 mis-heard "I'd like" as "And let" but "medium cheese" itself
# parsed as a COMPLETE item. It was being dropped before turn 2 ("small pepperoni") ever
# arrived, so only the second item ever committed.
def test_a_complete_item_survives_leading_connector_noise_into_a_continuation():
    h = build_reference_handler()
    r1 = h.handle("And let medium cheese.")
    assert r1.status == "clarify"
    assert h.pending is not None and h.pending.items == [OrderItem(1, "medium", "cheese", [])]

    r2 = h.handle("Small pepperoni.")
    assert r2.status == "confirm"
    assert r2.intent.items == [OrderItem(1, "medium", "cheese", []), OrderItem(1, "small", "pepperoni", [])]

    r3 = h.handle("yes")
    assert r3.status == "committed"
    committed_items = h.session.committed
    assert committed_items == [OrderItem(1, "medium", "cheese", []), OrderItem(1, "small", "pepperoni", [])]


# --------------------------------------------------------- s2_p37 / s2_p38 reproduction
# Two items complete correctly across several clarification turns; the fix keeps both instead
# of losing them to a later turn's unrelated unparsed spillover.
def test_two_complete_items_both_survive_a_later_turns_unparsed_spillover():
    h = build_reference_handler()
    h.handle("Could I have a pepperoni pizza? A small one, extra pineapple, plus...")
    h.handle("A you know, veggie pizza.")
    # "cheese" here is unparsed (belongs to a 3rd item this utterance doesn't fully state) --
    # before the fix this wiped BOTH completed items (pepperoni, veggie) back to nothing.
    r = h.handle("Large one, extra sauce, cheese, pizza, you know.")
    assert r.status == "clarify"
    assert h.pending is not None
    kept = h.pending.items
    assert OrderItem(1, "small", "pepperoni", ["extra pineapple"]) in kept
    assert OrderItem(1, "large", "veggie", ["extra sauce"]) in kept
    assert len(kept) == 2   # neither item was lost


def test_known_remaining_limitation_a_third_items_lost_type_word_is_not_invented():
    """
    Documents what the fix does NOT attempt: when the pizza TYPE word for a third item is
    itself lost to STT (unparsed 'cheese', never reattached), the parser correctly does not
    invent "cheese" from the reference text -- it holds what it has and asks. This is the
    "parser cannot reconstruct the missing item reliably" case from the task: fixed by
    better STT or a revised confirmation flow, not by guessing here.
    """
    h = build_reference_handler()
    h.handle("Could I have a pepperoni pizza? A small one, extra pineapple, plus...")
    h.handle("A you know, veggie pizza.")
    h.handle("Large one, extra sauce, cheese, pizza, you know.")
    r = h.handle("A medium one, extra sauce.")
    # Whatever this resolves to, the word "cheese" must never appear as an invented item type
    # -- only real order-bearing words drive committed items.
    for it in r.intent.items:
        if it.item == "cheese":
            raise AssertionError("item type must never be invented from outside the transcript")


# --------------------------------------------------------------- "yes" while still clarifying
def test_yes_while_a_slot_is_still_unresolved_does_not_falsely_confirm():
    """
    fsm.awaiting (the confirm gate) is only set once an intent is COMPLETE and authorized.
    While a clarification is outstanding (fsm.pending set, fsm.awaiting still None), "yes" has
    nothing to confirm -- it must not be treated as approving an order that was never read
    back, and it must not commit anything.
    """
    h = build_reference_handler()
    h.handle("one cheese pizza banana")   # missing size -> clarify, pending set, awaiting None
    assert h.pending is not None and h.awaiting is None

    r = h.handle("yes")
    assert r.status != "committed"
    assert committed(h) == []
    # The held item must survive an unrelated "yes" the same way it survives any other noise.
    assert h.pending is not None
    assert any(it.item == "cheese" for it in h.pending.items)


def test_yes_mid_clarification_does_not_prevent_a_real_followup_from_completing_the_order():
    h = build_reference_handler()
    h.handle("one cheese pizza banana")
    h.handle("yes")                        # noise while nothing is awaiting confirmation
    r = h.handle("large")                  # the real answer to "what size"
    assert r.status == "confirm"
    assert r.intent.items == [OrderItem(1, "large", "cheese", [])]


# --------------------------------------------------------- multi-item + trailing incomplete
def test_multiple_items_with_a_trailing_incomplete_item_holds_all_of_them():
    h = build_reference_handler()
    r1 = h.handle("one large pepperoni and one small cheese and a medium")
    assert r1.status == "clarify"   # the trailing "medium" item has no type yet
    assert h.pending is not None
    kept = h.pending.items
    assert OrderItem(1, "large", "pepperoni", []) in kept
    assert OrderItem(1, "small", "cheese", []) in kept

    r2 = h.handle("supreme")
    assert r2.status == "confirm"
    assert OrderItem(1, "large", "pepperoni", []) in r2.intent.items
    assert OrderItem(1, "small", "cheese", []) in r2.intent.items
    assert OrderItem(1, "medium", "supreme", []) in r2.intent.items
    assert len(r2.intent.items) == 3


# --------------------------------------------------------- corrections after a read-back
def test_correction_after_read_back_still_replaces_not_doubles():
    h = build_reference_handler()
    r1 = h.handle("large pepperoni")
    assert r1.status == "confirm"
    r2 = h.handle("actually make that medium")
    assert r2.status == "confirm"
    assert r2.intent.items == [OrderItem(1, "medium", "pepperoni", [])]


# --------------------------------------------------------- negation / excluded toppings
def test_negation_survives_the_same_unparsed_spillover_path():
    h = build_reference_handler()
    r1 = h.handle("large pepperoni no onions blah")   # 'blah' unparsed, item otherwise complete
    assert r1.status == "clarify"
    assert h.pending is not None
    assert h.pending.items == [OrderItem(1, "large", "pepperoni", [], ["onions"])]
    r2 = h.handle("also a small cheese")
    assert r2.status == "confirm"
    assert OrderItem(1, "large", "pepperoni", [], ["onions"]) in r2.intent.items
    assert OrderItem(1, "small", "cheese", []) in r2.intent.items

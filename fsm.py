"""
Turn handler: transcript -> Intent -> validation -> authorization -> read-back
-> (caller says yes) -> commit.

Depends only on the Protocols in intent.py. State held between turns:

  pending  - the last Intent that was NOT accepted (incomplete, or had unparsed
             spans, or the caller rejected the read-back). It is merged into the
             next utterance instead of being discarded, so a caller pausing
             mid-sentence ("large" ... "actually medium pepperoni") yields one
             order, not two.
  awaiting - a complete, authorized Intent that has been read back and is
             waiting for the caller's yes/no. NOTHING is committed without it:
             every order, however clean, takes this one path.

Both are cleared by reset() (call it at call end).

When a later utterance conflicts with what is pending or awaiting, the precedence rules in
intent.py ("Correction precedence") decide it: an explicit marker ("actually", "make that",
"instead", ...) makes the later statement win; otherwise it depends on the slot, and a
conflicting size/type/quantity opens a new item instead of being guessed away.
"""

from collections import Counter
from typing import List, Optional

from intent import (CartAuthorizer, ConfirmationClassifier, Intent, IntentInterpreter,
                    IntentValidator, OrderItem, OrderSession, ResponseBuilder, Span, TurnResult)


def _item_key(it: OrderItem):
    return (it.quantity, it.size, it.item, tuple(it.toppings), tuple(it.excluded_toppings))


def _drop_repeats_of_pending(pending_items: List[OrderItem], items: List[OrderItem]) -> List[OrderItem]:
    """
    interpret() always starts from a deep copy of pending.items (items[:len(pending_items)])
    and then either MUTATES those carried-forward items in place (filling a missing size,
    applying a correction -- the normal case) or APPENDS brand new ones via new_item() when it
    sees genuinely new content. Only the appended tail can ever contain an accidental repeat:
    a caller asked to clarify who LITERALLY RESTATES an already-held item produces a new_item()
    duplicate of it, since the parser has no way to tell "repeat" from "a genuine second
    identical pizza" apart. Drop tail entries that exactly duplicate a carried-forward item,
    up to however many pending had of that exact value -- never touch the carried-forward
    prefix itself, so an in-place mutation (a filled-in field, a correction) is never affected.
    A caller who really wants a second identical pizza should say "two", which sets quantity
    on one item rather than producing two separate ones.
    """
    if not pending_items:
        return items
    n_carried = len(pending_items)
    carried, new_tail = items[:n_carried], items[n_carried:]
    carried_counts = Counter(_item_key(it) for it in carried)
    seen: Counter = Counter()
    kept_tail = []
    for it in new_tail:
        key = _item_key(it)
        seen[key] += 1
        if seen[key] > carried_counts[key]:
            kept_tail.append(it)
    return carried + kept_tail


class OrderTurnHandler:
    def __init__(self, interpreter: IntentInterpreter, validator: IntentValidator,
                 authorizer: CartAuthorizer, session: OrderSession, responder: ResponseBuilder,
                 confirmer: ConfirmationClassifier):
        self.interpreter = interpreter
        self.validator = validator
        self.authorizer = authorizer
        self.session = session
        self.responder = responder
        self.confirmer = confirmer
        self.pending: Optional[Intent] = None
        self.awaiting: Optional[Intent] = None
        self.last_intent: Optional[Intent] = None
        self.unparsed_log: List[Span] = []
        self.connector_log: List[Span] = []
        self.filler_log: List[Span] = []
        self.closing_log: List[Span] = []
        # True from the moment any turn in the CURRENT (uncommitted) order had unparsed
        # words, until that order commits or the call resets. A caller can say a pizza name
        # the system never manages to attach to any item (STT drops it, or it just doesn't
        # parse) -- read_back() must surface that instead of reading back a possibly-
        # incomplete order as if it were confirmed complete. Cleared only on commit/reset, not
        # on "no": rejecting the read-back doesn't resolve the missing part.
        self.has_unresolved_spans: bool = False

    def handle(self, transcript: str) -> TurnResult:
        if self.awaiting is not None:
            held, self.awaiting = self.awaiting, None
            self.last_intent = held
            answer = self.confirmer.classify(transcript)
            if answer == "yes":
                return self._commit(held)
            self.pending = held
            if answer == "no":
                return TurnResult("clarify", self.responder.rejected(held), held)
            # Anything else is more input (a correction or addition) on top of the held order.

        intent = self.interpreter.interpret(transcript, self.pending)
        if self.pending is not None:
            intent.items = _drop_repeats_of_pending(self.pending.items, intent.items)
        self.last_intent = intent
        self.unparsed_log.extend(intent.unparsed)
        self.connector_log.extend(intent.connectors)
        self.filler_log.extend(intent.fillers)
        self.closing_log.extend(intent.closings)
        if intent.unparsed:
            self.has_unresolved_spans = True
        validation = self.validator.validate(intent)

        if not validation.ok:
            if {i.kind for i in validation.issues} == {"empty"}:
                return TurnResult("no_input", self.responder.no_input(), intent)
            # Hold whatever was parsed, complete or not: a caller who pauses mid-order can
            # state one COMPLETE item and have the rest lost to a VAD split or trail off into
            # unparsed noise ("and let medium cheese" -> a complete item, plus unparsed "and
            # let"). Dropping pending here previously discarded that complete item outright:
            # the next utterance (a different item, not a repeat) was then scored as a whole
            # new order instead of a continuation. Repeats of an item already in pending are
            # deduplicated above, not here, so holding on unparsed-only issues no longer risks
            # doubling a literal restatement (see _drop_repeats_of_pending).
            self.pending = intent if intent.items else None
            return TurnResult("clarify", self.responder.clarify(intent, validation), intent)

        self.pending = None
        decision = self.authorizer.authorize(intent)  # early check: don't read back a denied order
        if not decision.allowed:
            return TurnResult("denied", self.responder.denied(intent, decision), intent)
        self.awaiting = intent
        return TurnResult("confirm", self.responder.read_back(intent, self.has_unresolved_spans), intent)

    def _commit(self, intent: Intent) -> TurnResult:
        decision = self.authorizer.authorize(intent)  # authoritative check, right before the mutation
        if not decision.allowed:
            return TurnResult("denied", self.responder.denied(intent, decision), intent)
        self.session.commit(intent)
        self.has_unresolved_spans = False
        return TurnResult("committed", self.responder.committed(intent), intent)

    def reset(self) -> None:
        self.pending = None
        self.awaiting = None
        self.last_intent = None
        self.unparsed_log = []
        self.connector_log = []
        self.filler_log = []
        self.closing_log = []
        self.has_unresolved_spans = False

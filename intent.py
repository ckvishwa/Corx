"""
Corx <-> order-logic boundary: data types and Protocols only.

Corx never imports Lakewood. Lakewood (or any other backend) supplies
objects satisfying these Protocols, e.g.

    IntentInterpreter  -> wraps interpreter.propose(text, session)
    CartAuthorizer     -> wraps authorize_cart_mutation(proposal)
    OrderSession       -> wraps session.commit(proposal)

Correction precedence (what wins when the caller says two things about the same slot):
  1. An explicit correction marker - "actually", "make that", "make it", "instead", "wait",
     "no wait", "sorry", "I mean" - makes the LATER statement win. This holds for size,
     quantity, pizza type, and toppings/exclusions, inside one utterance or across turns
     ("large" ... "actually medium pepperoni" is one medium pepperoni, not two orders).
  2. With no marker, by slot:
       * toppings/exclusions: inside one utterance an exclusion wins ("with ham, without ham"
         is almost always a self-correction toward less); across turns the later turn's
         statement about that topping replaces the earlier turn's.
       * quantity: an explicit number replaces a quantity that was only IMPLIED (from a
         singular noun or bare pizza type), never one the caller stated.
       * size, pizza type, stated quantity: NOT overridden. A conflicting later statement opens
         a NEW item, so the caller is asked rather than guessed at ("large" then "one medium
         pepperoni" leaves the large incomplete and adds a medium pepperoni).
  3. Every path ends in a read-back; nothing commits without the caller's "yes".

Hard rules every implementation must honour:
  * A token span that maps to no known entity goes in Intent.unparsed. It is
    never dropped, it blocks commit, and it forces a clarification
    (fsm.OrderTurnHandler). It is logged, but NEVER spoken back to the caller:
    ResponseBuilder asks only for the missing or unclear slot.
  * A field the caller did not say stays None. Nothing is defaulted.
"""

from dataclasses import dataclass, field
from typing import List, Optional, Protocol, runtime_checkable


@dataclass
class OrderItem:
    quantity: Optional[int] = None
    size: Optional[str] = None
    item: Optional[str] = None          # pizza type, e.g. "pepperoni"; None if not said
    toppings: List[str] = field(default_factory=list)            # requested: "extra onions", "mushrooms"
    excluded_toppings: List[str] = field(default_factory=list)   # refused: "no onions" -> ["onions"]
    # Parser bookkeeping, not part of the order's identity (excluded from ==).
    plural: bool = field(default=False, compare=False)            # caller said "pizzas"
    quantity_implied: bool = field(default=False, compare=False)  # 1 inferred from a singular noun

    def is_empty(self) -> bool:
        return (self.quantity is None and self.size is None and self.item is None
                and not self.toppings and not self.excluded_toppings)


@dataclass(frozen=True)
class Span:
    """Tokens [start, end) of the utterance that were not mapped to any entity."""
    text: str
    start: int
    end: int


@dataclass
class Intent:
    """Structured reading of the order so far (pending context already merged in)."""
    transcript: str
    items: List[OrderItem] = field(default_factory=list)
    unparsed: List[Span] = field(default_factory=list)      # unmapped tokens; block commit, never spoken back
    connectors: List[Span] = field(default_factory=list)    # recognized joiners ("and", "with", "of"...); recorded, not dropped
    fillers: List[Span] = field(default_factory=list)       # "um", "uh", "you know", "like": recorded, never block
    closings: List[Span] = field(default_factory=list)      # "thanks", "thank you": recorded, never block


@dataclass(frozen=True)
class Issue:
    kind: str                            # "unparsed" | "missing_field" | "empty"
    item_index: Optional[int] = None
    field: Optional[str] = None
    detail: str = ""


@dataclass
class ValidationResult:
    issues: List[Issue] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.issues


@dataclass(frozen=True)
class AuthDecision:
    allowed: bool
    reason: str = ""


@dataclass
class TurnResult:
    status: str                          # "confirm" | "committed" | "clarify" | "denied" | "no_input"
    segments: List[str]                  # spoken in order; segments[0] is the short acknowledgement
    intent: Intent

    @property
    def response(self) -> str:
        return " ".join(self.segments)


@runtime_checkable
class IntentInterpreter(Protocol):
    def interpret(self, transcript: str, pending: Optional[Intent]) -> Intent:
        """
        Parse one utterance. `pending` is the previous, uncommitted Intent
        (held because it was incomplete); the result must be the MERGED
        intent, with `unparsed` covering only this utterance's tokens.
        """
        ...


@runtime_checkable
class IntentValidator(Protocol):
    def validate(self, intent: Intent) -> ValidationResult: ...


@runtime_checkable
class CartAuthorizer(Protocol):
    def authorize(self, intent: Intent) -> AuthDecision: ...


@runtime_checkable
class OrderSession(Protocol):
    def commit(self, intent: Intent) -> None: ...


@runtime_checkable
class ConfirmationClassifier(Protocol):
    def classify(self, transcript: str) -> str:
        """Answer to a read-back: "yes", "no", or "other" (anything else, incl. corrections)."""
        ...


@runtime_checkable
class ResponseBuilder(Protocol):
    """
    Every method returns spoken SEGMENTS. The first must be a short
    acknowledgement (a few words) so TTS can start immediately; the caller
    streams each segment to TTS independently, so time-to-first-audio does not
    grow with the length of the detail that follows.
    """

    def clarify(self, intent: Intent, validation: ValidationResult) -> List[str]: ...
    # has_unresolved_spans: True when some part of the conversation that built this order had
    # words that never parsed into any item (a name the caller said but the system never
    # attached to a pizza). The read-back must say so and ask whether that's everything --
    # never silently commit a possibly-incomplete order as if it were confirmed complete.
    def read_back(self, intent: Intent, has_unresolved_spans: bool = False) -> List[str]: ...
    def rejected(self, intent: Intent) -> List[str]: ...
    def committed(self, intent: Intent) -> List[str]: ...
    def denied(self, intent: Intent, decision: AuthDecision) -> List[str]: ...
    def no_input(self) -> List[str]: ...

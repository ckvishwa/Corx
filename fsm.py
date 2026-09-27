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

from typing import List, Optional

from intent import (CartAuthorizer, ConfirmationClassifier, Intent, IntentInterpreter,
                    IntentValidator, OrderSession, ResponseBuilder, Span, TurnResult)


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
        self.last_intent = intent
        self.unparsed_log.extend(intent.unparsed)
        self.connector_log.extend(intent.connectors)
        self.filler_log.extend(intent.fillers)
        self.closing_log.extend(intent.closings)
        validation = self.validator.validate(intent)

        if not validation.ok:
            if {i.kind for i in validation.issues} == {"empty"}:
                return TurnResult("no_input", self.responder.no_input(), intent)
            # Hold the parsed items only when a slot is missing (the caller answers just that
            # slot). If the only problem is unparsed words the caller is asked to repeat the
            # order, so keeping the items would double them when it is repeated.
            has_missing = any(i.kind == "missing_field" for i in validation.issues)
            self.pending = intent if has_missing else None
            return TurnResult("clarify", self.responder.clarify(intent, validation), intent)

        self.pending = None
        decision = self.authorizer.authorize(intent)  # early check: don't read back a denied order
        if not decision.allowed:
            return TurnResult("denied", self.responder.denied(intent, decision), intent)
        self.awaiting = intent
        return TurnResult("confirm", self.responder.read_back(intent), intent)

    def _commit(self, intent: Intent) -> TurnResult:
        decision = self.authorizer.authorize(intent)  # authoritative check, right before the mutation
        if not decision.allowed:
            return TurnResult("denied", self.responder.denied(intent, decision), intent)
        self.session.commit(intent)
        return TurnResult("committed", self.responder.committed(intent), intent)

    def reset(self) -> None:
        self.pending = None
        self.awaiting = None
        self.last_intent = None
        self.unparsed_log = []
        self.connector_log = []
        self.filler_log = []
        self.closing_log = []

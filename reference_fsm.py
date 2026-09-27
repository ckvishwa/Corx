"""
REFERENCE IMPLEMENTATIONS - FOR TESTING ONLY. Not the production order logic;
Lakewood's interpreter/authorizer replace these behind the Protocols in intent.py.

Deliberately conservative: anything it cannot map is surfaced as unparsed, and
missing fields are asked for, never guessed. Correction precedence is documented
in intent.py ("Correction precedence").
"""

import copy
import re
from typing import List, Optional, Set, Tuple

from fsm import OrderTurnHandler
from intent import AuthDecision, Intent, Issue, OrderItem, Span, ValidationResult

SIZES = {"small", "medium", "large"}
ITEM_TYPES = {"pepperoni", "cheese", "sausage", "supreme", "veggie", "hawaiian"}
TOPPING_ONLY = {"mushroom", "mushrooms", "onion", "onions", "peppers", "pineapple",
                "ham", "olives", "sauce"}
# Compound pizzas name a whole pizza and can never be a topping; the others can be either.
COMPOUND_TYPES = {"supreme", "veggie", "hawaiian"}
TOPPING_TYPES = ITEM_TYPES - COMPOUND_TYPES
TOPPINGS = TOPPING_ONLY | TOPPING_TYPES
# Stated quantity of one: "a"/"an", the bare singular noun "pizza", or a bare singular
# pizza type ("large pepperoni"). "a couple" is 2. NOT a count: plural "pizzas", or nothing countable.
NUMBERS = {"a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
           "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10}
# Non-content words that are simply consumed. ("just" as in "wait, just one".)
GLUE = {"i", "i'd", "i'll", "i'm", "gonna", "like", "want", "can", "could", "would", "get", "have", "take",
        "please", "the", "just"}
# ("to" is deliberately NOT glue: "going to get" is fine but "to" is also how STT mishears "two".)
# "no cheese", "without onions", "hold the onions": the topping that follows is EXCLUDED, not requested.
# A cue with no topping after it ("no wait") is not a negation and stays unparsed.
NEGATION_CUES = {"no", "without", "minus", "hold", "skip"}
# Determiners allowed between a negation cue and its topping ("without ANY onions", "hold THE onions").
CUE_DETERMINERS = {"the", "any"}
PIZZA_NOUNS = {"pizza", "pizzas"}
# Joiners recognized between entities. Recorded in Intent.connectors, never dropped or unparsed.
# Only when next to a known entity: an isolated one is unparsed like any stray word.
# "add" behaves like "with" ("add onions" == "with onions"). "or" is NOT here: it is only accepted
# inside a negation list ("no onions or mushrooms"), see _negation_target.
CONNECTORS = {"of", "and", "with", "on", "plus", "also", "add"}
LIST_JOINERS = {"and", "plus", "also"}   # start a new item/topping; "of"/"on" change nothing
TOPPING_INTRODUCERS = {"with", "add"}
# Recorded-but-ignored speech, same idea as connectors but valid ANYWHERE (they carry no order
# content): disfluencies, and closing pleasantries. Recorded in Intent.fillers / Intent.closings.
FILLER_WORDS = {"um", "umm", "uh", "uhh", "ah", "ahh", "er", "erm", "hmm", "mm", "mmm"}
CLOSING_WORDS = {"thanks"}
LIKE_IS_VERB_AFTER = {"i", "i'd", "id", "i'll", "we'd", "you'd", "would"}   # "I'd like ..." vs "medium, like, cheese"
# Explicit correction markers: the statement that follows replaces the earlier one.
CORRECTION_WORDS = {"actually", "wait", "sorry"}
CORRECTION_PAIRS = {("no", "wait"), ("i", "mean"), ("make", "that"), ("make", "it")}
STRUCTURAL = CORRECTION_WORDS | {"instead"}
MODIFIERS = {"extra", "green"}
ENTITIES = SIZES | ITEM_TYPES | TOPPINGS | set(NUMBERS) | PIZZA_NOUNS | MODIFIERS
KNOWN = (ENTITIES | GLUE | CONNECTORS | STRUCTURAL | NEGATION_CUES | FILLER_WORDS | CLOSING_WORDS)


def tokenize(text: str) -> List[str]:
    return re.findall(r"\[unk\]|[a-z0-9']+", text.lower())


def split_recorded(tokens: List[str]) -> Tuple[List[str], List[int], List[int], List[int]]:
    """
    Take fillers and closing remarks out of the token stream so they are transparent to parsing
    ("and um one large" still starts a new item). Returns (kept tokens, their original positions,
    filler positions, closing positions); nothing is discarded, the positions are recorded.
    """
    kept: List[str] = []
    origin: List[int] = []
    fillers: List[int] = []
    closings: List[int] = []
    i, n = 0, len(tokens)
    while i < n:
        t, nxt = tokens[i], tokens[i + 1] if i + 1 < n else None
        if t in FILLER_WORDS:
            fillers.append(i)
        elif t == "you" and nxt == "know":
            fillers.extend([i, i + 1])
            i += 1
        elif t == "like" and not (kept and kept[-1] in LIKE_IS_VERB_AFTER):
            fillers.append(i)
        elif t in CLOSING_WORDS:
            closings.append(i)
        elif t == "thank" and nxt == "you":
            closings.extend([i, i + 1])
            i += 1
        else:
            kept.append(t)
            origin.append(i)
        i += 1
    return kept, origin, fillers, closings


def _quantity(tok: str) -> Optional[int]:
    if tok in NUMBERS:
        return NUMBERS[tok]
    return int(tok) if tok.isdigit() else None


def _is_entity(tok: str) -> bool:
    return tok in ENTITIES or tok.isdigit()


def _connector_ok(toks: List[str], i: int) -> bool:
    """A connector counts only if the nearest non-connector token on at least one side is an entity."""
    left, right = i - 1, i + 1
    while left >= 0 and toks[left] in CONNECTORS:
        left -= 1
    while right < len(toks) and toks[right] in CONNECTORS:
        right += 1
    return (left >= 0 and _is_entity(toks[left])) or (right < len(toks) and _is_entity(toks[right]))


def _topping_key(name: str) -> str:
    """Comparison key for 'the same topping': ignores 'extra', case, and a plural s."""
    words = [w for w in name.lower().split() if w != "extra"]
    return " ".join(words).rstrip("s")


def _negation_target(toks: List[str], i: int) -> bool:
    """
    True if a topping follows position i (skipping 'the'/'any', then optional 'extra'/'green').
    Used for a negation cue, and for the "or" in "no onions or mushrooms" (negation distributes
    over "or": neither is wanted). Anywhere else "or" stays unparsed, since "pepperoni or cheese"
    or "with onions or mushrooms" is a real ambiguity.
    """
    j = i + 1
    while j < len(toks) and toks[j] in CUE_DETERMINERS:
        j += 1
    if j < len(toks) and toks[j] == "extra":
        j += 1
    if j < len(toks) and toks[j] == "green":
        return j + 1 < len(toks) and toks[j + 1] == "peppers"
    return j < len(toks) and toks[j] in TOPPINGS


class RuleBasedInterpreter:
    def interpret(self, transcript: str, pending: Optional[Intent] = None) -> Intent:
        all_toks = tokenize(transcript)
        toks, origin, filler_at, closing_at = split_recorded(all_toks)
        n = len(toks)
        items: List[OrderItem] = copy.deepcopy(pending.items) if pending else []
        held_count = len(items)
        cur: Optional[OrderItem] = items[-1] if items else None
        carry = cur is not None      # cur is a held item from the previous turn
        mode = "item"                # "topping" after "with"/"add"
        after_and = False
        after_also = False           # "also" adds another pizza: a bare type word after it starts a new item
        # "instead" after a statement means that statement replaces the earlier one
        correcting = revising = "instead" in toks
        negating = False             # after "no"/"without"/...: toppings are exclusions
        neg_fresh = False            # a list slot is open: right after the cue or after "and"/"or"
        unknown: List[int] = []
        joined: List[int] = []
        singular: Set[int] = set()   # id() of items given the singular noun "pizza" in this utterance
        said_yes: dict = {}          # id(item) -> topping keys requested in THIS utterance
        said_no: dict = {}           # id(item) -> topping keys excluded in THIS utterance
        each: Optional[Tuple[int, int]] = None   # ("two each"): (count, token index)

        def new_item() -> OrderItem:
            nonlocal cur, carry
            cur = OrderItem()
            items.append(cur)
            carry = False
            return cur

        def add_topping(name: str) -> None:
            target = cur if cur is not None else new_item()
            key = _topping_key(name)
            nonlocal neg_fresh
            neg_fresh = False
            if negating:
                target.excluded_toppings.append(name)
                said_no.setdefault(id(target), set()).add(key)
                if revising:   # "with ham, actually without ham": the later statement replaces the earlier
                    said_yes.get(id(target), set()).discard(key)
                    target.toppings = [x for x in target.toppings if _topping_key(x) != key]
            else:
                target.toppings.append(name)
                said_yes.setdefault(id(target), set()).add(key)
                if revising:
                    said_no.get(id(target), set()).discard(key)
                    target.excluded_toppings = [x for x in target.excluded_toppings if _topping_key(x) != key]

        def set_quantity(item: OrderItem, q: int) -> None:
            item.quantity, item.quantity_implied = q, False

        i = 0
        while i < n:
            t = toks[i]
            nxt = toks[i + 1] if i + 1 < n else None
            was_and, after_and = after_and, False
            was_also, after_also = after_also, False
            q = _quantity(t)
            span = 1

            # Correction markers are transparent to list joining ("and actually medium ...").
            if t in CORRECTION_WORDS or (t, nxt) in CORRECTION_PAIRS:
                correcting, negating, revising = True, False, True
                after_and, after_also = was_and, was_also
                i += 1 if t in CORRECTION_WORDS else 2
                continue

            # "a large one" / "large one": "one" is a pronoun for the pizza already being discussed.
            ref = None
            if t in ("a", "an") and i + 2 < n and toks[i + 1] in SIZES and toks[i + 2] == "one":
                ref = (i, i + 3, toks[i + 1], True)
            elif t in SIZES and nxt == "one":
                ref = (i, i + 2, t, False)
            if ref is not None:
                start, end, size, article = ref
                replaced = end < n and toks[end] == "instead"
                if cur is None:
                    item = new_item()
                    item.size = size
                    if article:
                        set_quantity(item, 1)
                    singular.add(id(item))          # "one" stands in for the singular noun
                elif cur.size is None or correcting or replaced:
                    cur.size = size
                else:
                    unknown.extend(range(start, end))   # "a small one" after a sized pizza: another pizza or a resize?
                mode, negating, correcting = "item", False, False
                carry = False
                i = end
                continue

            # "two each": that count for every pizza listed in this utterance
            if q is not None and t not in ("a", "an") and nxt == "each":
                each = (q, i)
                carry = False
                i += 2
                continue

            # "a couple (of)" is a stated quantity of two
            if t in ("a", "an") and nxt == "couple":
                q, span = 2, 2

            if t in CONNECTORS:
                if not _connector_ok(toks, i):
                    unknown.append(i)
                else:
                    joined.append(i)
                    if t in LIST_JOINERS:
                        after_and, correcting, revising = True, False, False
                        neg_fresh = True
                        if t == "also":   # unlike "and"/"plus" it cannot continue a topping list
                            after_also, mode, negating = True, "item", False
                    elif t in TOPPING_INTRODUCERS:
                        mode, correcting, negating = "topping", False, False
            elif t == "instead":
                pass
            elif t in NEGATION_CUES and _negation_target(toks, i):
                negating, neg_fresh = True, True
                while i + 1 < n and toks[i + 1] in CUE_DETERMINERS:
                    i += 1
            elif t == "or" and negating and _negation_target(toks, i):
                joined.append(i)
                neg_fresh = True
            elif q is not None:
                # A number directly before a size/type/number opens a new item ("one medium ...");
                # a standalone number answers for the held item ("large" ... "one").
                j = i + span
                while j < n and toks[j] == "of":
                    j += 1
                opens_item = j < n and (toks[j] in SIZES or toks[j] in ITEM_TYPES or _quantity(toks[j]) is not None)
                if correcting and cur is not None:
                    set_quantity(cur, q)
                elif (cur is not None and (cur.quantity is None or (carry and cur.quantity_implied))
                      and mode != "topping" and not was_and and not opens_item
                      and (carry or not (cur.item or cur.toppings))):
                    set_quantity(cur, q)
                else:
                    set_quantity(new_item(), q)
                mode, negating = "item", False
            elif t in SIZES:
                if correcting and cur is not None and cur.size is not None:
                    cur.size = t
                elif (cur is not None and cur.size is None and mode != "topping"
                      and not (was_and and not cur.is_empty())):
                    if carry or not (cur.item or cur.toppings):
                        cur.size = t
                    else:
                        unknown.append(i)   # "cheese pizza medium pepperoni": this pizza's size or the next one's?
                else:
                    new_item().size = t
                mode, negating = "item", False
            elif t in ITEM_TYPES:
                topping_capable = t in TOPPING_TYPES
                if topping_capable and negating and not neg_fresh:
                    # "no cheese sausage ...": no "and"/"or" between them, so not a continuation of the list
                    negating, mode = False, "item"
                if topping_capable and (negating or mode == "topping"):
                    add_topping(t)
                elif not topping_capable and cur is not None and cur.item is not None and not correcting:
                    # supreme/veggie/hawaiian can never be a topping, so it names another pizza
                    new_item().item = t
                    mode, negating = "item", False
                elif was_also and cur is not None and cur.item is not None:
                    new_item().item = t
                elif correcting and cur is not None and cur.item is not None:
                    cur.item = t
                elif cur is None:
                    new_item().item = t
                elif cur.item is None:
                    cur.item = t
                else:
                    unknown.append(i)  # second pizza type, no new quantity/size: pizza or topping?
            elif t in TOPPING_ONLY:
                add_topping(t)
            elif t == "extra" and nxt in TOPPINGS:
                add_topping(f"extra {nxt}")
                i += 1
            elif t == "green" and nxt == "peppers":
                add_topping("green peppers")
                i += 1
            elif t in PIZZA_NOUNS:
                target = cur if cur is not None else new_item()
                if t == "pizzas":
                    target.plural = True
                else:
                    singular.add(id(target))
                negating = False
            elif t in GLUE:
                pass
            else:
                unknown.append(i)

            if t not in STRUCTURAL and t not in GLUE and t not in CONNECTORS:
                carry = False
            i += span

        if each is not None:
            count, at = each
            targets = items[held_count:] or items[-1:]
            clash = [it for it in targets if it.quantity is not None and not it.quantity_implied
                     and it.quantity != count]
            if not targets or clash:
                unknown.extend([at, at + 1])       # "one large ... and two small ..., one each": contradictory
            else:
                for it in targets:
                    set_quantity(it, count)

        for it in items:
            asked, refused = said_yes.get(id(it), set()), said_no.get(id(it), set())
            # See intent.py "Correction precedence" for why these rules are what they are.
            it.excluded_toppings = [x for x in it.excluded_toppings
                                    if not (_topping_key(x) in asked and _topping_key(x) not in refused)]
            it.excluded_toppings = list(dict.fromkeys(it.excluded_toppings))
            barred = {_topping_key(x) for x in it.excluded_toppings}
            it.toppings = [x for x in it.toppings if _topping_key(x) not in barred]
            # Singular noun with no count = one. Plural, or nothing countable, stays None and is asked for.
            if it.quantity is None and not it.plural and (it.item is not None or id(it) in singular):
                it.quantity, it.quantity_implied = 1, True

        return Intent(transcript=transcript, items=items,
                      unparsed=_spans(all_toks, [origin[k] for k in unknown]),
                      connectors=_spans(all_toks, [origin[k] for k in joined]),
                      fillers=_spans(all_toks, filler_at), closings=_spans(all_toks, closing_at))


def _spans(toks: List[str], indices: List[int]) -> List[Span]:
    spans: List[Span] = []
    for idx in sorted(set(indices)):
        if spans and spans[-1].end == idx:
            last = spans[-1]
            spans[-1] = Span(f"{last.text} {toks[idx]}", last.start, idx + 1)
        else:
            spans.append(Span(toks[idx], idx, idx + 1))
    return spans


class RequiredFieldsValidator:
    """Complete = every item has a size, a pizza type or toppings, and (by default) a quantity."""

    def __init__(self, require_quantity: bool = True):
        self.require_quantity = require_quantity

    def validate(self, intent: Intent) -> ValidationResult:
        issues = [Issue("unparsed", detail=s.text) for s in intent.unparsed]
        if not intent.items and not intent.unparsed:
            issues.append(Issue("empty"))
        for n, it in enumerate(intent.items):
            if it.size is None:
                issues.append(Issue("missing_field", n, "size"))
            if it.item is None and not it.toppings:
                issues.append(Issue("missing_field", n, "item"))
            if self.require_quantity and it.quantity is None:
                issues.append(Issue("missing_field", n, "quantity"))
        return ValidationResult(issues)


class SimpleAuthorizer:
    def __init__(self, max_quantity: int = 10):
        self.max_quantity = max_quantity

    def authorize(self, intent: Intent) -> AuthDecision:
        for it in intent.items:
            if it.quantity is not None and not 1 <= it.quantity <= self.max_quantity:
                return AuthDecision(False, f"quantity {it.quantity} is outside 1-{self.max_quantity}")
        return AuthDecision(True)


class InMemorySession:
    def __init__(self) -> None:
        self.committed: List[OrderItem] = []

    def commit(self, intent: Intent) -> None:
        self.committed.extend(copy.deepcopy(intent.items))


def _phrase(it: OrderItem, size: bool = True, plural: Optional[bool] = None) -> str:
    plural = (it.quantity is not None and it.quantity > 1) if plural is None else plural
    return " ".join(p for p in [it.size if size else None, it.item, "pizzas" if plural else "pizza"] if p)


def describe(it: OrderItem) -> str:
    """Read-back wording. Exclusions are spoken explicitly so a mis-parse is audible to the caller."""
    text = " ".join(p for p in [str(it.quantity) if it.quantity is not None else None, _phrase(it)] if p)
    if it.toppings:
        text += f" with {_join(it.toppings)}"
    if it.excluded_toppings:
        text += ", " + _join([f"no {x}" for x in it.excluded_toppings])
    return text


def _join(parts: List[str]) -> str:
    return parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]


class TemplateResponder:
    """First segment is always a short acknowledgement so TTS can start at once."""

    def clarify(self, intent: Intent, validation: ValidationResult) -> List[str]:
        # Never repeats unparsed words back to the caller; asks only for the missing slot.
        heard_something_odd = any(i.kind == "unparsed" for i in validation.issues)
        # OrderTurnHandler now holds intent.items as pending whenever there's at least one
        # (see fsm.py) -- so if items are non-empty here, don't invite a full repeat ("say
        # your order again"): the caller restating what's already held would just be a no-op
        # (deduplicated) or, worse, read as "that's everything" when it wasn't. Ask what's
        # missing/additional instead. Only fall back to "say it again" when NOTHING usable was
        # parsed, since there is nothing held for the caller to build on.
        question = ("Is there anything else, or is that the whole order?" if intent.items
                   else "I didn't catch part of that. Could you say your order again?")
        for issue in validation.issues:
            if issue.kind != "missing_field":
                continue
            it = intent.items[issue.item_index]
            if issue.field == "size":
                question = f"What size would you like for the {_phrase(it, size=False)}?"
            elif issue.field == "item":
                question = (f"What kind of pizza would you like for the {it.size} one?" if it.size
                            else "What kind of pizza would you like?")
            else:
                question = f"How many {_phrase(it, plural=True)} would you like?"
            break  # one question at a time
        return ["Sorry." if heard_something_odd else "Okay.", question]

    def read_back(self, intent: Intent, has_unresolved_spans: bool = False) -> List[str]:
        # Item count is always stated first: a missing item is easiest to hear as a wrong
        # count ("that's 2 pizzas" makes a silently-dropped 3rd item audible even if its
        # description is never spoken). When some part of this order's conversation had
        # words that never attached to any item, say so explicitly and ask about
        # completeness, not just accuracy -- never silently treat "yes" as covering a gap
        # the caller was never told about. The item type is never invented to fill it.
        n = len(intent.items)
        count = f"{n} pizza" if n == 1 else f"{n} pizzas"
        body = f"That's {count}: " + _join([describe(it) for it in intent.items]) + "."
        if has_unresolved_spans:
            return ["Got it.", body + " I may have missed part of your order. Is that everything?"]
        return ["Got it.", body + " Is that right?"]

    def rejected(self, intent: Intent) -> List[str]:
        return ["Okay.", "What should I change?"]

    def committed(self, intent: Intent) -> List[str]:
        return ["Great.", "That's added. Anything else?"]

    def denied(self, intent: Intent, decision: AuthDecision) -> List[str]:
        return ["Sorry.", f"I can't add that: {decision.reason}. Could you change it?"]

    def no_input(self) -> List[str]:
        return ["Sorry.", "Could you say that again?"]


YES_WORDS = {"yes", "yeah", "yep", "yup", "correct", "right", "sure", "ok", "okay", "perfect",
             "exactly", "absolutely"}
NO_WORDS = {"no", "nope", "nah", "not", "wrong"}
POLITE_WORDS = {"please", "thanks", "thank", "you", "that's", "thats", "that", "is", "it", "it's"}


class RuleBasedConfirmation:
    """Only a bare yes/no counts; anything with other content is "other" and is parsed as an order."""

    def classify(self, transcript: str) -> str:
        toks = split_recorded(tokenize(transcript))[0]     # "um, yes" is still a yes
        if toks and any(t in YES_WORDS for t in toks) and all(t in YES_WORDS | POLITE_WORDS for t in toks):
            return "yes"
        if toks and any(t in NO_WORDS for t in toks) and all(t in NO_WORDS | POLITE_WORDS | {"right", "correct"}
                                                             for t in toks):
            return "no"
        return "other"


def build_reference_handler(require_quantity: bool = True) -> OrderTurnHandler:
    return OrderTurnHandler(RuleBasedInterpreter(), RequiredFieldsValidator(require_quantity),
                            SimpleAuthorizer(), InMemorySession(), TemplateResponder(),
                            RuleBasedConfirmation())

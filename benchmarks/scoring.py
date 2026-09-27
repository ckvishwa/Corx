"""Scoring: word error rate and item-level order recovery."""

import re
from typing import Dict, List, Optional, Tuple


NUMBER_WORDS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
                "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen",
                "nineteen", "twenty"]


def normalize(text: str) -> List[str]:
    """
    Lowercase, drop punctuation (keeping apostrophes and [unk]), split on whitespace, and spell out
    the digits 0-20 so an engine that writes "2" and one that writes "two" are scored the same.
    """
    text = text.lower().replace("[unk]", " unktoken ")
    text = re.sub(r"[^a-z0-9'\s]", " ", text)
    out = []
    for t in text.split():
        if t == "unktoken":
            out.append("[unk]")
        elif t.isdigit() and int(t) < len(NUMBER_WORDS):
            out.append(NUMBER_WORDS[int(t)])
        else:
            out.append(t)
    return out


def word_errors(ref: List[str], hyp: List[str]) -> int:
    """Levenshtein distance over words (substitutions + deletions + insertions)."""
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        cur = [i]
        for j, h in enumerate(hyp, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r != h)))
        prev = cur
    return prev[-1]


def wer(reference: str, hypothesis: str) -> Tuple[int, int, float]:
    """Returns (errors, reference_word_count, wer)."""
    ref, hyp = normalize(reference), normalize(hypothesis)
    errors = word_errors(ref, hyp)
    return errors, len(ref), (errors / len(ref) if ref else 0.0)


def _item_score(e: dict, p: dict) -> int:
    """How many of expected item e's stated fields parsed item p got right (used only to pair them up)."""
    s = sum(1 for f in ("quantity", "size", "item") if e.get(f) is not None and e[f] == p.get(f))
    return s + len(set(e.get("toppings", [])) & set(p.get("toppings", [])))


def item_recovery(expected_items: List[dict], parsed_items: List[dict],
                  unparsed: List[str]) -> Dict:
    """
    Item-level association. Each expected item is paired with the parsed item
    that matches it best (greedy, one-to-one); a field only counts as recovered
    if it sits on the paired item, so "medium" alone cannot satisfy "medium
    pepperoni", and a size cannot be borrowed from a different item.

    Toppings and excluded_toppings ("no onions") are scored the same way, so a topping
    that should have been excluded counts as both a missing exclusion and an extra topping.
    Also counts what should NOT be there: extra parsed items, extra or invented
    field values (e.g. a quantity the caller never said), and unparsed spans.
    all_recovered requires zero errors of any kind.
    """
    pairs = sorted(((_item_score(e, p), ei, pi) for ei, e in enumerate(expected_items)
                    for pi, p in enumerate(parsed_items)), key=lambda t: (-t[0], t[1], t[2]))
    paired: Dict[int, int] = {}
    used = set()
    for score, ei, pi in pairs:
        if ei not in paired and pi not in used:
            paired[ei] = pi
            used.add(pi)

    required = found = 0
    errors: List[str] = []
    for ei, e in enumerate(expected_items):
        p = parsed_items[paired[ei]] if ei in paired else {}
        for f in ("quantity", "size", "item"):
            if e.get(f) is not None:
                required += 1
                if p.get(f) == e[f]:
                    found += 1
                else:
                    errors.append(f"item{ei}.{f}: expected {e[f]!r}, got {p.get(f)!r}")
            elif p.get(f) is not None:
                errors.append(f"item{ei}.{f}: invented {p.get(f)!r} (not said)")
        for list_field, label in (("toppings", "topping"), ("excluded_toppings", "excluded")):
            want, got = list(e.get(list_field, [])), list(p.get(list_field, []))
            required += len(want)
            for t in want:
                if t in got:
                    got.remove(t)
                    found += 1
                else:
                    errors.append(f"item{ei}.{label}: missing {t!r}")
            errors.extend(f"item{ei}.{label}: extra {t!r}" for t in got)
    for pi, p in enumerate(parsed_items):
        if pi not in used:
            errors.append(f"extra parsed item {pi}: {p}")
    errors.extend(f"unparsed span: {u!r}" for u in unparsed)
    return {"required": required, "found": found, "errors": errors, "all_recovered": not errors}


def percentile(values: List[float], pct: float) -> Optional[float]:
    if not values:
        return None
    s = sorted(values)
    k = (len(s) - 1) * pct / 100
    lo, hi = int(k), min(int(k) + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)

"""Trace check: every number in a report must come from a tool output. Pure Python, no LLM.

Numbers are matched by kind and written exactly as the tools give them: "26.3%" must equal a
*_pct fact, ".273" an avg/obp/slg/woba fact, "97.3 mph" a velocity fact, and a plain whole number a
count fact. Matching "any number, allowing rounding" let 70 of 97 invented integers pass by
coincidence, which is why the check is this strict.
"""
from __future__ import annotations

import re
from typing import Any

NUMBER = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?|\.\d+)(?![\w.]*\d)")
ORDINAL = re.compile(r"^(st|nd|rd|th)\b")
PERCENT = re.compile(r"^\s?%")
MPH = re.compile(r"^\s?mph", re.IGNORECASE)
RATE_KEYS = {"avg", "obp", "slg", "woba"}
KINDS = ("pct", "rate", "mph", "count", "other")
EXEMPT_COUNTS = {0, 1, 2, 3}             # counts ("0-2"), outs, and "1 of 3" phrasing


def _kind(key: str, value: float | int) -> str:
    if key.endswith("_pct"):
        return "pct"
    if key in RATE_KEYS:
        return "rate"
    if key.endswith("_mph"):
        return "mph"
    return "count" if isinstance(value, int) else "other"


def collect_facts(facts: Any, key: str = "") -> dict[str, set[float]]:
    """Every number inside nested tool outputs, grouped by kind using its field name."""
    found: dict[str, set[float]] = {kind: set() for kind in KINDS}
    if isinstance(facts, bool):
        return found
    if isinstance(facts, (int, float)):
        found[_kind(key, facts)].add(float(facts))
    elif isinstance(facts, dict):
        for child_key, value in facts.items():
            for kind, values in collect_facts(value, str(child_key)).items():
                found[kind] |= values
    elif isinstance(facts, (list, tuple)):
        for value in facts:
            for kind, values in collect_facts(value, key).items():
                found[kind] |= values
    return found


def numbers_in(text: str, ignore_phrases: list[str] = ()) -> list[tuple[str, str]]:
    """(number, kind) for every number written in `text`. Ordinals and ignored phrases are skipped."""
    for phrase in ignore_phrases:
        text = re.sub(re.escape(phrase), " ", text, flags=re.IGNORECASE)
    found = []
    for match in NUMBER.finditer(text):
        token, after = match.group(1), text[match.end():]
        if ORDINAL.match(after):
            continue
        if PERCENT.match(after):
            kind = "pct"
        elif MPH.match(after):
            kind = "mph"
        elif token.startswith(".") or token.startswith("0."):
            kind = "rate"
        elif "." not in token:
            kind = "count"
        else:
            kind = "decimal"
        found.append((token, kind))
    return found


def traces(token: str, kind: str, facts: dict[str, set[float]], exempt: set[float] = frozenset()) -> bool:
    """True if a written number exactly equals a fact of the same kind."""
    value = float(token)
    if kind == "count" and (value in EXEMPT_COUNTS or value in exempt):
        return True
    pools = ("pct", "mph", "other", "rate") if kind == "decimal" else (kind,)
    return any(value in facts[pool] for pool in pools)


def untraced_numbers(text: str, facts: dict[str, set[float]], exempt: set[float] = frozenset(),
                     ignore_phrases: list[str] = ()) -> list[str]:
    """The numbers in `text` that no tool output of the same kind supports."""
    return [token for token, kind in numbers_in(text, ignore_phrases)
            if not traces(token, kind, facts, exempt)]

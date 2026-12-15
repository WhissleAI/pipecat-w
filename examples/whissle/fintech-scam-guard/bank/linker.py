"""Link Arc's entity, number and PII spans to the customer on file.

Arc hears speech, so values arrive as spoken words: "four four one two",
"March fourteenth, nineteen sixty one", "eight hundred ninety nine dollars". This
module normalises them and compares them with ``profile.json``.

A ``Link`` (see CONTRACT.md) carries two views of the same match:

* ``display`` is for the LOCAL page and may contain original values.
* ``llm_outcome(link)`` is the only text meant for the cloud LLM: a value-free phrase
  (no names, digits, dates or merchant names), e.g. "card digits match the card on file".

Decisions taken where the contract is silent (documented here, mirrored in the tests):

* A person name whose first name is the customer's but whose surname differs
  ("Maria Gonzalez") is a ``mismatch`` on ``customer.name``: it claims to be the
  customer and is wrong. A different first name with the customer's surname is just
  an ``unknown`` person (could be family).
* An alias ("Maria", "Ms. Lopez") links as ``verified`` with field
  ``customer.aliases``; only the full name (field ``customer.name``) counts as the
  name factor in ``verify.py``.
* Spoken digit runs that are neither a card/account tail (4 digits, or a full
  12-19 digit card number) nor a phone (10 digits) but are 5-8 digits long are read as
  a one-time code: ``kind="account"``, ``status="info"``, ``field=None``.
* Linking is speaker-independent; ``verify.py`` decides what the speaker proves.
"""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import TypedDict


class Link(TypedDict):
    start: int
    end: int
    kind: str  # person | payee | merchant | card | account | money | date | phone | email | address | org
    status: str  # verified | known | mismatch | unknown | info
    display: str  # local page only, may contain originals
    field: str | None  # profile field matched, e.g. "customer.name", "cards[0].last4", "payees[p1]"
    confidence: float
    masked: str  # mask for this phrase, never the original


_PROFILE_PATH = Path(__file__).with_name("profile.json")


def load_profile(path: str | Path | None = None) -> dict:
    """Read the customer on file (defaults to ``bank/profile.json``)."""
    with open(path or _PROFILE_PATH, encoding="utf-8") as f:
        return json.load(f)


@lru_cache(maxsize=1)
def _default_profile() -> dict:
    return load_profile()


# ---------------------------------------------------------------------------
# Span types -> what we try to resolve them as ("hints"), most specific first.

_TYPE_HINT = {
    "entity.mention.person": "person",
    "safety.pii.private_name": "person",
    "entity.mention.organization": "org",
    "entity.mention.place": "org",
    "safety.pii.card_account_number": "card",
    "safety.pii.phone_number": "phone",
    "safety.pii.date_of_birth": "dob",
    "safety.pii.email": "email",
    "safety.pii.street_address": "address",
    "entity.number.date": "date",
    "entity.number.money": "money",
    "entity.number.id_pii": "id",
}
# Specific PII beats generic number tags when several spans cover one phrase.
_RANK = {
    "dob": 9, "card": 9, "phone": 9, "email": 9, "address": 8,
    "money": 7, "id": 6, "date": 5, "person": 4, "org": 3, "numeral": 1,
}  # fmt: skip


def _hint_for(span_type: str) -> str | None:
    if span_type in _TYPE_HINT:
        return _TYPE_HINT[span_type]
    # Generic numbers (count, ordinal, duration, ...) and Arc's loose "public_contact".
    if span_type == "entity.numeral" or span_type.startswith("entity.number."):
        return "numeral"
    if span_type == "safety.pii.public_contact":
        return "numeral"
    return None  # profanity, emotion, ... are not entities


_MASK_RE = re.compile(r"^\[[A-Z][A-Z_]*\d*\]$")


def _is_mask(text: str) -> bool:
    return bool(_MASK_RE.match(text.strip()))


# ---------------------------------------------------------------------------
# Spoken-number normalisation.

_UNITS = {
    "zero": 0, "oh": 0, "o": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
    "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17,
    "eighteen": 18, "nineteen": 19,
}  # fmt: skip
_TENS = {
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
    "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
}  # fmt: skip
_SCALES = {"hundred": 100, "thousand": 1_000, "million": 1_000_000}
_ORDINALS = {
    "first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6,
    "seventh": 7, "eighth": 8, "ninth": 9, "tenth": 10, "eleventh": 11, "twelfth": 12,
    "thirteenth": 13, "fourteenth": 14, "fifteenth": 15, "sixteenth": 16,
    "seventeenth": 17, "eighteenth": 18, "nineteenth": 19, "twentieth": 20,
    "thirtieth": 30,
}  # fmt: skip
_CURRENCY = {
    "dollar": "USD", "dollars": "USD", "bucks": "USD", "usd": "USD",
    "usdc": "USDC", "cent": "CENT", "cents": "CENT",
}  # fmt: skip
_MONTHS = {
    m: i + 1
    for i, names in enumerate(
        [("january", "jan"), ("february", "feb"), ("march", "mar"), ("april", "apr"),
         ("may",), ("june", "jun"), ("july", "jul"), ("august", "aug"),
         ("september", "sep", "sept"), ("october", "oct"), ("november", "nov"),
         ("december", "dec")]
    )
    for m in names
}  # fmt: skip
_MONTH_ABBR = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def _tokens(text: str) -> list[str]:
    """Lower-cased word/number tokens; drops punctuation ("Lopez." -> "lopez")."""
    return re.findall(r"[a-z]+|\d+(?:,\d{3})*(?:\.\d+)?", text.lower().replace("'s", ""))


def _is_numeric_token(tok: str) -> bool:
    return (
        tok in _UNITS or tok in _TENS or tok in _SCALES or tok in _CURRENCY
        or tok in ("a", "and", "double", "triple") or tok[0].isdigit()
    )  # fmt: skip


def _numeric_like(text: str) -> bool:
    toks = _tokens(text.replace("$", " dollars "))
    return bool(toks) and all(_is_numeric_token(t) for t in toks)


def words_to_number(tokens: list[str]) -> float | None:
    """'eight hundred ninety nine' -> 899; '1,200.50' -> 1200.5. None if not a number."""
    if len(tokens) == 1 and tokens[0][0].isdigit():
        return float(tokens[0].replace(",", ""))
    total, current, seen = 0, 0, False
    for tok in tokens:
        if tok == "and":
            continue
        if tok == "a":  # "a hundred"
            current = current or 1
        elif tok in _UNITS:
            current += _UNITS[tok]
        elif tok in _TENS:
            current += _TENS[tok]
        elif tok == "hundred":
            current = (current or 1) * 100
        elif tok in _SCALES:
            total += (current or 1) * _SCALES[tok]
            current = 0
        elif tok[0].isdigit():
            current += float(tok.replace(",", ""))
        else:
            return None
        seen = True
    return float(total + current) if seen else None


def spoken_digits(text: str) -> str | None:
    """Digit run as spoken: 'four one five, five five five' -> '415555'.

    Handles digit words, 'oh', 'double/triple X', teens and tens ('forty one' -> '41')
    and written digits ('4111 2222'). None if any token is not part of a digit run.
    """
    toks = _tokens(text)
    out: list[str] = []
    repeat = 1
    i = 0
    while i < len(toks):
        tok = toks[i]
        if tok in ("double", "triple"):
            repeat = 2 if tok == "double" else 3
            i += 1
            continue
        if tok[0].isdigit():
            piece = tok.replace(",", "")
            if not piece.isdigit():
                return None
        elif tok in _TENS:
            nxt = toks[i + 1] if i + 1 < len(toks) else None
            if nxt in _UNITS and 0 < _UNITS[nxt] < 10:
                piece = str(_TENS[tok] + _UNITS[nxt])
                i += 1
            else:
                piece = str(_TENS[tok])
        elif tok in _UNITS:
            piece = str(_UNITS[tok])
        elif tok == "hundred" and out:
            piece = "00"
        else:
            return None
        out.append(piece * repeat)
        repeat = 1
        i += 1
    return "".join(out) or None


def parse_money(text: str) -> tuple[float, str] | None:
    """'eight hundred ninety nine dollars' -> (899.0, 'USD'); '$42' -> (42.0, 'USD')."""
    toks = _tokens(text.replace("$", " dollars "))
    currency = next((_CURRENCY[t] for t in toks if t in _CURRENCY), None)
    if currency is None:
        return None
    value = words_to_number([t for t in toks if t not in _CURRENCY])
    if value is None:
        return None
    if currency == "CENT":
        return value / 100, "USD"
    return value, currency


def format_money(value: float, currency: str = "USD") -> str:
    sign = "-" if value < 0 else ""
    if currency == "USD":
        return f"{sign}${abs(value):,.2f}"
    return f"{sign}{abs(value):,.2f} {currency}"


def _day_from(toks: list[str]) -> tuple[int, int] | None:
    """Day of month at the start of ``toks`` -> (day, tokens used)."""
    if not toks:
        return None
    m = re.fullmatch(r"(\d{1,2})(?:st|nd|rd|th)?", toks[0])
    if m and 1 <= int(m.group(1)) <= 31:
        return int(m.group(1)), 1
    if toks[0] in _TENS and len(toks) > 1:  # "twenty first" / "twenty one"
        unit = _ORDINALS.get(toks[1], _UNITS.get(toks[1]))
        if unit and unit < 10 and _TENS[toks[0]] + unit <= 31:
            return _TENS[toks[0]] + unit, 2
    if toks[0] in _ORDINALS:
        return _ORDINALS[toks[0]], 1
    if toks[0] in _UNITS and 1 <= _UNITS[toks[0]] <= 31:
        return _UNITS[toks[0]], 1
    if toks[0] in _TENS and _TENS[toks[0]] <= 30:
        return _TENS[toks[0]], 1
    return None


def _year_from(toks: list[str]) -> int | None:
    """'nineteen sixty one' -> 1961, 'two thousand five' -> 2005, '1961' -> 1961."""
    if not toks:
        return None
    if len(toks) == 1 and re.fullmatch(r"\d{4}", toks[0]):
        return int(toks[0])
    if "thousand" in toks:
        value = words_to_number(toks)
        return int(value) if value and 1900 <= value <= 2100 else None
    century = _UNITS.get(toks[0], _TENS.get(toks[0]))
    if century not in (19, 20):
        return None
    rest = toks[1:]
    if rest == ["hundred"]:
        return century * 100
    if rest and rest[0] in ("oh", "o"):  # "nineteen oh five"
        rest = rest[1:]
    two = words_to_number(rest) if rest else None
    if two is None or not 0 <= two < 100:
        return None
    return century * 100 + int(two)


def parse_date(text: str) -> tuple[int | None, int, int] | None:
    """Spoken or written date -> (year or None, month, day)."""
    raw = text.strip()
    m = re.search(r"(\d{4})-(\d{1,2})-(\d{1,2})", raw)
    if m:
        return int(m.group(1)), int(m.group(2)), int(m.group(3))
    m = re.search(r"(\d{1,2})/(\d{1,2})/(\d{2,4})", raw)  # US order: m/d/y
    if m:
        year = int(m.group(3))
        year += 1900 if year < 100 else 0
        return year, int(m.group(1)), int(m.group(2))
    toks = [t for t in _tokens(raw) if t not in ("the", "of", "on")]
    idx = next((i for i, t in enumerate(toks) if t in _MONTHS), None)
    if idx is None:
        return None
    month, before, after = _MONTHS[toks[idx]], toks[:idx], toks[idx + 1 :]
    day = _day_from(before) if before else None  # "the fourteenth of March"
    if day is None:
        day = _day_from(after)
        if day is None:
            return None
        after = after[day[1] :]
    return _year_from(after), month, day[0]


def _digits_only(value: str) -> str:
    return re.sub(r"\D", "", value)


def _phone_display(digits: str) -> str:
    return f"({digits[:3]}) {digits[3:6]}-{digits[6:]}" if len(digits) == 10 else digits


# ---------------------------------------------------------------------------
# Resolution against the profile. Each resolver returns the value part of a Link
# (kind, status, display, field) or None when the text is not that kind of thing.

_HONORIFICS = {"mr", "mrs", "ms", "miss", "dr"}
# Spoken words for a payee's relation; the profile's own label/relation always count.
_RELATION_WORDS = {
    "mother": {"mom", "mum", "mama", "mommy", "mother"},
    "father": {"dad", "papa", "daddy", "father"},
    "brother": {"brother", "bro"},
    "sister": {"sister", "sis"},
    "landlord": {"landlord", "landlady"},
}


def _name_tokens(text: str) -> list[str]:
    return _tokens(text)


def _relation_words(payee: dict) -> set[str]:
    words = {payee.get("label", "").lower(), payee.get("relation", "").lower()}
    words |= _RELATION_WORDS.get(payee.get("relation", "").lower(), set())
    return {w for w in words if w}


def _payee_link(payee: dict, profile: dict) -> dict:
    idx = profile["payees"].index(payee)
    return {
        "kind": "payee",
        "status": "known",
        "display": f"{payee['name']} · payee ({payee.get('relation') or payee.get('label')})",
        "field": f"payees[{payee.get('id', idx)}]",
    }


def _resolve_person(text: str, profile: dict) -> dict | None:
    toks = _name_tokens(text)
    if not toks:
        return None
    cust = profile["customer"]
    full = _name_tokens(cust["name"])
    if toks == full:
        return {"kind": "person", "status": "verified",
                "display": f"{cust['name']} · account holder", "field": "customer.name"}  # fmt: skip
    if any(toks == _name_tokens(a) for a in cust.get("aliases", [])):
        return {"kind": "person", "status": "verified",
                "display": f"{cust['name']} · account holder", "field": "customer.aliases"}  # fmt: skip

    payees = profile.get("payees", [])
    for p in payees:
        if toks == _name_tokens(p["name"]):
            return _payee_link(p, profile)
    if len(toks) == 1:
        # A first name or a relation word ("Jake", "mom") resolves only if unique.
        hits = [p for p in payees if _name_tokens(p["name"])[:1] == toks]
        hits = hits or [p for p in payees if toks[0] in _relation_words(p)]
        if len(hits) == 1:
            return _payee_link(hits[0], profile)

    bare = [t for t in toks if t not in _HONORIFICS]
    if len(bare) >= 2 and bare[0] == full[0] and bare[-1] != full[-1]:
        # Customer's first name, different surname: a claim to be the customer that fails.
        return {"kind": "person", "status": "mismatch",
                "display": f"{text.strip(' .,?!')} · not the account holder's name",
                "field": "customer.name"}  # fmt: skip
    return {"kind": "person", "status": "unknown",
            "display": f"{text.strip(' .,?!')} · not on file", "field": None}  # fmt: skip


_STOP = {"the", "a", "an", "at", "to", "of", "from", "inc", "llc", "co"}


def _resolve_org(text: str, profile: dict) -> dict | None:
    toks = [t for t in _tokens(text) if t not in _STOP]
    if not toks:
        return None
    # Arc sometimes tags a person as an organisation (see span "alt"); try names first.
    person = _resolve_person(text, profile)
    if person and person["status"] in ("verified", "known"):
        return person
    for p in profile.get("payees", []):
        if toks == _tokens(p["name"]):
            return _payee_link(p, profile)
    for t in profile.get("transactions", []):  # most recent first, as in the profile
        merchant = set(_tokens(t["merchant"])) - _STOP
        if set(toks) <= merchant:
            return {"kind": "merchant", "status": "known",
                    "display": f"{t['merchant']} · {format_money(abs(t['amount']))} on {t['date']}",
                    "field": f"transactions[{t['id']}]"}  # fmt: skip
    bank = profile.get("bank", {})
    for key, what in (("name", "your bank"), ("app", "bank app")):
        if bank.get(key) and set(toks) <= set(_tokens(bank[key])):
            return {"kind": "org", "status": "info",
                    "display": f"{bank[key]} · {what}", "field": f"bank.{key}"}  # fmt: skip
    if bank.get("currency") and toks == _tokens(bank["currency"]):
        return {"kind": "org", "status": "info",
                "display": f"{bank['currency']} · wallet currency", "field": "bank.currency"}  # fmt: skip
    return {"kind": "org", "status": "unknown",
            "display": f"{text.strip(' .,?!')} · not on file", "field": None}  # fmt: skip


def _resolve_digits(hint: str, text: str, profile: dict) -> dict | None:
    digits = spoken_digits(text)
    if not digits:
        return None
    cust = profile["customer"]
    if len(digits) == 11 and digits[0] == "1":
        digits = digits[1:]
    if len(digits) == 10:
        on_file = _digits_only(cust.get("phone", ""))[-10:]
        ok = digits == on_file
        return {"kind": "phone", "status": "verified" if ok else "mismatch",
                "display": f"{_phone_display(digits)} · "
                           + ("on file" if ok else "differs from phone on file"),
                "field": "customer.phone"}  # fmt: skip
    if len(digits) == 4 or 12 <= len(digits) <= 19:
        last4 = digits[-4:]
        for i, c in enumerate(profile.get("cards", [])):
            if c["last4"] == last4:
                return {"kind": "card", "status": "verified",
                        "display": f"{c['brand']} ••{last4} · on file", "field": f"cards[{i}].last4"}  # fmt: skip
        for i, a in enumerate(profile.get("accounts", [])):
            if a.get("last4") == last4:
                return {"kind": "account", "status": "known",
                        "display": f"{a['label']} ••{last4} · on file", "field": f"accounts[{i}].last4"}  # fmt: skip
        if hint == "card" or len(digits) >= 12:
            return {"kind": "card", "status": "mismatch",
                    "display": f"••{last4} · not a card on file", "field": "cards[*].last4"}  # fmt: skip
        return {"kind": "account", "status": "unknown",
                "display": f"••{last4} · not on file", "field": None}  # fmt: skip
    if 5 <= len(digits) <= 8:
        return {"kind": "account", "status": "info",
                "display": f"one-time code ({len(digits)} digits)", "field": None}  # fmt: skip
    return None


def _resolve_date(hint: str, text: str, profile: dict) -> dict | None:
    parsed = parse_date(text)
    if parsed is None:
        if hint == "date" and not _numeric_like(text):
            # "today", "last night": a relative date, worth showing but not checkable.
            return {"kind": "date", "status": "info", "display": text.strip(" .,?!"), "field": None}
        return None
    year, month, day = parsed
    shown = f"{_MONTH_ABBR[month - 1]} {day}" + (f", {year}" if year else "")
    dob = profile["customer"].get("dob")
    if dob and year:
        same = dob == f"{year:04d}-{month:02d}-{day:02d}"
        if same:
            return {"kind": "date", "status": "verified",
                    "display": f"{shown} · date of birth on file", "field": "customer.dob"}  # fmt: skip
        if hint == "dob":
            return {"kind": "date", "status": "mismatch",
                    "display": f"{shown} · differs from date of birth on file", "field": "customer.dob"}  # fmt: skip
    return {"kind": "date", "status": "info", "display": shown, "field": None}


def _resolve_money(text: str, profile: dict) -> dict | None:
    parsed = parse_money(text)
    if parsed is None:
        return None
    value, currency = parsed
    shown = format_money(value, currency)
    for t in profile.get("transactions", []):
        if abs(abs(t["amount"]) - value) < 0.005:
            return {"kind": "money", "status": "info",
                    "display": f"{shown} · matches {t['merchant']} ({t['date']})",
                    "field": f"transactions[{t['id']}]"}  # fmt: skip
    return {"kind": "money", "status": "info", "display": shown, "field": None}


def _resolve_email(text: str, profile: dict) -> dict | None:
    spoken = re.sub(r"\s+at\s+", "@", f" {text.lower()} ")
    spoken = re.sub(r"\s+dot\s+", ".", spoken)
    value = re.sub(r"\s+", "", spoken).strip(".,?!")
    if "@" not in value:
        return None
    ok = value == profile["customer"].get("email", "").lower()
    return {"kind": "email", "status": "verified" if ok else "mismatch",
            "display": f"{value} · " + ("on file" if ok else "differs from email on file"),
            "field": "customer.email"}  # fmt: skip


def _resolve_address(text: str, profile: dict) -> dict | None:
    on_file = profile["customer"].get("address", "")
    street = _tokens(on_file.split(",")[0])  # "88 alder street"
    toks = _tokens(text)
    if not toks:
        return None
    ok = bool(street) and all(t in toks for t in street[:2])  # house number + street name
    return {"kind": "address", "status": "verified" if ok else "mismatch",
            "display": f"{text.strip(' .,?!')} · " + ("on file" if ok else "differs from address on file"),
            "field": "customer.address"}  # fmt: skip


def _resolve(hint: str, text: str, profile: dict) -> dict | None:
    if hint == "person":
        return _resolve_person(text, profile)
    if hint == "org":
        return _resolve_org(text, profile)
    if hint in ("card", "phone", "id"):
        return _resolve_digits(hint, text, profile)
    if hint in ("dob", "date"):
        return _resolve_date(hint, text, profile) or _resolve_digits("id", text, profile)
    if hint == "money":
        return _resolve_money(text, profile)
    if hint == "email":
        return _resolve_email(text, profile)
    if hint == "address":
        return _resolve_address(text, profile)
    return None  # bare numerals ("six", "third") carry nothing to link


def _make_link(start, end, value: dict, confidence: float, mask: str | None) -> Link:
    return Link(
        start=start,
        end=end,
        kind=value["kind"],
        status=value["status"],
        display=value["display"],
        field=value["field"],
        confidence=round(float(confidence), 4),
        masked=mask if mask and _is_mask(mask) else f"[{value['kind'].upper()}]",
    )


# ---------------------------------------------------------------------------
# Public API.


def link_span(
    span: dict, original: str | None, profile: dict, speaker: str | None = None
) -> Link | None:
    """Resolve one Arc span. ``original`` is the vault value when ``span['text']`` is a mask.

    ``speaker`` is accepted per the contract; linking itself does not depend on it.
    """
    hint = _hint_for(span.get("type", ""))
    if hint is None:
        return None
    text = original or span.get("text", "")
    if _is_mask(text):
        return None  # a mask with no original: nothing to compare
    value = _resolve(hint, text, profile)
    if value is None and hint == "numeral" and _numeric_like(text):
        value = _resolve_money(text, profile)
    if value is None:
        return None
    return _make_link(span["start"], span["end"], value, span.get("score", 0.0), span.get("text"))


def _original_for(i: int, span: dict, originals) -> str:
    if isinstance(originals, dict):
        return originals.get(span.get("text"), None) or span.get("text", "")
    if isinstance(originals, (list, tuple)) and i < len(originals) and originals[i]:
        return originals[i]
    return span.get("text", "")


def link_update(
    spans: list[dict],
    originals: list[str | None] | dict[str, str] | None,
    profile: dict,
    speaker: str | None = None,
    words: list[str] | None = None,
) -> list[Link]:
    """One Link per phrase from an Arc update's (overlapping) spans.

    ``originals`` is either a list parallel to ``spans`` or a ``{mask: original}`` dict
    (from ``PiiVault``); None means span texts are already originals. ``words`` (the
    update's words, optional) lets amounts pick up a currency word just after them
    ("twelve thousand USDC") and adds payees named by relation ("my brother").
    """
    items = []
    for i, span in enumerate(spans):
        hint = _hint_for(span.get("type", ""))
        if hint is not None:
            items.append((span, hint, _original_for(i, span, originals)))
    items.sort(key=lambda it: (it[0]["start"], -it[0]["end"]))

    # 1. Group spans that overlap: they describe the same phrase.
    groups: list[list] = []
    for it in items:
        if groups and it[0]["start"] < max(g[0]["end"] for g in groups[-1]):
            groups[-1].append(it)
        else:
            groups.append([it])

    # 2. Join adjacent number-only groups: Arc splits "fifty | dollars".
    merged: list[list] = []
    for g in groups:
        prev = merged[-1] if merged else None
        if (
            prev
            and min(s["start"] for s, _, _ in g) == max(s["end"] for s, _, _ in prev)
            and all(_numeric_like(t) for _, _, t in prev + g)
        ):
            prev.extend(g)
        else:
            merged.append(g)

    links: list[Link] = []
    for g in merged:
        start = min(s["start"] for s, _, _ in g)
        end = max(s["end"] for s, _, _ in g)
        text = _group_text(g, start, end)
        hints = sorted({h for _, h, _ in g}, key=lambda h: -_RANK[h])
        money_text = None
        if _numeric_like(text):
            if parse_money(text):
                money_text = text
            elif words:
                after = [t for w in words[end : end + 2] for t in _tokens(w)]
                cur = next((t for t in after if t in _CURRENCY), None)
                if cur:
                    money_text = f"{text} {cur}"
        value = None
        if money_text and not any(h in ("dob", "card", "phone", "id") for h in hints):
            value = _resolve_money(money_text, profile)
        for h in hints:
            if value is None:
                value = _resolve(h, text, profile)
        if value is None:
            continue
        mask = next((s.get("text") for s, _, _ in g if _is_mask(s.get("text", ""))), None)
        conf = max(s.get("score", 0.0) for s, _, _ in g)
        links.append(_make_link(start, end, value, conf, mask))

    if words:
        seen = {lk["field"] for lk in links if lk["field"]}
        for lk in link_relations(words, profile):
            if lk["field"] not in seen and not any(
                o["start"] <= lk["start"] < o["end"] for o in links
            ):
                links.append(lk)
        links.sort(key=lambda lk: lk["start"])
    return links


def _group_text(group: list, start: int, end: int) -> str:
    """Original text of a phrase: the widest span's text, or the pieces joined."""
    widest = max(group, key=lambda it: (it[0]["end"] - it[0]["start"], _RANK[it[1]]))
    if widest[0]["start"] == start and widest[0]["end"] == end:
        return widest[2]
    pieces, covered = [], -1
    for s, _, text in sorted(group, key=lambda it: (it[0]["start"], -it[0]["end"])):
        if s["start"] >= covered:
            pieces.append(text.strip(" ,"))
            covered = s["end"]
    return " ".join(pieces)


def link_relations(words: list[str], profile: dict) -> list[Link]:
    """Payees named by relation, which Arc does not tag: "my brother" -> Jake Lopez.

    Only "my <relation>" counts, and only when the relation picks exactly one payee.
    """
    toks = [(_tokens(w) or [""])[0] for w in words]
    links: list[Link] = []
    for i in range(1, len(toks)):
        if toks[i - 1] != "my":
            continue
        hits = [p for p in profile.get("payees", []) if toks[i] in _relation_words(p)]
        if len(hits) == 1:
            links.append(_make_link(i - 1, i + 1, _payee_link(hits[0], profile), 1.0, None))
    return links


def _relation_of(field: str | None, profile: dict) -> str | None:
    m = re.fullmatch(r"payees\[(.+)\]", field or "")
    if not m:
        return None
    for i, p in enumerate(profile.get("payees", [])):
        if p.get("id", str(i)) == m.group(1):
            return p.get("relation") or p.get("label")
    return None


def llm_outcome(link: Link | None, profile: dict | None = None) -> str | None:
    """A value-free phrase for the LLM: no names, digits, dates or merchant names.

    ``profile`` is only used to name a payee's relation ("brother"); it defaults to
    the profile on file.
    """
    if not link:
        return None
    kind, status, field = link["kind"], link["status"], link.get("field") or ""
    if kind == "person":
        return {
            "verified": "the full name given matches the account holder"
            if field == "customer.name"
            else "a name the account holder goes by was mentioned",
            "mismatch": "the name given does not match the account holder",
            "unknown": "a person who is not on file was mentioned",
        }.get(status)
    if kind == "payee":
        relation = _relation_of(field, profile or _default_profile())
        return (
            f"the payee is the customer's {relation}" if relation else "the payee is saved on file"
        )
    if kind == "merchant":
        return "the merchant matches a recent transaction on the account"
    if kind == "card":
        return {
            "verified": "card digits match the card on file",
            "mismatch": "card digits do not match any card on file",
        }.get(status)
    if kind == "account":
        return {
            "known": "account digits match an account on file",
            "unknown": "account digits that are not on file were mentioned",
            "info": "a one-time code was read out",
        }.get(status)
    if kind in ("phone", "email", "address"):
        noun = {"phone": "phone number", "email": "email", "address": "address"}[kind]
        return {
            "verified": f"the {noun} matches the one on file",
            "mismatch": f"the {noun} does not match the one on file",
        }.get(status)
    if kind == "date":
        return {
            "verified": "the date of birth matches the one on file",
            "mismatch": "the date of birth does not match the one on file",
            "info": "a date was mentioned",
        }.get(status)
    if kind == "money":
        return "the amount matches a recent transaction" if field else "an amount was mentioned"
    if kind == "org":
        if field.startswith("bank.name") or field.startswith("bank.app"):
            return "the bank was named"
        if status == "unknown":
            return "an organization that is not on file was mentioned"
    return None

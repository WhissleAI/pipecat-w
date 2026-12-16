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
  an ``unknown`` person (could be family). First + one middle name + last is the customer.
* An alias ("Maria", "Ms. Lopez") links as ``verified`` with field
  ``customer.aliases``; only the full name (field ``customer.name``) counts as the
  name factor in ``verify.py``.
* A matching value is not a claim. Links on identity fields carry ``claim``: ``"self"``
  when the speaker says it of themselves, ``"mention"`` otherwise ("Maria Lopez is my
  mother", "her card ends in ..."). Only ``"self"`` verifies. ``CallContext`` carries what
  earlier turns established (a third party on the line, what was asked for).
* Four digits are a card when the words around them (or the question before them) are about
  a card, whatever Arc tagged them; amounts and reference numbers never are.
* A new phone, email or address ("I got a new number, it's ...") is ``info``: it neither
  matches nor contradicts the one on file.
* 5-8 digits said one by one are a one-time code: ``kind="account"``, ``status="info"``,
  ``field=None``. A run that reads as a date is a date.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import NotRequired, TypedDict


class Link(TypedDict):
    start: int
    end: int
    kind: str  # person | payee | merchant | card | account | money | date | phone | email | address | org
    status: str  # verified | known | mismatch | unknown | info
    display: str  # local page only, may contain originals
    field: str | None  # profile field matched, e.g. "customer.name", "cards[0].last4", "payees[p1]"
    confidence: float
    masked: str  # mask for this phrase, never the original
    claim: NotRequired[str]  # identity fields only: "self" | "mention" (see CallContext)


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
    "entity.mention.place": "place",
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
    "money": 7, "id": 6, "date": 5, "person": 4, "org": 3, "place": 2, "numeral": 1,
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
_SCALES = {"hundred": 100, "thousand": 1_000, "grand": 1_000, "million": 1_000_000}
_ORDINALS = {
    "first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6,
    "seventh": 7, "eighth": 8, "ninth": 9, "tenth": 10, "eleventh": 11, "twelfth": 12,
    "thirteenth": 13, "fourteenth": 14, "fifteenth": 15, "sixteenth": 16,
    "seventeenth": 17, "eighteenth": 18, "nineteenth": 19, "twentieth": 20,
    "thirtieth": 30,
}  # fmt: skip
_HESITATION = {"uh", "um", "er", "erm", "hmm", "mm", "ah", "eh"}
_CURRENCY = {
    "dollar": "USD", "dollars": "USD", "buck": "USD", "bucks": "USD", "usd": "USD",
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
    """Lower-cased word/number tokens; drops punctuation, "'s" and ordinal endings."""
    text = re.sub(r"'s\b", "", text.lower().replace("\u2019", "'"))
    text = re.sub(r"(\d)(?:st|nd|rd|th)\b", r"\1", text)
    return re.findall(r"[^\W\d_]+|\d+(?:,\d{3})*(?:\.\d+)?", text)


def _is_numeric_token(tok: str) -> bool:
    return (
        tok in _UNITS or tok in _TENS or tok in _SCALES or tok in _CURRENCY
        or tok in ("a", "and", "double", "triple") or tok[0].isdigit()
    )  # fmt: skip


def _number_tokens(text: str) -> list[str]:
    """``_tokens`` with "$899" as "899 dollars" and "5k" as "5 thousand"."""
    text = re.sub(r"(\d)k\b", r"\1 thousand", text.lower())
    text = re.sub(r"\$\s*([\d,]+(?:\.\d+)?(?: thousand)?)", r"\1 dollars ", text)
    return _tokens(text)


def _numeric_like(text: str) -> bool:
    toks = _number_tokens(text)
    return bool(toks) and all(_is_numeric_token(t) for t in toks)


def words_to_number(tokens: list[str]) -> float | None:
    """'eight hundred ninety nine' -> 899; '1,200.50' -> 1200.5. None if not a number.

    Without a scale word, numbers said in groups are read side by side, as people say
    prices: 'eight ninety nine' -> 899, 'five zero zero' -> 500.
    """
    total, current = 0.0, 0.0
    seen, fresh, after_tens = False, True, False
    for tok in tokens:
        if tok == "and":
            continue
        if tok in _SCALES:
            if tok == "hundred":
                current = (current or 1) * 100
            else:
                total += (current or 1) * _SCALES[tok]
                current = 0.0
            seen, fresh, after_tens = True, True, False
            continue
        if tok == "a":  # "a hundred"
            value = 1.0
        elif tok in _UNITS or tok in _TENS:
            value = float(_UNITS.get(tok, _TENS.get(tok, 0)))
        elif tok[0].isdigit():
            value = float(tok.replace(",", ""))
        else:
            return None
        if not fresh and not (after_tens and 0 < value < 10):
            current *= 10 ** len(str(int(value)))
        current += value
        seen, fresh, after_tens = True, False, tok in _TENS
    return total + current if seen else None


def spoken_digits(text: str) -> str | None:
    """Digit run as spoken: 'four one five, five five five' -> '415555'.

    Handles digit words, 'oh', 'double/triple X', teens and tens ('forty one' -> '41')
    and written digits ('4111 2222'). None if any token is not part of a digit run.
    """
    toks = [t for t in _tokens(text) if t not in _HESITATION]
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
            piece = tok
            if not piece.isdigit():  # "4,412" and "44.12" are amounts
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
    toks = _number_tokens(text)
    at = next((i for i, t in enumerate(toks) if t in _CURRENCY), None)
    if at is None:
        if "grand" not in toks:
            return None
        at = len(toks)
    currency = _CURRENCY[toks[at]] if at < len(toks) else "USD"
    value = words_to_number(toks[:at])
    if value is None:
        return None
    if currency == "CENT":
        return value / 100, "USD"
    # "forty four dollars [and] twelve cents"
    cents = [t for t in toks[at + 1 :] if t not in _CURRENCY]
    if cents and _CURRENCY.get(toks[-1]) == "CENT":
        value += (words_to_number(cents) or 0) / 100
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


def _year_from(toks: list[str], century: int = 19) -> int | None:
    """'nineteen sixty one' -> 1961, 'two thousand five' -> 2005, '1961' -> 1961.

    A two-digit year ('sixty one', '61', 'oh five') takes ``century``.
    """
    if not toks:
        return None
    if len(toks) == 1 and re.fullmatch(r"(19|20)\d{2}", toks[0]):
        return int(toks[0])
    if len(toks) == 1 and re.fullmatch(r"\d{2}", toks[0]):
        return century * 100 + int(toks[0])
    if "thousand" in toks:
        value = words_to_number(toks)
        return int(value) if value and 1900 <= value <= 2100 else None

    def two_digits(part: list[str]) -> int | None:
        if len(part) == 2 and part[0] in ("oh", "o", "zero") and 0 < _UNITS.get(part[1], 0) < 10:
            return _UNITS[part[1]]
        if len(part) == 2 and part[0] in _TENS and 0 < _UNITS.get(part[1], 0) < 10:
            return _TENS[part[0]] + _UNITS[part[1]]
        if len(part) == 1 and _UNITS.get(part[0], _TENS.get(part[0], 0)) >= 10:
            return _UNITS.get(part[0], _TENS.get(part[0]))
        return None

    if toks[0] in ("nineteen", "twenty", "19", "20") and len(toks) > 1:
        first = 19 if toks[0] in ("nineteen", "19") else 20
        if toks[1:] == ["hundred"]:
            return first * 100
        rest = two_digits(toks[1:])
        if rest is not None:
            return first * 100 + rest
    two = two_digits(toks)
    return None if two is None else century * 100 + two


_YEAR_LINK = {"of", "in", "the", "year"}


def _year_at(toks: list[str], i: int, century: int) -> tuple[int, int] | None:
    """The year starting at ``toks[i]`` (after "in", "of the year", ...) -> (year, end)."""
    while i < len(toks) and toks[i] in _YEAR_LINK:
        i += 1
    for n in (5, 4, 3, 2, 1):
        part = toks[i : i + n]
        if len(part) < n:
            continue
        year = _year_from(part, century)
        after = toks[i + n] if i + n < len(toks) else ""
        # "March fourteenth, twenty dollars": a number that goes on is not a year
        if year and not (after in _CURRENCY or after in _SCALES or after in ("percent", "cents")):
            return year, i + n
    return None


def _date_at(toks: list[str], k: int, century: int) -> tuple[int, int, tuple] | None:
    """The date around the month word ``toks[k]`` -> (start, end, (year, month, day))."""
    month = _MONTHS[toks[k]]
    # day before the month: "the fourteenth of March", "14 March"
    b = k - 1 if k and toks[k - 1] == "of" else k
    for n in (2, 1):
        if b - n < 0:
            continue
        day = _day_from(toks[b - n : b])
        if day and day[1] == n:
            if (
                b == k
                and b - n > 0
                and _is_numeric_token(toks[b - n - 1])
                and _day_from(toks[k + 1 : k + 3])
            ):
                break  # "... sixty one, March fourteenth": the number before belongs elsewhere
            year = _year_at(toks, k + 1, century)
            return b - n, year[1] if year else k + 1, (year[0] if year else None, month, day[0])
    j = k + 1
    if j < len(toks) and toks[j] == "the":
        j += 1
    whole = _year_at(toks, k + 1, century) if toks[k + 1 : k + 2] != ["the"] else None
    if whole and whole[0] // 100 in (19, 20) and whole[1] - k > 2 and toks[j] in ("nineteen", "in"):
        return None  # "March nineteen sixty one": a month and a year, no day
    day = _day_from(toks[j : j + 2])
    if day is None:
        return None
    end = j + day[1]
    year = _year_at(toks, end, century)
    if year:
        return k, year[1], (year[0], month, day[0])
    # "born in nineteen sixty one, on March fourteenth"
    for i in range(max(0, k - 7), k):
        if toks[i] == "in" and (early := _year_at(toks, i, century)) and early[1] <= k:
            if all(t in ("on", "the", "and") for t in toks[early[1] : k]):
                return i, end, (early[0], month, day[0])
    # "nineteen sixty one, March the fourteenth": a full year right before the month
    for i in range(max(0, k - 4), k):
        if toks[i] == "nineteen" or re.fullmatch(r"(?:19|20)\d\d", toks[i]):
            early = _year_at(toks, i, century)
            if early and early[1] == k and early[0] // 100 in (19, 20):
                return i, end, (early[0], month, day[0])
    return k, end, (None, month, day[0])


def _numeric_date(toks: list[str], century: int, digitwise: bool = False) -> tuple | None:
    """Month, day and year said as numbers: 'three fourteen sixty one' -> (1961, 3, 14).

    ``digitwise`` also reads single digits ('zero three one four six one'), which only
    makes sense when a birth date is what's being talked about: otherwise it's a code.
    """

    def small(i: int) -> list[tuple[int, int]]:
        out = []
        if (
            toks[i] in ("oh", "o", "zero")
            and i + 1 < len(toks)
            and 0 < _UNITS.get(toks[i + 1], 0) < 10
        ):
            out.append((_UNITS[toks[i + 1]], i + 2))
        day = _day_from(toks[i : i + 2])
        if day:
            out.append((day[0], i + day[1]))
        return out

    if len(toks) >= 3 and (digitwise or not all(_UNITS.get(t, 10) < 10 for t in toks)):
        for month, i in small(0):
            if month > 12 or i >= len(toks):
                continue
            for day, j in small(i):
                year = _year_from(toks[j:], century) if j < len(toks) else None
                if year:
                    return year, month, day
    if digitwise:
        digits = spoken_digits(" ".join(toks)) or ""
        m = {8: (2, 2), 7: (1, 2), 6: (2, 2), 5: (1, 2)}.get(len(digits))
        if m:
            month, day, rest = digits[: m[0]], digits[m[0] : m[0] + 2], digits[m[0] + 2 :]
            year = int(rest) if len(rest) == 4 else century * 100 + int(rest)
            if 1 <= int(month) <= 12 and 1 <= int(day) <= 31 and 1900 <= year <= 2100:
                return year, int(month), int(day)
    return None


_WRITTEN_DATE = (
    (re.compile(r"\b(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})\b"), (1, 2, 3)),
    (re.compile(r"\b(\d{1,2})[-/.](\d{1,2})[-/.](\d{4}|\d{2})\b"), (3, 1, 2)),  # US order: m/d/y
)


def _written_date(text: str, century: int) -> tuple | None:
    for pattern, (y, mo, d) in _WRITTEN_DATE:
        m = pattern.search(text)
        if m:
            year, month, day = int(m.group(y)), int(m.group(mo)), int(m.group(d))
            if 1 <= month <= 12 and 1 <= day <= 31:
                return (year if year > 99 else century * 100 + year), month, day
    return None


def parse_date(text: str, century: int = 19) -> tuple[int | None, int, int] | None:
    """Spoken or written date -> (year or None, month, day). Two-digit years take ``century``."""
    written = _written_date(text, century)
    if written:
        return written
    toks = _tokens(text)
    for k, tok in enumerate(toks):
        if tok in _MONTHS and (found := _date_at(toks, k, century)):
            return found[2]
    return _numeric_date(toks, century)


def _digits_only(value: str) -> str:
    return re.sub(r"\D", "", value)


def _phone_display(digits: str) -> str:
    return f"({digits[:3]}) {digits[3:6]}-{digits[6:]}" if len(digits) == 10 else digits


# ---------------------------------------------------------------------------
# Resolution against the profile. Each resolver returns the value part of a Link
# (kind, status, display, field) or None when the text is not that kind of thing.

_HONORIFICS = {"mr", "mrs", "ms", "miss", "dr"}
# Spoken words for a payee's relation; the profile's own label/relation always count.
_KIN = set(
    "mom mum mama mommy mother dad daddy papa father husband wife spouse partner son daughter "
    "brother bro sister sis aunt uncle grandmother grandma grandpa grandfather granny grandson "
    "granddaughter niece nephew cousin friend neighbor neighbour boss client patient boyfriend "
    "girlfriend fiance fiancee roommate parent parents caregiver carer nurse stepson stepdaughter "
    "stepmother stepfather".split()
)
_RELATION_WORDS = {
    "mother": {"mom", "mum", "mama", "mommy", "mother"},
    "father": {"dad", "papa", "daddy", "father"},
    "brother": {"brother", "bro"},
    "sister": {"sister", "sis"},
    "landlord": {"landlord", "landlady"},
}


def _name_tokens(text: str) -> list[str]:
    """Name words, without hesitations, spelled-out letters ("L O P E Z") and "here"."""
    toks = [t for t in _tokens(text) if t not in _HESITATION | {"here", "speaking"}]
    return [t for t in toks if len(t) > 1] or toks


def _is_customer_name(toks: list[str], full: list[str]) -> bool:
    """The customer's full name: in any repetition, or with one middle name between."""
    if len(full) < 2:
        return toks == full
    return set(toks) == set(full) or (
        len(toks) == 3 and toks[0] == full[0] and toks[-1] == full[-1] and toks[1] not in _KIN
    )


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


def _bare(text: str) -> str:
    """A name as shown: no punctuation, no possessive."""
    return re.sub(r"['\u2019]s$", "", text.strip(" .,?!"))


def _resolve_person(text: str, profile: dict) -> dict | None:
    toks = _name_tokens(text)
    if not toks:
        return None
    cust = profile["customer"]
    full = _name_tokens(cust["name"])
    if _is_customer_name(toks, full):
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
            "display": f"{_bare(text)} · not on file", "field": None}  # fmt: skip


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
    for i, c in enumerate(profile.get("cards", [])):
        if set(toks) - {"card", "debit", "credit"} == {c["brand"].lower()}:
            # "known", not "verified": naming the brand proves nothing
            return {"kind": "card", "status": "known",
                    "display": f"{c['brand']} ••{c['last4']} · card on file", "field": f"cards[{i}]"}  # fmt: skip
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
    if 5 <= len(digits) <= 8 and parse_date(text, _century(profile)):
        return _resolve_date(hint, text, profile)  # "three fourteen sixty one", not a code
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
            # a whole number must match whole: the last four alone are printed on receipts
            if c["last4"] == last4 and (len(digits) == 4 or digits == c.get("number", digits)):
                return {"kind": "card", "status": "verified",
                        "display": f"{c['brand']} ••{last4} · on file", "field": f"cards[{i}].last4"}  # fmt: skip
        for i, a in enumerate(profile.get("accounts", [])):
            if a.get("last4") == last4 and len(digits) == 4:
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


#: Words that say what a five-digit number is.
FIVE_DIGITS = {
    **dict.fromkeys(["zip", "zipcode", "postcode", "postal"], "customer.zip"),
    **dict.fromkeys(["customer", "member", "membership", "client"], "customer.id"),
}


def _resolve_id(field: str, text: str, profile: dict) -> dict | None:
    """A ZIP code or customer ID against the one on file."""
    on_file = profile["customer"].get(field.split(".")[1])
    if not on_file:
        return None
    digits = _digits_only(text)
    ok = digits == _digits_only(on_file)
    kind, noun = ("address", "ZIP code") if field == "customer.zip" else ("account", "customer ID")
    return {"kind": kind, "status": "verified" if ok else "mismatch",
            "display": f"{on_file if ok else digits} · " + (f"{noun} on file" if ok else f"differs from {noun} on file"),
            "field": field}  # fmt: skip


def _century(profile: dict) -> int:
    """What a two-digit year means for this customer: the century of the birth date on file."""
    return int((profile["customer"].get("dob") or "19")[:2])


def _resolve_date(hint: str, text: str, profile: dict) -> dict | None:
    parsed = parse_date(text, _century(profile))
    if parsed is None:
        if hint == "date" and not _numeric_like(text):
            # "today", "last night": a relative date, worth showing but not checkable.
            return {"kind": "date", "status": "info", "display": text.strip(" .,?!"), "field": None}
        return None
    return _date_value(parsed, hint == "dob", profile)


def _date_value(parsed: tuple, is_dob: bool, profile: dict) -> dict:
    """A parsed date against the birth date on file (``is_dob``: it was said as one)."""
    year, month, day = parsed
    shown = f"{_MONTH_ABBR[month - 1]} {day}" + (f", {year}" if year else "")
    dob = profile["customer"].get("dob")
    if dob and year:
        if dob == f"{year:04d}-{month:02d}-{day:02d}":
            return {"kind": "date", "status": "verified",
                    "display": f"{shown} · date of birth on file", "field": "customer.dob"}  # fmt: skip
        if is_dob:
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
    """House number and street name against the address on file; the number may be spoken."""
    on_file = _tokens(profile["customer"].get("address", "").split(",")[0])  # "88 alder street"
    toks = _tokens(text)
    number = []
    for t in toks:
        if not (_is_numeric_token(t) and t not in ("a", "and")):
            break
        number.append(t)
    if not number or len(toks) == len(number):
        return None  # a street or city alone can't be checked
    house = {spoken_digits(" ".join(number)), f"{words_to_number(number) or 0:.0f}"}
    ok = len(on_file) > 1 and on_file[0] in house and toks[len(number)] == on_file[1]
    return {"kind": "address", "status": "verified" if ok else "mismatch",
            "display": f"{text.strip(' .,?!')} · " + ("on file" if ok else "differs from address on file"),
            "field": "customer.address"}  # fmt: skip


def _resolve(hint: str, text: str, profile: dict) -> dict | None:
    if hint == "person":
        return _resolve_person(text, profile)
    if hint in ("org", "place"):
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
    # no turn around it, so no ``claim``: a single span never verifies anyone
    return _make_link(span["start"], span["end"], value, span.get("score", 0.0), span.get("text"))


# ---------------------------------------------------------------------------
# One turn: the caller's words, what they say about whom, and one Link per phrase.

_IDENTITY = (
    r"(?:card|cards|account|accounts|birthday|birthdate|birth|dob|phone|number|cell|mobile|email|"
    r"address|social|balance|statement|statements|wallet|pin|password|name|info|information|"
    r"details|identity|visa|last four|last 4)"
)
_KIN_RE = "(?:" + "|".join(sorted(_KIN, key=len, reverse=True)) + ")"
_MY_KIN = rf"my (?:\w+ )?{_KIN_RE}"

# Someone else's details. From a speaker who has already said they are the customer, about
# a relative named in the same turn ("my mom lost her card"), it's only hearsay.
_SOMEONE_ELSES = [
    rf"(?<!\bto )(?<!\binto )(?<!\bfor )\b{_MY_KIN}(?:'s|s'|s) (?!maiden )(?:\w+ ){{0,3}}?{_IDENTITY}\b"
    r"(?! (?:party|present|presents|gift|cake|is coming|is next|is this|is tomorrow|is soon))",
    # "her birthday", "his debit card"; not "send it to his account"
    r"(?<!\bto )(?<!\binto )(?<!\bin )\b(?:her|his|their) (?:(?!my |the |an? |to |that |for |me )\w+ ){0,2}?"
    r"(?:birthday|birthdate|birth|dob|card|cards|account|accounts|balance|social|visa|last four|last 4)\b",
    r"(?<!gave me )(?<!\bto )(?<!\bat )\bher (?:\w+ ){0,2}?(?:phone|number|cell|mobile|address|email|name|details|"
    r"info|information|pin|password)\b",
    r"\b(?:she|he)(?:'s| is| was) born\b",
]
# The caller is talking about, or for, someone else. ``@`` stands for the customer's name.
_THIRD_PARTY = [
    rf"\b(?:calling|i called|phoning|here|asking|inquiring|enquiring|checking|speaking|talking|"
    rf"acting|reaching out)(?: in)?(?: \w+)? (?:about|for|regarding|concerning|on behalf of) "
    rf"(?:(?:an? |the )?(?:\w+ )?{_KIN_RE}|{_MY_KIN}|her|him|them|someone|somebody|@)(?!\w)",
    rf"\bcheck(?:ing)?(?: up)? on (?:{_MY_KIN}|her|him|them|@)(?!\w)",
    r"\bon behalf of\b|\bon (?:her|his|their|@'s) behalf\b|\bpower of attorney\b",
    r"\b(?:guardian|executor|conservator|caretaker)\b|\b(?:translating|interpreting) for\b",
    rf"\b(?:i'm|i am|this is|it's|it is|as|speaking is|here is|here's) (?:\w+ )?(?:@'s|her|his|their|the) "
    rf"(?:\w+ )?{_KIN_RE}\b",
    rf"\b(?:her|his) (?:\w+ )?{_KIN_RE} (?:here|speaking|calling)\b",
    rf"\b(?:with|beside|next to) {_MY_KIN} (?:right )?(?:here|now)\b|\b(?:here|sitting) with {_MY_KIN}\b",
    rf"\b{_MY_KIN} (?:asked|wants|wanted|needs|needed|told|got) me to (?:call|check|find|get|ask|look)\b",
    r"\b(?:not|isn't) (?:really |actually )?@(?!\w)",
    r"\b(?:account holder|cardholder|customer|client|patient)(?:'s name)? is (?!me\b|the\b|not\b)",
    rf"(?<!\w)@ (?:is |she's |he's |who's |who is ){_MY_KIN}\b|\b{_MY_KIN} @(?!\w)",
    r"(?<!\w)@ (?:is )?(?:here|sitting|standing|right here) (?:with|next|beside)\b",
    r"(?<!\w)@(?:'s|s'|s)(?!\w)",
]
# "She's my mother": third party too, unless it explains who a payee is.
_KIN_OF_MINE = (
    rf"(?:\b(?:she's|he's|that's|who's|they're)|\w (?:is|was|are)) (?:also |actually )?{_MY_KIN}\b"
)
# Someone else's details or words: they don't count here or in the next turn, but by
# themselves they don't make the caller a third party (a scam victim quotes the scammer).
_HEARSAY = [
    r"\b(?:his|their) (?:\w+ ){0,2}?(?:phone|number|cell|mobile|address|email|name|details|info|information)\b",
    r"\bgave me her\b",
    r"\byour (?:\w+ ){0,2}?(?:birthday|birth|dob|card|account|phone|number|last four|last 4)\b",
    r"\b(?:she|he|they)(?: just)? (?:says|said|told|tells|gave|read|reads|wrote)\b",
    rf"\b{_MY_KIN} (?:was|is) born\b",
]

_FRAME = re.compile(  # "my name is ___": the speaker says who they are
    r"(?:^|\s)(?:my (?:(?:full|legal|first|last|actual|real) )*name(?:'s| is)|i'm|im|i am|this is(?: she| he)?|"
    r"you're (?:speaking|talking) (?:to|with)|you are (?:speaking|talking) (?:to|with)|call me)$"
)
# Also answers "what's her name?", so not enough once someone else is being discussed.
_SOFT_FRAME = re.compile(r"(?:^|\s)(?:it's|its|it is|the name(?:'s| is))$|^name(?:'s| is)$")
_QUOTING = set(
    "say says said saying tell tells told telling if whether pretend pretending think thinks "
    "thought that claiming claims claimed heard".split()
)
_LEAD = _HESITATION | set(
    "hi hello hey yes yeah yep yup sure okay ok well good morning afternoon evening there oh so "
    "right correct of course certainly please thanks thank you ma'am sir absolutely again and lulu".split()
)
_SAID_AS_SELF = {"speaking", "here", "calling"}
_NOT_A_SURNAME = (
    _LEAD | _SAID_AS_SELF | _KIN | {"i", "i'm", "i'd", "i've", "my", "the", "from", "born", "date"}
)

# What a number is, by the nearest of these words around it.
_TOPIC = {
    **dict.fromkeys(["card", "cards", "visa", "mastercard", "debit", "credit", "plastic"], "card"),
    **dict.fromkeys(["account", "accounts", "checking", "savings", "wallet"], "account"),
    **dict.fromkeys(["phone", "cell", "mobile", "telephone", "landline"], "phone"),
    **dict.fromkeys(["code", "passcode", "otp"], "code"),
    **dict.fromkeys(["birthday", "birthdate", "birth", "born", "dob"], "dob"),
    **dict.fromkeys(
        ["reference", "ref", "case", "ticket", "confirmation", "order", "invoice", "claim", "zip", "zipcode",
         "postcode", "badge", "id", "employee", "extension", "ext", "policy", "tracking", "apartment", "apt",
         "unit", "suite", "room", "flight", "cheque", "social", "ssn", "security", "pin", "year",
         "transaction", "receipt", "license", "passport", "routing", "member"],
        "other",
    ),
}  # fmt: skip
_TAIL_WORDS = {"end", "ends", "ending", "ended", "last", "digits"}  # "ending in", "the last four"
_MONEY_WORDS = set(
    "send sending sent transfer transferring transferred pay paying paid payment charge charged "
    "charges cost costs move moving moved withdraw withdrew withdrawal dispute owe owed amount "
    "limit worth bail fee price refund refunded deposit deposited spend spent wire wired bill "
    "billed borrow lend give balance total purchase took taken lost".split()
)
_AMOUNT_VERBS = set(
    "send transfer pay move withdraw wire deposit sending paying transferring".split()
)
_NOT_MONEY = set(
    "percent people times years year days day hours hour minutes minute seconds weeks week months "
    "month miles points street avenue road steps shares tokens of".split()
)
_STREET = set(
    "street st avenue ave road rd drive dr lane ln boulevard blvd court ct way place terrace".split()
)

_NEW_CONTACT = {
    "phone": r"\bnew (?:\w+ )?(?:number|phone number|cell|mobile)\b|"
    r"\b(?:change|changed|changing|update|updating|switch|switched) (?:\w+ ){0,3}?(?:number|phone|cell|mobile)\b",
    "email": r"\bnew (?:\w+ )?e?-?mail\b|\b(?:change|changed|changing|update|updating) (?:\w+ ){0,3}?e?-?mail\b",
    "address": r"\bnew (?:\w+ )?(?:address|place|house|apartment|home)\b|\b(?:i|we|i've|we've|i'm|just) (?:\w+ )?"
    r"(?:moved|moving|relocated)\b|\b(?:change|changed|changing|update|updating) (?:\w+ ){0,3}?address\b",
}  # fmt: skip
_OLD_CONTACT = r"\b(?:old|current|existing|previous|on file)\b"


@dataclass
class CallContext:
    """What one speaker's earlier turns, and the question they answer, established.

    Pass the same object to every ``link_update`` of a speaker; it is updated in place.
    """

    third_party: bool = False  # the caller is someone else: only an explicit self-ID counts again
    hearsay: bool = False  # the last turn quoted someone else's details
    topic: str | None = None  # what the last turn's numbers were about ("card", "dob", ...)
    new_contact: frozenset = frozenset()  # contact details the last turn announced as new
    identified: bool = False  # the speaker has said, for themselves, the customer's name
    claimed_name: bool = False  # the last turn gave the customer's name as the speaker's own
    retract: bool = False  # this turn shows earlier factors were not the speaker's own
    prompt: str | None = None  # what the other side last said

    def ask(self, text: str):
        """The other side's words, which this speaker's next turn answers."""
        self.prompt = text


class _Turn:
    """A turn's original words, with what each regex needs to find its way back to them."""

    def __init__(self, words: list[str]):
        self.words = [w.replace("’", "'") for w in words]
        # unresolved masks and gaps become a word nothing matches
        self.norm = [
            "\x00" if not w or "[" in w else w.lower().strip(' .,?!;:"()*\u2026') or "\x01"
            for w in self.words
        ]
        self.text, self._starts = "", []
        for i, n in enumerate(self.norm):  # " |" after a sentence: no pattern reads across it
            self._starts.append(len(self.text))
            self.text += n + (" | " if self.stops(i) else " ")
        self.text = self.text.rstrip(" |")

    def __len__(self):
        return len(self.words)

    def known(self, start: int, end: int) -> bool:
        return all(n != "\x00" for n in self.norm[start:end])

    def raw(self, start: int, end: int) -> str:
        return " ".join(self.words[start:end])

    def find(self, pattern: str) -> list[int]:
        """Word index of each match."""
        out = []
        for m in re.finditer(pattern, self.text):
            at = m.start() + (len(m.group()) - len(m.group().lstrip()))
            out.append(max(i for i, s in enumerate(self._starts) if s <= at))
        return out

    def stops(self, i: int) -> bool:
        """Word ``i`` ends a sentence ("Ms." doesn't)."""
        word = self.words[i].rstrip("\"'")
        if word.endswith(("...", "\u2026")) or self.norm[i] in (*_HONORIFICS, "st"):
            return False
        return word.endswith((".", "?", "!"))

    def sentence(self, i: int) -> tuple[int, int]:
        a = b = min(i, len(self) - 1)
        while a > 0 and not self.stops(a - 1):
            a -= 1
        while b < len(self) - 1 and not self.stops(b):
            b += 1
        return a, b + 1

    def breaks(self, i: int) -> bool:
        """Any punctuation after word ``i`` (or nothing after it)."""
        return i + 1 >= len(self) or self.words[i].endswith((".", ",", "?", "!", ";", ":"))


def _aligned_words(spans, originals, words, offset) -> tuple[list[str], int]:
    """The turn's original words and the stream position of the first one.

    Masked words are filled from the spans' originals where the word counts agree;
    without ``words`` the turn is whatever the spans cover, with unknown gaps.
    """
    texts = []
    for i, span in enumerate(spans):
        text = span.get("text", "")
        if isinstance(originals, dict):
            text = originals.get(text) or text
        elif originals and i < len(originals):
            text = originals[i] or ""
        texts.append(text)
    if words is None:
        offset = min((s["start"] for s in spans), default=0)
        out = [""] * (max((s["end"] for s in spans), default=0) - offset)
    else:
        out = list(words)
    for span, text in sorted(zip(spans, texts), key=lambda st: st[0]["end"] - st[0]["start"]):
        lo, hi = span["start"] - offset, span["end"] - offset
        parts = text.split()
        if "[" in text or not parts or lo < 0 or hi > len(out):
            continue
        if len(parts) != hi - lo:
            if words is not None or any(out[lo:hi]):
                continue
            parts = [text] + [" "] * (hi - lo - 1)  # keep it as one piece
        for k, part in enumerate(parts):
            if not out[lo + k] or "[" in out[lo + k]:
                out[lo + k] = part
    return out, offset


def link_update(
    spans: list[dict],
    originals: list[str | None] | dict[str, str] | None,
    profile: dict,
    speaker: str | None = None,
    words: list[str] | None = None,
    offset: int = 0,
    context: CallContext | None = None,
) -> list[Link]:
    """One Link per phrase from an Arc update's (overlapping) spans.

    ``originals`` is either a list parallel to ``spans`` or a ``{mask: original}`` dict
    (from ``PiiVault``); None means span texts are already originals. ``words`` are the
    turn's original words, one per stream position from ``offset``; with them, values Arc
    missed or mistyped are read from the words themselves, and identity links say whether
    the speaker meant themselves (``claim``). Without words nothing is a claim.
    ``context`` carries what earlier turns established.
    """
    ctx = context if context is not None else CallContext()
    words_given = words is not None
    words, offset = _aligned_words(spans, originals, words, offset)
    turn = _Turn(words)
    items = []  # (start, end, hint, score, mask), in turn positions
    for span in spans:
        hint = _hint_for(span.get("type", ""))
        lo, hi = span["start"] - offset, span["end"] - offset
        if hint is not None and 0 <= lo < hi <= len(turn):
            items.append((lo, hi, hint, span.get("score", 0.0), span.get("text", "")))
    linker = _TurnLinker(turn, items, profile, ctx, words_given)
    links = linker.run()
    for lk in links:
        lk["start"] += offset
        lk["end"] += offset
    return links


class _TurnLinker:
    def __init__(
        self, turn: _Turn, items: list[tuple], profile: dict, ctx: CallContext, spoken: bool
    ):
        self.turn, self.items, self.profile, self.ctx = turn, items, profile, ctx
        self.spoken = spoken  # the real words are known, so claims can be judged
        self.full = _name_tokens(profile["customer"]["name"])
        self.used = [False] * len(turn)
        self.links: list[Link] = []
        prompt = (ctx.prompt or "").lower().replace("’", "'")
        self.asks_self = bool(
            re.search(r"\b(?:who am i|who is this|who's this|who's calling|who is calling|your (?:\w+ )?name)\b|"
                      r"\bam i speaking (?:to|with)\b", prompt))  # fmt: skip
        self.asks_other = bool(
            re.search(r"\b(?:her|his|their|account holder's|customer's) (?:\w+ ){0,3}(?:name|birth|birthday|card|phone|"
                      r"number|digits)\b|\b(?:calling|call) (?:about|for|on behalf)\b|\bname (?:is )?on the account\b|"
                      r"\bwhose account\b|\bwho is the account holder\b", prompt)) and not self.asks_self  # fmt: skip
        asked = [
            (m.start(), _TOPIC[m.group()])
            for m in re.finditer(r"[a-z]+", prompt)
            if m.group() in _TOPIC
        ]
        self.topic = asked[-1][1] if asked else ctx.topic  # what a bare number answers
        here = {_TOPIC[n] for n in turn.norm if n in _TOPIC}
        if self.topic is None and here == {"card"}:  # "Is it 7712? The card, I mean."
            self.topic = "card"
        self.new_contact = {k for k, rx in _NEW_CONTACT.items() if re.search(rx, turn.text)}
        if re.search(
            r"\b(?:update|change) (?:it|that)\b", turn.text
        ):  # "It's 415 ..., please update it"
            self.new_contact |= set(_NEW_CONTACT)
        if not re.search(_OLD_CONTACT, turn.text):
            self.new_contact |= ctx.new_contact

    def run(self) -> list[Link]:
        self._contacts()
        self._dates()
        self._numbers()
        self._names()
        self._claims()
        taken = {lk["field"] for lk in self.links if lk["field"]}
        if not (
            self.ctx.third_party or self.cues
        ):  # else "my mom" is the caller's, not the customer's
            for lk in link_relations(self.turn.words, self.profile):
                if lk["field"] not in taken and not any(
                    o["start"] <= lk["start"] < o["end"] for o in self.links
                ):
                    self.links.append(lk)
        self.links.sort(key=lambda lk: lk["start"])
        self._carry()
        return self.links

    # -- shared helpers

    def _hits(self, start: int, end: int, *hints: str) -> list[tuple]:
        return [
            it
            for it in self.items
            if it[0] < end and start < it[1] and (not hints or it[2] in hints)
        ]

    def _add(self, start: int, end: int, value: dict | None):
        if value is None:
            return
        over = self._hits(start, end)
        mask = next((it[4] for it in over if _is_mask(it[4])), None)
        score = max((it[3] for it in over), default=0.9)  # read from the words alone
        self.links.append(_make_link(start, end, value, score, mask))
        self.used[start:end] = [True] * (end - start)

    def _groups(self, *hints: str) -> list[tuple[int, int]]:
        """Overlapping spans of these kinds as single phrases."""
        out: list[tuple[int, int]] = []
        for lo, hi in sorted((it[0], it[1]) for it in self.items if it[2] in hints):
            if out and lo < out[-1][1]:
                out[-1] = (out[-1][0], max(hi, out[-1][1]))
            else:
                out.append((lo, hi))
        return out

    def _topic_at(self, start: int, end: int) -> str | None:
        """What the number at [start, end) is, by the nearest telling word in its sentence."""
        norm = self.turn.norm
        a, b = self.turn.sentence(start)
        tail = False
        for i in range(start - 1, max(a, start - 12) - 1, -1):
            if norm[i] in _TOPIC:
                return _TOPIC[norm[i]]
            tail = tail or norm[i] in _TAIL_WORDS
        if tail:  # "it ends in ...": whatever is being discussed, a card by default
            return self.topic if self.topic in ("account", "phone") else "card"
        for i in range(end, min(b, end + 6)):
            if norm[i] in _TOPIC:
                return _TOPIC[norm[i]]
        return None

    # -- values

    def _contacts(self):
        t = self.turn
        for lo, hi in self._groups("email"):
            if t.known(lo, hi):
                self._contact(lo, hi, "email", _resolve_email(t.raw(lo, hi), self.profile))
        for lo, hi in self._spoken_emails():
            if t.known(lo, hi) and not any(self.used[lo:hi]):
                self._contact(lo, hi, "email", _resolve_email(t.raw(lo, hi), self.profile))
                self.used[lo:hi] = [True] * (hi - lo)
        street = _tokens(self.profile["customer"].get("address", "").split(",")[0])[1:2]
        i = 0
        while i < len(t):
            # a number, then a street: "eighty eight Alder Street", "12 Pine Road"
            j = i
            while (
                j < len(t)
                and _numeric_like(t.norm[j])
                and t.norm[j] not in ("a", "and")
                and j - i < 6
            ):
                j += 1
            named = j > i and j < len(t) and (
                [t.norm[j]] == street or any(n in _STREET for n in t.norm[j + 1 : j + 3]) and t.norm[j].isalpha()
                and not t.breaks(j) and t.norm[j] not in _CURRENCY
            )  # fmt: skip
            if named and t.known(i, j + 1) and not self.used[i]:
                end = j + 1
                while end < len(t) and t.norm[end] in _STREET and not t.breaks(end - 1):
                    end += 1
                over = self._hits(i, end, "address")
                if over or [t.norm[j]] == street or self._address_talk(i):
                    hi = max([end] + [it[1] for it in over])
                    text = t.raw(i, hi if t.known(i, hi) else end)
                    self._contact(i, hi, "address", _resolve_address(text, self.profile))
                self.used[i:end] = [True] * (end - i)
                j = end
            i = max(j, i + 1)

    def _spoken_emails(self) -> list[tuple[int, int]]:
        """Emails Arc gave no span for: "m.lopez@example.com", "m dot lopez at example dot com"."""
        n, out = self.turn.norm, []
        for i, w in enumerate(n):
            if re.fullmatch(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+", w):
                out.append((i, i + 1))
            elif w == "at" and 0 < i < len(n) - 3 and n[i + 2] == "dot":
                lo, hi = i - 1, i + 4
                while lo > 1 and n[lo - 1] == "dot":
                    lo -= 2
                while hi < len(n) - 1 and n[hi] == "dot":
                    hi += 2
                out.append((lo, hi))
        return out

    def _address_talk(self, i: int) -> bool:
        a, b = self.turn.sentence(i)
        return bool({"address", "live", "living", "moved"} & set(self.turn.norm[a:b]))

    def _contact(self, lo: int, hi: int, kind: str, value: dict | None):
        new = kind in self.new_contact
        told = re.findall(
            r"\b(?:new|old|current|existing|previous|on file)\b", " ".join(self._before(lo))
        )
        if told:  # "my old number is ... and my new number is ..."
            new = told[-1] == "new"
        if value and new:
            shown = value["display"].split(" · ")[0]
            value = {
                "kind": kind,
                "status": "info",
                "display": f"{shown} · new {kind}",
                "field": None,
            }
        self._add(lo, hi, value)

    def _dates(self):
        t, century = self.turn, _century(self.profile)
        for i, w in enumerate(t.words):
            if t.norm[i] != "\x00" and not self.used[i] and (d := _written_date(w, century)):
                self._date(i, i + 1, d)
        toks, at = [], []  # tokens and the word each comes from
        for i, w in enumerate(t.words):
            for tok in _tokens(w) if t.norm[i] not in ("\x00", *_HESITATION) else ["\x00"]:
                if t.norm[i] not in _HESITATION:
                    toks.append(tok)
                    at.append(i)
        for k, tok in enumerate(toks):
            if tok in _MONTHS and not self.used[at[k]] and (found := _date_at(toks, k, century)):
                lo, hi, parsed = found
                self._date(at[lo], at[hi - 1] + 1, parsed)
        for lo, hi in self._groups("date", "dob"):  # "today", "last night"
            text = t.raw(lo, hi)
            if not any(self.used[lo:hi]) and t.known(lo, hi) and not _numeric_like(text):
                if not any(n in _MONTHS or n[:1].isdigit() for n in t.norm[lo:hi]):
                    self._add(lo, hi, _resolve_date("date", text, self.profile))

    def _date(self, lo: int, hi: int, parsed: tuple):
        is_dob = bool(self._hits(lo, hi, "dob")) or self._topic_at(lo, hi) == "dob" or (
            self._topic_at(lo, hi) is None and self.topic == "dob"
        )  # fmt: skip
        self._add(lo, hi, _date_value(parsed, is_dob, self.profile))

    def _runs(self) -> list[tuple[int, int]]:
        """Stretches of number words: "four four uh one two", "nine hundred and fifty dollars"."""
        t = self.turn

        def numeric(i):
            return (i < len(t) and not self.used[i] and t.norm[i] != "\x00"
                    and t.norm[i] not in ("a", "and") and _numeric_like(t.words[i]))  # fmt: skip

        runs, i = [], 0
        while i < len(t):
            starts = numeric(i) or (
                t.norm[i] == "a" and i + 1 < len(t) and t.norm[i + 1] in _SCALES
            )
            if not starts or (t.norm[i] in ("oh", "o") and t.breaks(i)):
                i += 1
                continue
            j = i + 1
            while j < len(t) and not t.stops(j - 1):
                prev, gap = t.norm[j - 1], j
                if t.norm[gap] in _HESITATION | {"and", "dash"}:
                    gap += 1
                if t.norm[j] == "and" and prev not in (*_SCALES, *_CURRENCY):
                    break
                if not numeric(gap):
                    break
                if prev in _CURRENCY or t.words[j - 1].startswith("$"):
                    k = gap  # past the currency only for "... and twelve cents"
                    while numeric(k) and t.norm[k] not in _CURRENCY:
                        k += 1
                    if not (k < len(t) and t.norm[k] in ("cent", "cents") and k > gap):
                        break
                    j = k
                j = max(gap, j) + 1
            runs.append((i, j))
            i = j
        return runs

    def _numbers(self):
        t = self.turn
        for i, w in enumerate(t.norm):  # "C-20418", written as one word
            if not self.used[i] and re.fullmatch(r"c-?\d{5}", w):
                self._add(i, i + 1, _resolve_id("customer.id", w, self.profile))
                self.used[i] = True
        for lo, hi in self._runs():
            text = " ".join(
                "" if n in ("dash",) else w for w, n in zip(t.words[lo:hi], t.norm[lo:hi])
            )
            money = self._amount(lo, hi, text)
            if money:
                self._add(lo, money[0], money[1])
                continue
            value, kind = self._digits(lo, hi, text)
            if kind:
                self._contact(lo, hi, kind, value)
            else:
                self._add(lo, hi, value)

    def _amount(self, lo: int, hi: int, text: str) -> tuple[int, dict] | None:
        """An amount, also where Arc heard none: "two hundred dollars", "pay fifteen hundred"."""
        t, toks = self.turn, _number_tokens(text)
        if all(x in _CURRENCY for x in toks):
            return None
        end = hi
        if not any(x in _CURRENCY or x == "grand" for x in toks):
            follow = t.norm[hi : hi + 2] if hi and not t.stops(hi - 1) else []
            cur = next(
                (
                    n
                    for k, n in enumerate(follow)
                    if n in _CURRENCY and (k == 0 or follow[0] in ("in", "us"))
                ),
                None,
            )
            if cur:
                text = f"{text} {cur}"
            elif self._money_talk(lo, hi, toks):
                text = f"{text} dollars"
            else:
                return None
        value = _resolve_money(text, self.profile)
        return (end, value) if value else None

    def _money_talk(self, lo: int, hi: int, toks: list[str]) -> bool:
        """A number without a currency that is an amount all the same."""
        t = self.turn
        a, b = t.sentence(lo)
        if (
            hi < len(t)
            and t.norm[hi] in _NOT_MONEY
            or self._topic_at(lo, hi) in ("other", "code", "dob")
        ):
            return False
        if any(x in _SCALES for x in toks):
            return bool(_MONEY_WORDS & set(t.norm[a:b]))
        # "send 200 to Jake", "send my brother 200"; four digits need the verb right before
        back = 1 if len(spoken_digits(" ".join(toks)) or "") == 4 else 3
        return bool(_AMOUNT_VERBS & set(t.norm[max(a, lo - back) : lo]))

    def _digits(self, lo: int, hi: int, text: str) -> tuple[dict | None, str | None]:
        profile = self.profile
        hints = {it[2] for it in self._hits(lo, hi)}
        near = self._topic_at(lo, hi)
        topic = near or self.topic
        toks = [x for x in _tokens(text) if x not in _HESITATION]
        about_dob = topic == "dob" or "dob" in hints
        parsed = _numeric_date(toks, _century(profile), digitwise=about_dob)
        if parsed and near not in ("card", "phone", "code", "other", "account"):
            on_file = profile["customer"].get("dob") == "{:04d}-{:02d}-{:02d}".format(*parsed)
            if about_dob or on_file or "date" in hints or len(toks) < 6:
                return _date_value(parsed, about_dob, profile), None
        digits = spoken_digits(text)
        if not digits or topic == "dob":
            return None, None
        if len(digits) == 5 and (field := self._five(lo)):
            return _resolve_id(
                field, digits, profile
            ), "address" if field == "customer.zip" else None
        if len(digits) in (10, 11):
            a, _ = self.turn.sentence(lo)
            said_phone = any(_TOPIC.get(w) == "phone" for w in self.turn.norm[max(a, lo - 12) : lo])
            if near in ("other", "card") or (near == "account" and not said_phone):
                return None, None  # "the phone on the account is ..." is still a phone
            return _resolve_digits("phone", text, profile), "phone"
        if 12 <= len(digits) <= 19:
            return (None if near == "other" else _resolve_digits("card", text, profile)), None
        if len(digits) == 4:
            return self._four(lo, hi, text, toks, near, hints), None
        # a code: read out one by one, or asked for
        if (
            5 <= len(digits) <= 8
            and topic in (None, "code")
            and (near == "code" or hints or self.topic == "code")
        ):
            return _resolve_digits("id", text, profile), None
        if (
            5 <= len(digits) <= 8
            and near is None
            and hints & {"id", "phone", "card"}
            and topic != "other"
        ):
            return _resolve_digits("id", text, profile), None
        return None, None

    def _five(self, lo: int) -> str | None:
        """Which five-digit detail a number is, by the words before it or the question."""
        a, _ = self.turn.sentence(lo)
        for said in (
            self.turn.norm[max(a, lo - 8) : lo],
            re.findall(r"[a-z]+", (self.ctx.prompt or "").lower()),
        ):
            for w in reversed(
                [w for w in said if w not in ("code", "id", "number")]
            ):  # "zip code", "customer ID"
                if w in FIVE_DIGITS:
                    return FIVE_DIGITS[w]
                if w in _TOPIC and _TOPIC[w] != "other":
                    return None
        return None

    def _four(self, lo, hi, text, toks, near, hints) -> dict | None:
        """Four digits: a card, an account, or none of our business."""
        t = self.turn
        a, b = t.sentence(lo)
        if near in ("phone", "other", "code", "dob"):
            return None
        before = t.norm[lo - 1] if lo > a else ""
        if _MONEY_WORDS & set(t.norm[a:b]) and before in (
            "for",
            "of",
            "about",
            "around",
            "was",
            "is",
            "costs",
        ):
            if near is None or not (_TAIL_WORDS | {"number"}) & set(t.norm[max(a, lo - 5) : lo]):
                return None  # "a charge for forty four twelve"
        if near is None and before in _MONEY_WORDS:
            return None  # "I spent forty four twelve"
        if near is None and self.topic in ("phone", "other", "code"):
            return None
        year = toks[0] in ("nineteen", "twenty") or (len(toks) == 1 and toks[0][:2] in ("19", "20"))
        if near is None and year and "card" not in hints:
            return None
        if near == "card" or (near is None and (self.topic == "card" or "card" in hints)):
            return _resolve_digits("card", text, self.profile)
        value = _resolve_digits("id", text, self.profile)
        if (
            near == "account"
            or "id" in hints
            or (value and value["status"] == "verified" and len(t) <= 6)
        ):
            return value
        return value if value and value["status"] == "verified" and hints else None

    # -- names

    def _names(self):
        t = self.turn
        pieces = []  # person phrases, as Arc heard them plus the names on file it missed
        for lo, hi in self._groups("person"):
            if t.known(lo, hi) and not any(self.used[lo:hi]):
                pieces.append((lo, hi))
        for i in range(len(t)):
            j, seen = i, []
            while j < len(t) and len(seen) < len(self.full) and t.norm[j] != "\x00":
                if t.norm[j] not in _HESITATION or not seen:
                    seen += _name_tokens(t.norm[j])
                    if seen != self.full[: len(seen)]:
                        break
                j += 1
            if seen == self.full:  # with any part of it Arc did hear
                over = [p for p in pieces if p[0] < j and i < p[1]]
                pieces = [p for p in pieces if p not in over]
                pieces.append((min([i, *(p[0] for p in over)]), max([j, *(p[1] for p in over)])))
        pieces = self._join(sorted(pieces))
        self.persons = []  # (start, end, value), noise included: who is being named
        for lo, hi in pieces:
            value = _resolve_person(t.raw(lo, hi), self.profile)
            if value:
                self.persons.append((lo, hi, value))
        for lo, hi in self._groups("org", "place", "person"):
            if (
                any(self.used[lo:hi])
                or not t.known(lo, hi)
                or any(p[0] < hi and lo < p[1] for p in self.persons)
            ):
                continue
            value = _resolve_org(t.raw(lo, hi), self.profile)
            if value and value["kind"] in ("person", "payee") and value["status"] != "unknown":
                self.persons.append((lo, hi, value))
            elif value and not self._noise(lo, hi, value):
                self._add(lo, hi, value)

    def _join(self, pieces: list[tuple[int, int]]) -> list[tuple[int, int]]:
        """ "Maria, uh, Lopez" and "Maria here, Maria Lopez" are one name said once."""
        t, out = self.turn, []
        for lo, hi in pieces:
            if out:
                a, b = out[-1]
                gap = t.norm[b:lo]
                toks = _name_tokens(" ".join(t.norm[a:b])) + _name_tokens(" ".join(t.norm[lo:hi]))
                filler = all(
                    g in _HESITATION | _LEAD | {"here", "speaking"} or len(g) == 1 for g in gap
                )
                halves = (
                    _name_tokens(" ".join(t.norm[a:b])) == self.full
                    or _name_tokens(" ".join(t.norm[lo:hi])) == self.full
                )
                split = any(t.stops(i) for i in range(b - 1, lo))
                owned = t.norm[b - 1].endswith(("'s", "s'"))
                if filler and not owned and "\x00" not in gap:
                    same = _is_customer_name(toks, self.full) and (
                        not split or halves or len(gap) > 1
                    )
                    last = toks[-1]
                    other = (len(toks) == 2 and toks[0] == self.full[0] and last not in self.full and not split
                             and (not gap and not t.breaks(b - 1) or any(g in _HESITATION for g in gap))
                             and _resolve_person(last, self.profile)["status"] == "unknown")  # fmt: skip
                    if same or other:
                        out[-1] = (a, hi)
                        continue
            out.append((lo, hi))
        return out

    def _noise(self, lo: int, hi: int, value: dict) -> bool:
        """Links that tell the screen nothing: a stray word, a place, the bank itself."""
        field = value.get("field") or ""
        if field in ("bank.name", "bank.app"):
            return True
        if value["status"] != "unknown":
            return False
        toks = [x for x in _tokens(self.turn.raw(lo, hi)) if x not in _STOP]
        places = [it for it in self.items if it[2] == "place" and it[0] < hi and lo < it[1]]
        return len(toks) < 2 or bool(places) or bool(set(toks) & _GENERIC)

    # -- who is it about

    def _claims(self):
        """Mark identity links as the speaker's own or a mention; note third parties."""
        t, ctx = self.turn, self.ctx
        first, last = re.escape(self.full[0]), re.escape(self.full[-1])
        name = rf"(?:(?:ms|mrs|miss|mr) )?(?:{first}(?: \w+)? {last}|{first}|{last})"
        cues = [i for rx in _THIRD_PARTY for i in t.find(rx.replace("@", name))]
        for i in t.find(
            rf"(?<!\w){name} (?:{_KIN_RE}|{_IDENTITY})\b"
        ):  # "this is Maria Lopez account"
            end = next(k for k in range(i, len(t)) if re.fullmatch(rf"{first}|{last}", t.norm[k]))
            while end + 1 < len(t) and t.norm[end + 1] in (*_HESITATION, self.full[-1]):
                end += 1
            if not t.breaks(end):  # but "I'm Maria Lopez, card 4412"
                cues.append(i)
        hearsay = [i for rx in _HEARSAY for i in t.find(rx)]
        kin_named = bool(t.find(rf"\b{_MY_KIN}(?:'s|s)?\b"))
        theirs = [i for rx in _SOMEONE_ELSES for i in t.find(rx)]
        if ctx.identified and kin_named:
            hearsay += theirs
        else:
            cues += theirs
        payee = any(v["kind"] == "payee" for _, _, v in self.persons)
        customer = any((v["field"] or "").startswith("customer") for _, _, v in self.persons)
        if customer or not payee:
            cues += t.find(_KIN_OF_MINE)
        for i in t.find(rf"(?<!\w){name} {_MY_KIN}\b"):
            # "Maria Lopez, my mother, ..." but not "this is Maria Lopez, my husband died"
            kin = next(k for k in range(i, len(t)) if (_tokens(t.norm[k]) or [""])[0] in _KIN)
            if t.breaks(kin) or not _FRAME.search(" ".join(self._before(i))):
                cues.append(i)

        others = []  # "My name is Jake": the speaker is someone else
        for lo, hi, v in self.persons:
            framed = self._framed(lo, hi)
            if v["kind"] in ("person", "payee") and not (v["field"] or "").startswith("customer"):
                if (
                    framed == "explicit"
                    and t.words[lo][:1].isupper()
                    and not t.norm[hi - 1].endswith("'s")
                ):
                    if not (v["status"] == "unknown" and _tokens(t.norm[lo])[:1] == ["lulu"]):
                        others.append(lo)
        cues = sorted(cues + others)

        own_id = None  # where the speaker last said, for themselves, the customer's name
        for lo, hi, v in self.persons:
            claim = None
            if v["field"] == "customer.name":
                claim = "mention"
                if self._is_self(lo, hi, cues):
                    claim = "self"
                    own_id = lo if v["status"] == "verified" else own_id
            introduced = lo in others  # "This is David": who is on the line is worth showing
            if v["status"] == "unknown":
                said = _name_tokens(t.raw(lo, hi))
                if (len(said) < 2 and not introduced) or all(len(x) == 1 for x in said):
                    continue
            self._add(lo, hi, v)
            if claim:
                self.links[-1]["claim"] = claim

        last_id = own_id if own_id is not None else -1
        if own_id is None and not ctx.identified:
            # naming the account holder without being them: "I have a patient, Maria Lopez"
            cues = sorted(cues + [lk["start"] for lk in self.links if lk["field"] == "customer.name"
                                  and lk["status"] == "verified"])  # fmt: skip
        after = [c for c in cues if c > last_id]
        blocked = bool(after) or (own_id is None and (ctx.third_party or self.asks_other))
        for lk in self.links:
            account = (lk["field"] or "").startswith("accounts[")
            if (
                lk["field"] not in _SECOND_FIELDS
                and not account
                and not (lk["field"] or "").startswith("cards[")
            ):
                continue
            if lk["status"] not in ("verified", "mismatch") and not account:
                continue
            a, b = t.sentence(lk["start"])
            around = " ".join(t.norm[a : lk["start"]])
            own = re.search(rf"\bmy (?:\w+ ){{0,3}}?{_IDENTITY}\b", around)
            quoted = any(a <= h < b for h in hearsay) or (
                not own and (any(h > last_id for h in hearsay) or (ctx.hearsay and own_id is None))
            )
            other = blocked or quoted
            if lk["kind"] == "phone" and not own:  # "they called from ..."
                other = other or bool(
                    re.search(
                        r"\b(?:called|calling from|texted|call back|they|them|his|their)\b", around
                    )
                )
            lk["claim"] = "mention" if other or not self.spoken else "self"

        self.cues = after
        self.hearsay = bool(hearsay)
        self.own_id = own_id
        ctx.retract = bool(others) and own_id is None or bool(after and ctx.claimed_name) or (
            ctx.claimed_name and own_id is None and bool(_ABOUT_HER.match(t.text))
        )  # fmt: skip
        if ctx.retract:
            self.cues = after or [0]

    def _before(self, lo: int) -> list[str]:
        a, _ = self.turn.sentence(lo)
        return [
            n
            for n in self.turn.norm[a:lo]
            if n not in _HESITATION and n not in ("actually", "just", *_HONORIFICS)
        ]

    def _framed(self, lo: int, hi: int) -> str | None:
        """How the name at [lo, hi) is given: "explicit" self-ID, "soft" ("it's ...") or None."""
        t, before = self.turn, self._before(lo)
        lead = " ".join(before)
        for rx, how in ((_FRAME, "explicit"), (_SOFT_FRAME, "soft")):
            m = rx.search(lead)
            if m:
                intro = lead[: m.start()].split()
                mine = re.search(
                    r"\bi (?:already |just )?(?:said|told you)(?: that)?$", " ".join(intro)
                )
                if "if" in intro[-5:] or (set(intro[-3:]) & _QUOTING and not mine):
                    return None  # "she said my name is ...", "pretend I'm ..."
                return how
        after = t.norm[hi] if hi < len(t) else ""
        if list(t.norm[hi : hi + 3]) == ["is", "my", "name"] and set(before) <= _LEAD:
            return "explicit"  # "Maria Lopez is my name", not "... is my mother"
        inside = t.norm[hi - 1]
        if (after in _SAID_AS_SELF and not t.stops(hi - 1) or inside in _SAID_AS_SELF) and set(
            before
        ) <= _LEAD:
            _, b = t.sentence(min(hi, len(t) - 1))
            if not t.words[b - 1].endswith("?"):
                return "explicit"
        return None

    def _is_self(self, lo: int, hi: int, cues: list[int]) -> bool:
        """Does the speaker give the customer's name as their own?"""
        t, ctx = self.turn, self.ctx
        if not self.spoken or t.norm[hi - 1].endswith(("'s", "s'")):
            return False
        a, _ = t.sentence(lo)
        if any(c >= a for c in cues):  # said about someone else, here or right after
            return False
        rest = [k for k in range(hi, len(t)) if t.norm[k] not in _HESITATION | {"and", "so"}]
        if rest and t.norm[rest[0]] in _PRONOUN_NEXT:  # "Maria Lopez, she ..."
            if not t.stops(rest[0] - 1) or _ABOUT_HER.match(" ".join(t.norm[rest[0] :])):
                return False
        if hi < len(t) and not t.breaks(hi - 1):
            follow = t.norm[hi]
            if follow == "\x00" or (t.words[hi][:1].isupper() and follow not in _NOT_A_SURNAME):
                return False  # the name goes on: "Maria Lopez Ramirez"
        how = self._framed(lo, hi)
        if how == "explicit":
            return True
        if ctx.third_party or cues or self.asks_other:
            return False
        around = {x for k, n in enumerate(t.norm) if not lo <= k < hi for x in _tokens(n)}
        if around & (_KIN | {"she", "her", "him", "he"}):  # "... for my grandma. Maria Lopez."
            return False
        if how == "soft":
            return True
        if t.words[hi - 1].endswith("?") and not self.asks_self:
            return False
        if not set(self._before(lo)) <= _LEAD:
            return False
        others = [n for k, n in enumerate(t.norm) if not lo <= k < hi]
        if "please" in t.norm[hi:] and not self.asks_self:
            return False
        if all(n in _LEAD | _SAID_AS_SELF or len(n) == 1 for n in others):
            return True  # the name is the whole answer
        # "Maria Lopez, I lost my card"; "Maria Lopez, please" asks for her
        return self.asks_self or (
            t.breaks(hi - 1) and not {"please", "she", "he", "her", "him", "his"} & set(t.norm[hi:])
        )

    def _carry(self):
        """Leave what the next turn needs in the context."""
        t, ctx = self.turn, self.ctx
        if self.cues:
            ctx.third_party = True
        elif self.own_id is not None:
            ctx.third_party = False
        ctx.hearsay = self.hearsay
        if self.own_id is not None or ctx.retract:
            ctx.identified = not ctx.retract
        ctx.claimed_name = self.own_id is not None and not self.cues
        topics = [_TOPIC[n] for n in t.norm if n in _TOPIC]
        if any(lk["kind"] == "card" for lk in self.links):
            ctx.topic = "card"  # a second try at the same digits needs no "card" again
        else:
            ctx.topic = topics[-1] if topics else None
            if (
                ctx.topic == "other" and "number" not in t.norm
            ):  # "in case", "my ID": no number to come
                ctx.topic = None
        ctx.new_contact = frozenset(
            k for k, rx in _NEW_CONTACT.items()
            if re.search(rx, t.text) and not any(lk["kind"] == k for lk in self.links)
        )  # fmt: skip
        ctx.prompt = None


_SECOND_FIELDS = {
    "customer.dob",
    "customer.phone",
    "customer.email",
    "customer.address",
    "customer.zip",
    "customer.id",
}
_PRONOUN_NEXT = {"she", "he", "she's", "he's", "her", "his", "who", "who's"}
# "She asked me to call": after giving the name, it was someone else's.
_ABOUT_HER = re.compile(
    r"(?:and |no |well |but )*(?:she|he)(?:'s| is| was|) (?:in the|at the|sick|ill|asleep|sleeping|not|here|unable|"
    r"deaf|elderly|very|too|can't|cannot|couldn't|doesn't|(?:asked|wants|wanted|needs|authorized|let) me)\b"
)
_GENERIC = set(
    "department bank fraud support team branch police service services customer security gym "
    "hospital office company agent investigator".split()
)


def link_relations(words: list[str], profile: dict, offset: int = 0) -> list[Link]:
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
            value = _payee_link(hits[0], profile)
            links.append(_make_link(offset + i - 1, offset + i + 1, value, 1.0, None))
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
    if link.get("claim") == "mention" and status in ("verified", "mismatch", "known"):
        # Said about someone else: no hint of whether it matched, so it can't be fished for.
        return {
            "person": "the account holder was mentioned by name, not as the speaker",
            "card": "someone's card digits were given, not as the speaker's own",
            "date": "someone's date of birth was given, not as the speaker's own",
            "phone": "a phone number was given, not as the speaker's own",
            "email": "an email was given, not as the speaker's own",
            "address": "address details were given, not as the speaker's own",
            "account": "account details were given, not as the speaker's own",
        }.get(kind)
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
            "known": "the card on file was mentioned",
            "verified": "card digits match the card on file",
            "mismatch": "card digits do not match any card on file",
        }.get(status)
    if field in ("customer.id", "customer.zip"):
        noun = "customer ID" if field == "customer.id" else "ZIP code"
        return {
            "verified": f"the {noun} matches the one on file",
            "mismatch": f"the {noun} does not match the one on file",
            "info": f"a new {noun} was given",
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
            "info": f"a new {noun} was given",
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

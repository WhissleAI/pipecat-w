"""Checks what is being said against everything on file, while it is being said.

``Record`` is the customer's details as one list. ``Record.read(words)`` takes the open
sentence so far and says how far each detail has come: "phone: 6 of 10 digits match". It
holds no state, so a word speech recognition revises simply reads differently next time.

This is progress for the agent's screen, not a decision. Who is verified is settled on the
finished sentence, by ``linker`` (whose detail is it?) and ``verify``. Everything here works
on raw words, stays on this computer, and never goes to a language model.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .linker import (
    _CURRENCY,
    _HESITATION,
    _MONTHS,
    _NEW_CONTACT,
    _TENS,
    _TOPIC,
    FIVE_DIGITS,
    _century,
    _day_from,
    _is_numeric_token,
    _name_tokens,
    _tokens,
    _written_date,
    _year_at,
    link_relations,
    spoken_digits,
)

#: Digits heard with nothing to say what they are: shown only once this many match.
BLIND_DIGITS = 3
#: Letters of the email that must match when "email" wasn't said.
BLIND_LETTERS = 5


@dataclass(frozen=True)
class Detail:
    """One thing on file. ``need`` counts ``unit``s (digits, parts, letters)."""

    id: str  # the verification factor, or "payee" / "merchant"
    label: str
    value: str  # compared with, normalised
    shown: str  # for the agent's screen
    kind: str
    field: str
    unit: str = "digits"


def _digits(text: str) -> str:
    return re.sub(r"\D", "", text or "")


def details(profile: dict) -> list[Detail]:
    """The customer's record as a flat list of checkable details."""
    c = profile["customer"]
    year, month, day = c["dob"].split("-")
    names = ["", "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    out = [
        Detail(
            "name",
            "Full name",
            " ".join(_name_tokens(c["name"])),
            c["name"],
            "person",
            "customer.name",
            "names",
        ),
        Detail(
            "dob",
            "Date of birth",
            c["dob"],
            f"{names[int(month)]} {int(day)}, {year}",
            "date",
            "customer.dob",
            "parts",
        ),
    ]
    for i, k in enumerate(profile.get("cards", [])):
        shown = f"{k['brand']} ••{k['last4']}"
        out.append(
            Detail("card_last4", "Card digits", k["last4"], shown, "card", f"cards[{i}].last4")
        )
        if k.get("number"):
            out.append(
                Detail(
                    "card_last4",
                    "Card number",
                    _digits(k["number"]),
                    shown,
                    "card",
                    f"cards[{i}].last4",
                )
            )
    out.append(
        Detail(
            "phone",
            "Phone number",
            _digits(c.get("phone"))[-10:],
            c.get("phone", ""),
            "phone",
            "customer.phone",
        )
    )
    out.append(
        Detail(
            "email",
            "Email",
            c.get("email", "").lower(),
            c.get("email", ""),
            "email",
            "customer.email",
            "letters",
        )
    )
    out.append(
        Detail(
            "address",
            "Address",
            c.get("address", "").split(",")[0].lower(),
            c.get("address", ""),
            "address",
            "customer.address",
            "parts",
        )
    )
    out.append(
        Detail("zip", "ZIP code", c.get("zip", ""), c.get("zip", ""), "address", "customer.zip")
    )
    out.append(
        Detail(
            "customer_id",
            "Customer ID",
            _digits(c.get("id")),
            c.get("id", ""),
            "account",
            "customer.id",
        )
    )
    for i, a in enumerate(profile.get("accounts", [])):
        out.append(
            Detail(
                "account",
                "Account digits",
                a["last4"],
                f"{a['label']} ••{a['last4']}",
                "account",
                f"accounts[{i}].last4",
            )
        )
    return [d for d in out if d.value]  # fmt: skip


def page_details(profile: dict) -> list[dict]:
    """The record for the agent's screen: one row per factor."""
    rows: dict[str, dict] = {}
    for d in details(profile):
        shown = d.shown.split(" ")[-1] if d.id == "account" else d.shown
        row = rows.setdefault(d.id, {"id": d.id, "value": shown})
        if shown not in row["value"]:
            row["value"] += f", {shown}"
    return list(rows.values())


#: What a number is about -> the details it may be.
_ABOUT = {
    "card": {"card_last4"},
    "phone": {"phone"},
    "account": {"account"},
    "zip": {"zip"},
    "customer_id": {"customer_id"},
}


def _question(prompt: str | None) -> str:
    """The sentences of ``prompt`` that ask for something: "your account is safe" asks nothing."""
    said = re.split(r"(?<=[.?!])\s+", (prompt or "").lower())
    return " ".join(
        s
        for s in said
        if "?" in s or re.search(r"\b(?:tell|give|share|confirm|verify|need|read)\b", s)
    )


def _about(words: list[str]) -> str | None:
    """What these words say a number is: the last such word wins, but "code" in "zip code"
    and "ID" in "customer ID" belong to the word before."""
    topic, last = None, None
    for w in words:
        if not (last in FIVE_DIGITS and w in ("code", "id", "number")):
            topic = _topic_word(w) or topic
        last = w
    return topic


def _topic_word(word: str) -> str | None:
    if word in FIVE_DIGITS:
        return "zip" if FIVE_DIGITS[word] == "customer.zip" else "customer_id"
    return _TOPIC.get(word) or ("card" if word in ("ending", "ends", "digits") else None)


class Record:
    """The customer's details, and how far the words so far go towards each."""

    def __init__(self, profile: dict):
        self.profile = profile
        self.details = details(profile)
        self._by = {}
        for d in self.details:
            self._by.setdefault(d.id, []).append(d)
        self._names = [(_name_tokens(p["name"]), p) for p in profile.get("payees", [])]
        self._merchants = {_tuple(t["merchant"]): t for t in profile.get("transactions", [])}

    def read(
        self, words: list[str], prompt: str | None = None, new_contact=frozenset()
    ) -> list[dict]:
        """Progress on every detail these words touch. ``prompt``: the question they answer.

        Each item: ``id``, ``label``, ``have``, ``need``, ``unit``, ``state`` ("matching",
        "matched", "off"), ``start``/``end`` (word positions) and, once matched, the link fields.
        """
        words = [w.replace("’", "'") for w in words]
        text = " ".join(words).lower()
        new = set(new_contact) | {k for k, rx in _NEW_CONTACT.items() if re.search(rx, text)}
        asked = _about(re.findall(r"[a-z]+", _question(prompt)))
        found = [*self._name(words), *self._dob(words, asked), *self._numbers(words, asked),
                 *self._email(words), *self._address(words, text, prompt)]  # fmt: skip
        best: dict[str, dict] = {}
        for item in found:
            if item["id"] in new:
                continue  # "my new number is ...": not a claim about the one on file
            old = best.get(item["id"])
            if old is None or item["have"] >= old["have"] or old["state"] == "off":
                best[item["id"]] = item
        return list(best.values())

    def links(self, words: list[str], items: list[dict]) -> list[dict]:
        """Links for the words so far: details matched in full, payees, merchants, "my brother"."""
        out = [{"start": i["start"], "end": i["end"], "kind": i["kind"], "status": i["status"], "display": i["display"],
                "field": i["field"], "confidence": 0.9, "masked": ""} for i in items if i["state"] == "matched"]  # fmt: skip
        toks = [_tokens(w) for w in words]
        for k in range(len(words)):
            for name, p in self._names:
                if _run(toks, k, name):
                    out.append({"start": k, "end": k + len(name), "kind": "payee", "status": "known", "confidence": 0.9,
                                "display": f"{p['name']} · payee ({p.get('relation') or p.get('label')})",
                                "field": f"payees[{p['id']}]", "masked": ""})  # fmt: skip
            for name, t in self._merchants.items():
                if _run(toks, k, list(name)):
                    out.append({"start": k, "end": k + len(name), "kind": "merchant", "status": "known", "confidence": 0.9,
                                "display": f"{t['merchant']} · recent transaction", "field": f"transactions[{t['id']}]",
                                "masked": ""})  # fmt: skip
        taken = {lk["field"] for lk in out}
        return out + [lk for lk in link_relations(words, self.profile) if lk["field"] not in taken]

    # -- one reader per kind of detail

    @staticmethod
    def _item(d: Detail, have: int, need: int, start: int, end: int, off: bool = False) -> dict:
        state = "off" if off else "matched" if have >= need else "matching"
        what = "account holder" if d.id == "name" else "on file"
        return {"id": d.id, "label": d.label, "have": have, "need": need, "unit": d.unit, "state": state,
                "start": start, "end": end, "kind": d.kind, "field": d.field, "display": f"{d.shown} · {what}",
                "status": "known" if d.id == "account" else "verified"}  # fmt: skip

    def _name(self, words: list[str]) -> list[dict]:
        d = self._by["name"][0]
        full = d.value.split()
        out, i = [], 0
        while i < len(words):
            if _tokens(words[i])[:1] != full[:1]:
                i += 1
                continue
            start, j, have = i, i + 1, 1
            off = False
            while j < len(words) and have < len(full):
                tok = _tokens(words[j])
                if tok[:1] == [full[have]]:
                    have += 1
                elif not tok or tok[0] in _HESITATION:
                    pass
                else:  # "Maria Gonzalez": another surname. "Maria, I ...": just a first name
                    off = words[j][:1].isupper() and words[j - 1][-1:].isalpha() and len(tok[0]) > 1
                    break
                j += 1
            # a possessive names someone's account, card, mother ...: the sentence's end decides
            out.append(self._item(d, have, len(full), start, min(j + off, len(words)), off))
            i = max(j, start + 1)
        return out

    def _dob(self, words: list[str], asked: str | None) -> list[dict]:
        d = self._by["dob"][0]
        year, month, day = (int(x) for x in d.value.split("-"))
        century = _century(self.profile)
        toks, at = [], []
        about = asked == "dob"
        for i, w in enumerate(words):
            written = _written_date(w, century)
            if written:
                have = sum(a == b for a, b in zip(written, (year, month, day)))
                if about or have == 3:
                    return [self._item(d, have, 3, i, i + 1, have < 3)]
            for t in _tokens(w):
                if t not in _HESITATION:
                    toks.append(t)
                    at.append(i)
        said = [k for k, t in enumerate(toks) if _topic_word(t) == "dob"]
        about = about or bool(said)
        k = next((k for k, t in enumerate(toks) if t in _MONTHS and (t != "may" or about)), None)
        got: dict[str, int] = {}
        used: list[int] = []
        if k is not None:
            got["month"] = _MONTHS[toks[k]]
            used = [k]
            j = k + 2 if toks[k + 1 : k + 2] == ["the"] else k + 1
            b = k - 1 if k and toks[k - 1] == "of" else k
            after = _day_from(toks[j : j + 2])
            before = next(
                (
                    x
                    for n in (2, 1)
                    if b - n >= 0 and (x := _day_from(toks[b - n : b])) and x[1] == n
                ),
                None,
            )
            end = k + 1
            if after and not (before and b < k):
                got["day"] = after[0]
                end = j + after[1]
                used += [j, end - 1]
            elif before:
                got["day"] = before[0]
                used.append(b - before[1])
            y = _year_at(toks, end, century)
            if y:
                got["year"] = y[0]
                used.append(y[1] - 1)
            else:  # "nineteen sixty one, March ..."
                for i in range(max(0, k - 5), k):
                    e = _year_at(toks, i, century)
                    if e and e[1] <= k and e[0] // 100 in (19, 20):
                        got["year"] = e[0]
                        used.append(i)
                        break
        elif about:  # "three fourteen sixty one", or the year first
            k = next(
                (
                    k
                    for k in range(said[-1] + 1 if said else 0, len(toks))
                    if _is_numeric_token(toks[k])
                ),
                None,
            )
            if k is None:
                return []
            y = _year_at(toks, k, century)
            if toks[k] in ("nineteen", "twenty") or len(toks[k]) == 4:
                if y and y[0] // 100 in (19, 20):
                    got["year"] = y[0]
                    used = [k, y[1] - 1]
            else:
                m = _day_from(toks[k : k + 1])
                if m:
                    got["month"] = m[0]
                    used = [k]
                    dd = _day_from(toks[k + 1 : k + 3])
                    if dd:
                        got["day"] = dd[0]
                        used.append(k + dd[1])
                        y = _year_at(toks, k + 1 + dd[1], century)
                        if y:
                            got["year"] = y[0]
                            used.append(y[1] - 1)
        if not got:
            return []
        on_file = {"year": year, "month": month, "day": day}
        have = sum(got[p] == on_file[p] for p in got)
        off = have < len(got)
        if not about and (off or have < 2):
            return []  # some other date
        return [self._item(d, have, 3, at[min(used)], at[max(used)] + 1, off)]

    def _numbers(self, words: list[str], asked: str | None) -> list[dict]:
        out, said, i = [], [], 0
        n = len(words)
        while i < n:
            toks = _tokens(words[i])
            said += toks
            topic = _about(said)
            if re.fullmatch(r"c-?\d{1,5}", words[i].lower().strip(".,?!")):
                out += self._against(_digits(words[i]), {"customer_id"}, i, i + 1, True)
                i += 1
                continue
            if not toks or not _digit_word(words[i]):
                i += 1
                continue
            j, last = i, i
            while j < n and (
                _digit_word(words[j])
                or _tokens(words[j])[:1]
                and _tokens(words[j])[0] in _HESITATION
            ):
                last = j if _digit_word(words[j]) else last
                j += 1
            run = [t for w in words[i : last + 1] for t in _tokens(w) if t not in _HESITATION]
            open_end = last == n - 1
            after = _tokens(words[last + 1])[:1] if last + 1 < n else []
            if after and after[0] in _CURRENCY:
                i = last + 1
                continue
            if run and run[-1] in ("double", "triple"):
                run = run[:-1]
            digits = spoken_digits(" ".join(run)) or ""
            if open_end and run and run[-1] in _TENS and digits:
                digits = digits[:-1]  # "forty ..." may yet be forty four
            about = topic or asked
            if digits and about not in ("other", "code", "dob"):
                out += self._against(digits, _ABOUT.get(about), i, last + 1, bool(about))
            i = last + 1
        return out

    def _against(
        self, digits: str, ids: set | None, start: int, end: int, sure: bool
    ) -> list[dict]:
        fits, near = [], []
        for d in self.details:
            if d.unit != "digits" or (ids and d.id not in ids):
                continue
            said = digits[1:] if d.id == "phone" and digits[:1] == "1" else digits
            have = 0
            while have < min(len(said), len(d.value)) and said[have] == d.value[have]:
                have += 1
            near.append((have, d))
            if said and have == len(said):
                fits.append((have, d))
        if fits:
            # "4" fits the last four and the whole number: the shorter one, until a digit tells
            have, d = min(fits, key=lambda x: len(x[1].value))
            return (
                [self._item(d, have, len(d.value), start, end)]
                if sure or have >= BLIND_DIGITS
                else []
            )
        if sure and near:
            have, d = max(near, key=lambda x: x[0])
            return [self._item(d, have, len(d.value), start, end, True)]
        return []

    def _email(self, words: list[str]) -> list[dict]:
        if "email" not in self._by:
            return []
        d = self._by["email"][0]
        said = [
            {"at": "@", "dot": ".", "underscore": "_", "dash": "-"}.get(
                w.lower().strip(".,?!"), w.lower()
            )
            for w in words
        ]
        told = next((i for i, w in enumerate(words) if re.match(r"e-?mail", w.lower())), None)
        best = (0, 0, 0)
        for i in range(len(words)):
            got, j = "", i
            while j < len(words):
                piece = said[j] if said[j] in "@._-" else said[j].rstrip(".,?!")
                if not d.value.startswith(got + piece):
                    break
                got += piece
                j += 1
            if len(got) > best[0]:
                best = (len(got), i, j)
        have, i, j = best
        if have < (1 if told is not None and i > told else BLIND_LETTERS):
            return []
        return [self._item(d, have, len(d.value), i, j)]

    def _address(self, words: list[str], text: str, prompt: str | None) -> list[dict]:
        if "address" not in self._by:
            return []
        d = self._by["address"][0]
        house, street = d.value.split()[:2]
        about = bool(re.search(r"\b(?:address|live|living)\b", text + " " + (prompt or "").lower()))
        out = []
        for i in range(len(words)):
            for j in (i + 1, i + 2):  # "88", "eighty eight"
                if j > len(words) or spoken_digits(" ".join(words[i:j])) != house:
                    continue
                if j < len(words) and _tokens(words[j])[:1] == [street]:
                    out.append(self._item(d, 2, 2, i, j + 1))
                elif about and j == len(words):
                    out.append(self._item(d, 1, 2, i, j))
        return out


def _digit_word(word: str) -> bool:
    toks = _tokens(word)
    return bool(toks) and not word.startswith("$") and all(
        _is_numeric_token(t) and t not in _CURRENCY and t not in ("a", "and") for t in toks
    )  # fmt: skip


def _tuple(text: str) -> tuple:
    return tuple(_tokens(text))


def _run(toks: list[list[str]], k: int, name: list[str]) -> bool:
    return bool(name) and [t[0] if t else "" for t in toks[k : k + len(name)]] == name

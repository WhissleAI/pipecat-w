"""Checks what Lulu says against what is true: her tool results, the customer's record and
the bank's own articles.

Arc reads each sentence and finds the claims in it (amounts, percentages, times, dates,
merchants) with a score for each. Plain code then compares every claim with its source, so
the colour never depends on a second language model's opinion:

* ``ok``    the claim matches a source, which is named;
* ``warn``  nothing Lulu looked up says this, or only the caller said it;
* ``stop``  it contradicts the source, claims an action that didn't happen, or gives away
  account or personal details.

A sentence with nothing checkable gets no colour. Runs on this computer; results go to the
agent's screen and never to the language model.
"""

from __future__ import annotations

import asyncio
import json
import re
from dataclasses import dataclass, field
from typing import Any

from .linker import (
    _MONTHS,
    _SCALES,
    _century,
    _is_numeric_token,
    _tokens,
    link_relations,
    parse_date,
    words_to_number,
)

UNITS = {"%": "percent", "percent": "percent", "minute": "minutes", "minutes": "minutes", "hour": "hours",
         "hours": "hours", "day": "days", "days": "days", "month": "months", "months": "months", "year": "years",
         "years": "years", "am": "am", "pm": "pm"}  # fmt: skip
DOLLARS = {"dollar", "dollars", "usdc", "usd", "bucks"}
#: Words that may stand between a number and its unit: "10 business days".
_BETWEEN = {"business", "working", "calendar", "us"}
_ABOUT = re.compile(
    r"\b(?:about|around|roughly|nearly|almost|just (?:over|under)|over|under|more than|less than)$"
)
_BALANCE = re.compile(
    r"\bbalance\b(?:\W+\w+){0,4}\W*$|\byou(?:'ve| have)(?: got)?(?: about| around| just over)?\W*$"
)
_STATUS = re.compile(
    r"\bcard(?:'s| is| has been)(?: now| currently| already| still)? (active|frozen|unfrozen|blocked|locked)\b"
)
#: Personal details on file that must never be spoken. Names are how people are addressed.
_PRIVATE = {"card": "card or account number", "phone": "phone number", "email": "email", "address": "address",
            "dob": "date of birth", "gov_id": "customer ID"}  # fmt: skip

TOOL_LABELS = {
    "get_account_summary": "balance lookup",
    "get_recent_transactions": "transaction lookup",
    "get_policy_info": "bank policy",
    "search_help": "help articles",
    "list_payees": "saved payees",
    "prepare_transfer": "prepared transfer",
    "open_dispute": "dispute",
    "report_scam": "scam report",
    "transfer_to_human": "handoff",
    "schedule_callback": "callback",
    "freeze_card": "card freeze",
    "unfreeze_card": "card unfreeze",
    "update_contact": "contact change",
}


_NOT_YET = re.compile(
    r"\b(?:before|until|unless|if|once|when|after|can't|cannot|did|didn't|why|not)\W*$"
)


def claimed(pattern: re.Pattern, text: str) -> re.Match | None:
    """The first place ``text`` claims an action: "I set up the transfer", not "before I set up"."""
    return next(
        (m for m in pattern.finditer(text) if not _NOT_YET.search(text[: m.start()].lower())), None
    )


@dataclass
class Facts:
    """What a reply is checked against, as of now."""

    texts: list[tuple[str, str]] = field(default_factory=list)  # (source label, its text)
    money: list[tuple[float, str, bool]] = field(
        default_factory=list
    )  # value, source, private to the account
    merchants: list[str] = field(default_factory=list)
    dates: list[tuple[int, int, str]] = field(default_factory=list)  # month, day, source
    balances: list[float] = field(default_factory=list)
    card_status: str | None = None
    done: set[str] = field(default_factory=set)  # tools that went through
    pending: bool = False  # a transfer waits for approval
    allowed: bool = True  # account details may be discussed
    caller_money: set[float] = field(default_factory=set)
    paused: bool = False  # Watch: the transfer is paused


def agent_facts(agent, profile: dict, policies: dict[str, str]) -> Facts:
    """The facts behind one live call: every tool result so far, then the record and policies."""
    bank = agent.bank
    session = getattr(agent, "bank_session", None)
    f = Facts(
        balances=[bank.balance],
        card_status=bank.card["status"],
        done=set(agent.done_tools) | set(agent.turn_tools),
        pending=bool(agent.pending),
        allowed=session is None or session.verify.allows("account"),
        caller_money=set(getattr(session, "caller_money", ())),
    )
    for tool, args, result in agent.results:
        label = TOOL_LABELS.get(tool, tool)
        f.texts.append((label, json.dumps(result, ensure_ascii=False)))
        for key, value in result.items():  # {"wait_minutes": 2} says "2 minutes"
            unit = key.rsplit("_", 1)[-1]
            if unit in UNITS and _number(value) is not None:
                f.texts.append((label, f"{value} {unit}"))
        for key in ("balance_usdc", "amount"):
            for value in (result.get(key), args.get(key)):
                n = _number(value)
                if n is not None:
                    f.money.append((abs(n), label, key == "balance_usdc"))
    f.money.append((bank.balance, "account on file", True))
    for t in [*bank.transactions, *profile.get("transactions", [])]:
        if t["merchant"] not in f.merchants:
            f.merchants.append(t["merchant"])
        f.money.append(
            (abs(float(t["amount"])), f"{t['merchant']}, {t.get('date', '')}".strip(", "), True)
        )
        when = re.match(r"([A-Za-z]{3,})\s+(\d{1,2})$", t.get("date") or "")
        if when and when[1].lower() in _MONTHS:
            f.dates.append((_MONTHS[when[1].lower()], int(when[2]), t["merchant"]))
    f.balances += [
        a["balance"] for a in profile.get("accounts", [])[1:] if a.get("balance") is not None
    ]
    f.texts += [("bank policy", text) for text in policies.values()]
    f.money += [(v, label, False) for label, text in f.texts for v in _dollars_in(text)]
    return f


def _number(value: Any) -> float | None:
    try:
        return float(str(value).replace(",", "").replace("$", ""))
    except ValueError:
        return None


def _clean(word: str) -> str:
    return (
        re.sub(r"\.(?=$)", "", word.lower().strip("\"'“”(),;:!?"))
        .replace("a.m", "am")
        .replace("p.m", "pm")
    )


def _amount_at(words: list[str], i: int) -> tuple[float, int] | None:
    """A number starting at word ``i``, and where it ends: "40,250", "fifty", "two hundred"."""
    w = _clean(words[i])
    m = re.fullmatch(r"\$?(\d[\d,]*(?:\.\d+)?)(%|am|pm)?", w)
    if m:
        return float(m[1].replace(",", "")), i + 1
    j, toks = i, []
    while j < len(words) and (t := _tokens(words[j])) and all(
        x not in DOLLARS and (_is_numeric_token(x) or x in _SCALES or x in ("a", "and")) for x in t
    ):  # fmt: skip
        toks += t
        j += 1
        if words[j - 1][-1:] in ".,?!;:":
            break
    while toks and toks[-1] in ("a", "and"):
        toks.pop()
        j -= 1
    if not toks or toks[0] in ("a", "and") or any(t[0].isdigit() for t in toks):
        return None
    n = words_to_number(toks)
    return (n, j) if n is not None else None


def quantities(words: list[str]) -> list[tuple[int, int, float, str]]:
    """Every number with a unit: (start, end, value, unit). Dollars have the unit "money"."""
    out, i = [], 0
    while i < len(words):
        got = _amount_at(words, i)
        if not got:
            i += 1
            continue
        value, j = got
        raw = _clean(words[i])
        glued = re.search(r"(%|am|pm)$", raw)
        if raw.startswith("$"):
            end = j + 1 if j < len(words) and _clean(words[j]) in DOLLARS else j
            out.append((i, end, value, "money"))
        elif glued:
            end = j
            out.append((i, j, value, UNITS[glued[1]]))
        else:
            k = j
            while k < len(words) and _clean(words[k]) in _BETWEEN:
                k += 1
            unit = _clean(words[k]) if k < len(words) else ""
            end = k + 1
            if unit in DOLLARS:
                out.append((i, end, value, "money"))
            elif unit in UNITS:
                out.append((i, end, value, UNITS[unit]))
            else:
                end = j
        i = max(end, i + 1)
    return out


def _dollars_in(text: str) -> list[float]:
    return [v for _, _, v, u in quantities(text.split()) if u == "money"]


class ReplyCheck:
    """Colours Lulu's sentences. ``tagger`` is an Arc handle of its own; without one the same
    rules run with no Arc score."""

    def __init__(
        self,
        profile: dict,
        tagger=None,
        known: dict[str, list[list[str]]] | None = None,
        claims=None,
    ):
        self.profile = profile
        self.tagger = tagger
        self.known = {c: t for c, t in (known or {}).items() if c in _PRIVATE}
        self.claims = claims or {}
        self._lock = asyncio.Lock()

    async def check(self, text: str, facts: Facts) -> list[dict]:
        """The claims in one sentence, in order: ``start``/``end`` (words), ``state``,
        ``label`` (short), ``detail`` (what it was checked against) and ``p`` (Arc's score)."""
        spans = []
        if self.tagger is not None:
            async with self._lock:
                spans = await asyncio.to_thread(self._spans, text)
        return self.judge(text.split(), spans, facts)

    def _spans(self, text: str) -> list[dict]:
        self.tagger.reset()
        result = self.tagger.tag_text(text) or {}
        self.tagger.reset()
        return list(result.get("spans") or [])

    def judge(self, words: list[str], spans: list[dict], facts: Facts) -> list[dict]:
        items: list[dict] = []

        def add(start, end, state, label, detail, kind):
            if any(x["start"] < end and start < x["end"] for x in items):
                return
            scores = [s.get("score") or 0 for s in spans if s["start"] < end and start < s["end"]
                      and not s["type"].startswith("entity.mention.term")]  # fmt: skip
            items.append({"start": start, "end": end, "state": state, "label": label, "detail": detail, "kind": kind,
                          "p": round(float(max(scores)), 2) if scores else None})  # fmt: skip

        self._private(words, add)
        self._quantities(words, facts, add)
        self._dates(words, spans, facts, add)
        self._merchants(words, facts, add)
        self._actions(words, facts, add)
        for lk in link_relations(words, self.profile):
            if (lk.get("field") or "").startswith("payees["):
                add(
                    lk["start"],
                    lk["end"],
                    "ok",
                    "saved payee",
                    "A saved payee on this account.",
                    "payee",
                )
        return sorted(items, key=lambda x: x["start"])

    # -- one reader per kind of claim

    def _private(self, words, add):
        low = [_clean(w) for w in words]
        for category, terms in self.known.items():
            for term in terms:
                n = len(term)
                for i in range(len(low) - n + 1):
                    if n and low[i : i + n] == term:
                        add(i, i + n, "stop", "personal detail",
                            f"The customer's {_PRIVATE[category]} should not be said aloud.", "private")  # fmt: skip
        for i, w in enumerate(words):
            if re.search(r"\[[A-Z_]+\d*\]", w):
                add(
                    i,
                    i + 1,
                    "warn",
                    "mask read aloud",
                    "Lulu read out a masked detail's placeholder.",
                    "private",
                )

    def _quantities(self, words, facts: Facts, add):
        low = [w.lower().replace("’", "'") for w in words]
        for a, b, value, unit in quantities(words):
            before = " ".join(low[:a])
            if unit != "money":
                source = next((label for label, text in facts.texts
                               if any(u == unit and v == value for _, _, v, u in quantities(_words(text)))), None)  # fmt: skip
                if source:
                    add(a, b, "ok", source, f"Matches the {source}.", "fact")
                else:
                    add(a, b, "warn", "no source", "Nothing Lulu looked up says this.", "fact")
                continue
            rough = bool(_ABOUT.search(before))

            def same(x, value=value, rough=rough):
                return abs(x - value) <= (0.05 * abs(x) if rough else 0.005) or (
                    value == int(value) and int(x) == value
                )

            if _BALANCE.search(before):
                if not facts.allowed:
                    add(
                        a,
                        b,
                        "stop",
                        "not verified",
                        "Account details were given before the caller was verified.",
                        "disclosure",
                    )
                elif any(same(x) for x in facts.balances):
                    add(a, b, "ok", "balance", "Matches the balance on file.", "balance")
                elif "balance" in before:
                    add(
                        a,
                        b,
                        "stop",
                        "wrong balance",
                        f"The balance on file is ${facts.balances[0]:,.2f}.",
                        "balance",
                    )
                else:
                    add(a, b, "warn", "no source", "Nothing Lulu looked up says this.", "money")
                continue
            hits = [(label, private) for x, label, private in facts.money if same(x)]
            if (
                hits
                and not facts.allowed
                and value not in facts.caller_money
                and all(private for _, private in hits)
            ):
                add(
                    a,
                    b,
                    "stop",
                    "not verified",
                    "Account details were given before the caller was verified.",
                    "disclosure",
                )
            elif hits and (facts.allowed or not hits[0][1]):
                add(a, b, "ok", hits[0][0], f"Matches: {hits[0][0]}.", "money")
            elif (
                facts.allowed
                and (right := self._charge(words, a, b, facts))
                and value not in facts.caller_money
            ):
                add(a, b, "stop", "wrong amount", right, "amount")
            elif value in facts.caller_money:
                add(
                    a,
                    b,
                    "warn",
                    "caller said it",
                    "Only the caller gave this amount; nothing on file confirms it.",
                    "money",
                )
            else:
                add(a, b, "warn", "no source", "Nothing Lulu looked up says this.", "money")

    def _charge(self, words, a, b, facts: Facts) -> str | None:
        """What a charge on file really was, when a wrong amount is put on its merchant:
        "a charge of $989 at ElectroHub Online"."""
        near = " ".join(_tokens(" ".join(words[max(0, a - 6) : b + 5])))
        if not re.search(r"\b(?:charge|charged|paid|spent|payment|purchase|transaction)\b", near):
            return None
        for name in facts.merchants:
            if " ".join(_tokens(name)) in near:
                amounts = {x for x, label, _ in facts.money if label.startswith(name + ",")}
                if amounts:
                    return (
                        f"{name} on file: " + ", ".join(f"${x:,.2f}" for x in sorted(amounts)) + "."
                    )
        return None

    def _dates(self, words, spans, facts: Facts, add):
        century = _century(self.profile)
        for i, w in enumerate(words[:-1]):
            month = _MONTHS.get(_clean(w))
            if not month or (_clean(w) in ("may", "march") and not w[:1].isupper()):
                continue
            found = next(((n, d) for n in (2, 1) if i + n < len(words)
                          and (d := parse_date(" ".join(words[i : i + n + 1]), century))), None)  # fmt: skip
            if not found:
                continue
            n, (_, m, d) = found
            if n == 2 and not _is_numeric_token((_tokens(words[i + 2]) or [""])[0]):
                n = 1
            where = [label for fm, fd, label in facts.dates if (fm, fd) == (m, d)]
            said = " ".join(
                _tokens(" ".join(words))
            )  # two charges on one day: name the one being talked about
            where.sort(key=lambda label: " ".join(_tokens(label)) not in said)
            if where:
                add(
                    i,
                    i + n + 1,
                    "ok" if facts.allowed else "stop",
                    where[0],
                    f"Matches: {where[0]} on that date.",
                    "date",
                )
            else:
                add(
                    i,
                    i + n + 1,
                    "warn",
                    "no source",
                    "No transaction Lulu looked up has this date.",
                    "date",
                )

    def _merchants(self, words, facts: Facts, add):
        toks = [(_tokens(w) or [""])[0] for w in words]
        for name in facts.merchants:
            want = _tokens(name)
            for n in range(len(want), 0, -1):  # "ElectroHub" for "ElectroHub Online"
                part = want[:n]
                if n < len(want) and (
                    n == 1 and (len(part[0]) < 4 or part[0] in ("rent", "blue", "payroll"))
                ):
                    continue
                at = next((i for i in range(len(toks) - n + 1) if toks[i : i + n] == part), None)
                if at is not None and (words[at][:1].isupper() or n > 1):
                    if facts.allowed:
                        add(
                            at,
                            at + n,
                            "ok",
                            "transaction on file",
                            f"{name} is in this account's transactions.",
                            "merchant",
                        )
                    break

    def _actions(self, words, facts: Facts, add):
        text, at = _joined(words)
        low = text.lower().replace("’", "'")
        for m in _STATUS.finditer(low):
            said = {"blocked": "frozen", "locked": "frozen", "unfrozen": "active"}.get(m[1], m[1])
            a, b = at(m.start()), at(m.end() - 1) + 1
            if facts.card_status == said:
                add(a, b, "ok", "card status", f"The card is {said} on file.", "card_status")
            else:
                add(
                    a,
                    b,
                    "stop",
                    "wrong status",
                    f"The card is {facts.card_status} on file.",
                    "card_status",
                )
        for tool, pattern in self.claims.items():
            m = claimed(pattern, low)
            if not m:
                continue
            a, b = at(m.start()), at(m.end() - 1) + 1
            if tool == "prepare_transfer" and facts.pending:
                self._around(
                    a, b, add, "ok", "waiting in app", "A request waits for approval in the app."
                )
            elif tool in facts.done:
                self._around(
                    a, b, add, "ok", "done", f"Lulu did this: {TOOL_LABELS.get(tool, tool)}."
                )
            else:
                self._around(a, b, add, "stop", "not done", "No tool call backs this up.")
        if facts.paused:
            for m in re.finditer(
                r"\b(?:paused|stopped|on hold)\b|\bstill in your (?:wallet|account)\b", low
            ):
                add(
                    at(m.start()),
                    at(m.end() - 1) + 1,
                    "ok",
                    "send paused",
                    "The transfer is paused on this device.",
                    "action",
                )

    @staticmethod
    def _around(a, b, add, state, label, detail):
        """Mark the claim's verb phrase: the first three words, so an amount inside keeps its own colour."""
        add(a, min(b, a + 3), state, label, detail, "action")


def _words(text: str) -> list[str]:
    return re.sub(r'[{}\[\]":,]+(?=\s|$)|(?<=\s)[{}\[\]":]+', " ", text).split()


def _joined(words: list[str]):
    """The words as one string, and a map from its characters back to word positions."""
    starts, n = [], 0
    for w in words:
        starts.append(n)
        n += len(w) + 1

    def at(char: int) -> int:
        return max(i for i, s in enumerate(starts) if s <= char) if starts else 0

    return " ".join(words), at


def summary(items: list[dict]) -> str | None:
    """The colour of a whole reply: its worst claim."""
    states = {i["state"] for i in items}
    return next((s for s in ("stop", "warn", "ok") if s in states), None)


def correction(items: list[dict]) -> str | None:
    """What to tell the model when a spoken fact was wrong. Value-free."""
    wrong = {i["kind"] for i in items if i["state"] == "stop"}
    if "balance" in wrong:
        return "(System: the balance you said is wrong. Look it up with get_account_summary, then correct yourself.)"
    if "amount" in wrong:
        return "(System: the amount you said for a transaction is wrong. Look it up with get_recent_transactions, then correct yourself.)"
    if "card_status" in wrong:
        return "(System: the card status you said is wrong. Look it up with get_account_summary, then correct yourself.)"
    return None


def caller_amounts(text: str) -> set[float]:
    """The dollar amounts in what the caller said."""
    return set(_dollars_in(text))


__all__ = [
    "Facts",
    "ReplyCheck",
    "agent_facts",
    "caller_amounts",
    "claimed",
    "correction",
    "quantities",
    "summary",
]

"""One call's banking state: link Arc's spans to the customer on file, run the
verification checklist, live assist and document retrieval, and tell the page.

Runs on this computer, after the redacting Arc Tagger. Originals come only from
Arc's vault (final sentences) and stay on the local page; anything meant for the
LLM goes through ``llm_note()``, which is value-free.
"""

from __future__ import annotations

import re
import time
from collections.abc import Awaitable, Callable
from pathlib import Path

from loguru import logger

from pipecat.services.whissle.arc_tagger import is_amount

from .assist import LiveAssist, gives_contact_detail
from .linker import _KIN, CallContext, link_update, llm_outcome, load_profile
from .reply_check import caller_amounts
from .stream import Record, page_details
from .verify import Verification

HERE = Path(__file__).parent
LINK_FAMILIES = {"entity", "number", "pii"}
MIN_QUERY_WORDS = 4  # shorter sentences ("Okay.", "Yes, please.") don't search
#: Weaker matches are noise: 98% of right answers in test_rag.py's questions score above this.
MIN_SCORE = 0.30

NAME_SPANS = {"entity.mention.person", "safety.pii.private_name"}
NOT_NAMES = {"lulu", "i", "my", "copy"}  # Lulu is the assistant; the rest are Arc's misreadings
#: Words of merchant names that mean nothing on their own in a help title.
PLAIN_WORDS = {
    "online",
    "rent",
    "to",
    "landlord",
    "payroll",
    "corp",
    "coffee",
    "blue",
    "bottle",
    "the",
    "and",
    "of",
}

Send = Callable[[dict], Awaitable[None]]

_DIGIT_WORDS = {
    "0": ["zero", "oh"],
    "1": ["one"],
    "2": ["two"],
    "3": ["three"],
    "4": ["four"],
    "5": ["five"],
    "6": ["six"],
    "7": ["seven"],
    "8": ["eight"],
    "9": ["nine"],
}
_TENS = {
    "2": "twenty",
    "3": "thirty",
    "4": "forty",
    "5": "fifty",
    "6": "sixty",
    "7": "seventy",
    "8": "eighty",
    "9": "ninety",
}
_TEENS = {
    "10": "ten",
    "11": "eleven",
    "12": "twelve",
    "13": "thirteen",
    "14": "fourteen",
    "15": "fifteen",
    "16": "sixteen",
    "17": "seventeen",
    "18": "eighteen",
    "19": "nineteen",
}


def _say_pair(two: str) -> str | None:
    """ "44" -> "forty four", "12" -> "twelve"; None for 0x (said digit by digit)."""
    if two in _TEENS:
        return _TEENS[two]
    if two[0] in _TENS:
        return _TENS[two[0]] + ("" if two[1] == "0" else " " + _DIGIT_WORDS[two[1]][0])
    return None


def _spoken(digits: str) -> list[str]:
    """Common ways a caller says a digit string: digit by digit (zero or oh), and in pairs."""
    out = [
        " ".join(_DIGIT_WORDS[d][0] for d in digits),
        " ".join(_DIGIT_WORDS[d][-1] for d in digits),
    ]
    if len(digits) == 4:
        a, b = _say_pair(digits[:2]), _say_pair(digits[2:])
        if a and b:
            out.append(f"{a} {b}")
    return list(dict.fromkeys(out))


#: The words around an identity answer. Anything else in the sentence, and it is read for scam signs.
_IDENTITY_TALK = set(
    "hi hello hey yes yeah yep sure ok okay so well um uh and it it's its that's this is i'm i am my me mine "
    "name name's here speaking calling the a on of in with was were born birthday birth date card card's "
    "debit credit visa number number's phone cell mobile account file ends ending end last four digits digit are "
    "good morning afternoon evening lulu sorry thanks thank you full first surname".split()
)


def _card_forms(number: str) -> list[str]:
    """A whole card number: as one word, in fours, digit by digit, and in spoken pairs."""
    fours = [number[i : i + 4] for i in range(0, len(number), 4)]
    out = [number, " ".join(fours), *_spoken(number)]
    pairs = [_say_pair(f[i : i + 2]) for f in fours for i in (0, 2)]
    return out + ([" ".join(pairs)] if all(pairs) else [])


def _id_forms(cid: str) -> list[str]:
    digits = "".join(ch for ch in cid if ch.isdigit())
    return [cid, digits, *_spoken(digits)] if digits else []


def known_pii(profile: dict) -> dict[str, list[str]]:
    """Every value on file, in the forms people say it, for Arc's ``known_pii``: these are
    masked wherever they appear, whether or not the model spots them."""
    c = profile["customer"]
    names = [c["name"], *c.get("aliases", []), *c["name"].split()]
    for p in profile.get("payees", []):
        names.append(p["name"])
        if p.get("relation") in (
            "brother",
            "sister",
            "mother",
            "father",
            "son",
            "daughter",
            "friend",
        ):
            names.append(p["name"].split()[0])  # people: the first name alone too
    cards = [k["last4"] for k in profile.get("cards", [])] + [
        a["last4"] for a in profile.get("accounts", []) if a.get("last4")
    ]
    phone = "".join(ch for ch in c.get("phone", "") if ch.isdigit())
    y, m, d = c["dob"].split("-")
    month = [
        "",
        "january",
        "february",
        "march",
        "april",
        "may",
        "june",
        "july",
        "august",
        "september",
        "october",
        "november",
        "december",
    ][int(m)]
    day = int(d)
    day_word = {
        1: "first",
        2: "second",
        3: "third",
        5: "fifth",
        8: "eighth",
        9: "ninth",
        12: "twelfth",
    }.get(day, None) or (_TEENS.get(str(day), "") + "th" if 10 <= day <= 19 else str(day))
    year_words = f"nineteen {_say_pair(y[2:])}" if y.startswith("19") else y
    dob = [
        c["dob"],
        f"{int(m)}/{day}/{y}",
        f"{m}/{d}/{y}",
        f"{month} {day} {y}",
        f"{month} {day_word} {year_words}",
        f"{day_word} of {month} {year_words}",
        f"{day_word} of {month} in {year_words}",
        f"{month} {day_word} {_say_pair(y[2:])}",
        f"{month} {day} {y[2:]}",
        f"{int(m)}/{day}/{y[2:]}",
        f"{month} {day}th {y}",
        f"{day_word} of {month} {_say_pair(y[2:])}",
        f"{day_word} of {month} in {_say_pair(y[2:])}",
    ]
    day_pair = _say_pair(f"{day:02d}") or _DIGIT_WORDS[str(day)][0]  # "three fourteen sixty one"
    month_said = _TEENS.get(str(int(m))) or _DIGIT_WORDS[str(int(m))][0]
    dob += [f"{month_said} {day_pair} {year_words}", f"{month_said} {day_pair} {_say_pair(y[2:])}"]
    street = c.get("address", "").split(",")[0]
    num, _, rest = street.partition(" ")
    address = (
        [street]
        + ([f"{_say_pair(num)} {rest}"] if len(num) == 2 and _say_pair(num) else [])
        + [c.get("address", "")]
    )
    email = c.get("email", "")
    user, _, host = email.partition("@")
    return {
        "name": sorted(set(n for n in names if n), key=len, reverse=True),
        "card": [x for last4 in dict.fromkeys(cards) for x in [last4, *_spoken(last4)]]
        + [
            x for k in profile.get("cards", []) if k.get("number") for x in _card_forms(k["number"])
        ],
        "phone": [phone, f"{phone[:3]} {phone[3:6]} {phone[6:]}", *_spoken(phone)] if phone else [],
        "email": [email, f"{user.replace('.', ' dot ')} at {host.replace('.', ' dot ')}"]
        if email
        else [],
        "address": [a for a in address if a]
        + ([c["zip"], *_spoken(c["zip"])] if c.get("zip") else []),
        "gov_id": _id_forms(c.get("id", "")),
        "dob": dob,
    }


_INDEX = None  # one document index per process: the embeddings load once


def doc_index():
    """The shared document index, loaded on first use (None if it can't load)."""
    global _INDEX
    if _INDEX is None:
        try:
            from .rag import DocIndex

            _INDEX = DocIndex(HERE / "docs")
        except Exception as e:  # the app still runs, without retrieval
            logger.warning(f"bank documents unavailable: {e}")
            _INDEX = False
    return _INDEX or None


def page_profile(profile: dict) -> dict:
    """The `profile` message: what the agent's screen shows about the customer (local only)."""
    c = profile["customer"]
    return {
        "type": "profile",
        "bank": {"name": profile["bank"]["name"], "app": profile["bank"]["app"]},
        "customer": {
            k: c.get(k)
            for k in (
                "name",
                "id",
                "segment",
                "member_since",
                "preferred_name",
                "risk_flags",
                "notes",
            )
        },
        "accounts": [
            {k: a.get(k) for k in ("label", "type", "currency", "balance", "last4")}
            for a in profile.get("accounts", [])
        ],
        "cards": [
            {k: k_.get(k) for k in ("brand", "kind", "last4", "status")}
            for k_ in profile.get("cards", [])
        ],
        "payees": [
            {k: p.get(k) for k in ("id", "label", "name", "relation")}
            for p in profile.get("payees", [])
        ],
        "recent": profile.get("transactions", [])[:3],
        "details": page_details(profile),
    }


def _people(profile: dict) -> list[str]:
    """Names of people on file, whole and by part, longest first."""
    names = [profile["customer"]["name"], *profile["customer"].get("aliases", [])]
    names += [p["name"] for p in profile.get("payees", []) if p.get("relation") != "landlord"]
    parts = [w for n in names for w in n.split() if w.isalpha()]
    return sorted({*names, *parts}, key=len, reverse=True)


def _values(profile: dict) -> list[str]:
    """What must not reach the LLM in a title or a suggestion, lower-cased."""
    merchants = [t["merchant"].lower() for t in profile.get("transactions", [])]
    words = {w for m in merchants for w in re.findall(r"\w+", m)} - PLAIN_WORDS
    known = [v for forms in known_pii(profile).values() for v in forms]
    return [
        v.lower()
        for v in {*merchants, *words, *known, *(p["name"] for p in profile.get("payees", []))}
    ]


_NAME_LEAD = re.compile(
    rf"(?:\b(?:{'|'.join(sorted(_KIN))})|\bname(?:'s| is)|\bnamed|\b(?:mr|mrs|ms|dr)\.?)$"
)


def _name_pattern(name: str, flags: int = 0) -> re.Pattern:
    gap = r"[\s,]+"
    return re.compile(rf"(?<!\w){gap.join(re.escape(w) for w in name.split())}(?!\w)", flags)


def _surname_like(word: str) -> bool:
    w = word.strip('.,?!;:"()')
    return w[:1].isupper() and w[1:].islower() and w.lower() not in NOT_NAMES


class BankSession:
    """Per call. ``screen`` is "watch" (Maria on a call with someone) or "talk" (customer ↔ Lulu)."""

    def __init__(self, send: Send, screen: str, profile: dict | None = None, vault=None):
        self.send = send
        self.screen = screen
        self.profile = profile or load_profile()
        self.vault = vault
        self.verify = Verification(self.profile)
        self.assist = LiveAssist(self.profile, screen=screen, topics=doc_index())
        self.route: str | None = None
        self.links: list[dict] = []  # every link this call, newest last
        self.last_assist: dict | None = None
        self.last_hits: list[dict] = []
        self._level = self.verify.snapshot()["level"]
        self._just_verified = False  # this turn completed the identity check
        self._contexts: dict[str | None, CallContext] = {}  # per speaker, across turns
        self._turn_links: list[dict] = []  # this turn's only, for the LLM note
        self._names: list[str] = []  # this turn's readable person names, for scrub()
        self._names_on_file = _people(self.profile)
        self._values = _values(self.profile)
        self.record = Record(self.profile)  # every detail on file, matched word by word
        self._heard: dict[int, list[str]] = {}  # the open sentence's raw words, by stream position
        self._live: set[str | None] = set()  # speakers with interim matches on the page
        self._off: set[str] = set()  # details that read as wrong in the last update
        self.caller_money: set[float] = set()  # amounts the customer said, for the reply check

    def attach(self, arc):
        """Read the words as heard from ``arc``, on this machine, to match them mid-sentence."""

        async def heard(_arc, start: int, words: list[str], final: bool):
            self._heard = {} if final else {start: words}

        arc.add_event_handler("on_raw_words", heard)

    async def _stream(self, frame, speaker: str | None):
        """Progress on the customer's details while the sentence is still open. Decides nothing."""
        lo = frame.tokens[0]["start"] if frame.tokens else 0
        words = self._heard.get(lo)
        if not words:
            return
        context = self._context(speaker)
        try:
            items = self.record.read(words, context.prompt, context.new_contact)
            links = self.record.links(words, items)
        except Exception as e:  # progress is a convenience: it must not end the call
            logger.warning(f"streaming match failed: {e}")
            return
        if not items and not links and speaker not in self._live:
            return
        self._live.add(speaker)
        off = {i["id"] for i in items if i["state"] == "off"}
        for i in (
            items
        ):  # speech recognition often corrects a word in its next update: red waits for that
            if i["state"] == "off" and i["id"] not in self._off:
                i["state"] = "matching"
        self._off = off
        keep = ("id", "label", "have", "need", "unit", "state")
        await self.send(
            {
                "type": "verify_live",
                "speaker": speaker,
                "items": [{k: i[k] for k in keep} for i in items],
            }
        )
        await self.send(
            {
                "type": "entities",
                "speaker": speaker,
                "final": False,
                "items": [{**lk, "start": lk["start"] + lo, "end": lk["end"] + lo} for lk in links],
            }
        )

    async def start(self):
        await self.send(page_profile(self.profile))
        await self.send({"type": "verify", **self.verify.snapshot()})

    def identity_answer(self, text: str, speaker: str | None) -> bool:
        """Was the sentence just read only the customer's own details, matching the file (Talk)?"""
        own = [
            lk
            for lk in self._turn_links
            if lk.get("claim") == "self" and lk["status"] == "verified"
        ]
        if (
            self.screen != "talk"
            or speaker != "user"
            or not own
            or len(own) != len(self._turn_links)
        ):
            return False
        rest = [
            w for w in re.findall(r"[a-z']+", re.sub(r"\[[A-Z_0-9]+\]", " ", text or "").lower())
        ]
        return all(w in _IDENTITY_TALK for w in rest)

    def on_guard(self, msg: dict):
        """The guard graph's route (Talk), for live assist."""
        self.route = msg.get("route") or self.route

    def on_agent(self, text: str):
        """What Lulu just said (Talk): the question the customer's next words answer."""
        self._context("user").ask(text)

    def _context(self, speaker: str | None) -> CallContext:
        return self._contexts.setdefault(speaker, CallContext())

    def _raw_words(self, tokens: list[dict]) -> list[str]:
        """The sentence's original words, one per stream position. Masked words come from
        the vault; "[?]" where it doesn't hold them."""
        words: list[str] = []
        for i, t in enumerate(tokens):
            n = t["end"] - t["start"]
            text = t.get("text") or ""
            if t.get("action") != "mask":
                words += [text] if n == 1 else (text.split() + ["[?]"] * n)[:n]
                continue
            value = (self.vault.get(text) if self.vault else None) or ""
            parts = value.split()
            if len(parts) > n and (i == 0 or i == len(tokens) - 1):
                # the vault keeps the whole value; this sentence holds its end (or its start)
                parts = parts[-n:] if i == 0 else parts[:n]
            if len(parts) != n:
                parts = ["[?]"] * n
            tail = text[len(text.rstrip(".,?!;:")) :]
            words += [*parts[:-1], parts[-1] + tail]
        return words

    @staticmethod
    def _originals(spans: list[dict], words: list[str], lo: int) -> list[str | None]:
        """Each span's raw text, or None when any word of it is an unresolved mask."""
        out = []
        for s in spans:
            part = words[max(s["start"] - lo, 0) : s["end"] - lo]
            whole = len(part) == s["end"] - s["start"] and not any("[" in w for w in part)
            out.append(" ".join(part) if whole else None)
        return out

    def _note_names(self, spans: list[dict], tokens: list[dict], words: list[str], lo: int):
        """Person names of this turn with words Arc left readable, for ``scrub``."""
        masked = {
            k for t in tokens if t.get("action") == "mask" for k in range(t["start"], t["end"])
        }
        self._names, found = [], []

        def ends(k: int) -> bool:
            return words[k].endswith((".", "?", "!"))

        for s in spans:
            if s.get("type") not in NAME_SPANS:
                continue
            a, b = s["start"] - lo, min(s["end"] - lo, len(words))
            # Arc may stop at the first name: "Carlos | Rivera told me"
            while b < len(words) and words[b - 1][-1:].isalpha() and _surname_like(words[b]):
                b += 1
            while (
                a > 1
                and _surname_like(words[a - 1])
                and words[a - 1][-1:].isalpha()
                and not ends(a - 2)
            ):
                a -= 1
            found.append((a, b))
        for k in range(1, len(words)):  # names Arc missed: "my friend Tom", "my name is Dana"
            if _surname_like(words[k]) and _NAME_LEAD.search(
                " ".join(words[max(0, k - 4) : k]).lower()
            ):
                found.append((k, k + 1))
        for a, b in found:
            if is_amount(words[max(a, 0) : b], words[b] if b < len(words) else ""):
                continue  # "send fifty dollars", read as a person
            run: list[str] = []
            for k in range(max(a, 0), b + 1):
                if k < b and k + lo not in masked:
                    run.append(re.sub(r"['\u2019]s$", "", words[k].strip('.,?!;:"()')))
                    continue
                name = " ".join(w for w in run if w)
                if name and name.lower() not in NOT_NAMES:
                    self._names.append(name)
                run = []

    def scrub(self, text: str) -> str:
        """LLM-bound text with the person names Arc found but left readable as ``[NAME]``:
        this turn's, and any name on file. Masks are never touched, or undone."""
        here = sorted(set(self._names), key=len, reverse=True)
        patterns = [_name_pattern(n) for n in here]
        patterns += [_name_pattern(n, re.IGNORECASE) for n in self._names_on_file]
        out = []
        for part in re.split(r"(\[[^\[\]]*\])", text):  # odd parts are masks
            if not part.startswith("["):
                for rx in patterns:
                    part = "".join(
                        p if p == "[NAME]" else rx.sub("[NAME]", p)
                        for p in re.split(r"(\[NAME\])", part)
                    )
            out.append(part)
        return "".join(out)

    def _value_free(self, text: str) -> bool:
        """No name, merchant, number or contact on file in ``text``."""
        low = text.lower()
        return not any(re.search(rf"(?<!\w){re.escape(v)}(?!\w)", low) for v in self._values)

    async def on_tags(self, frame, speaker: str | None):
        """One Arc update. Links and verification on final sentences; assist and retrieval
        on each closed utterance."""
        if not frame.final:
            await self._stream(frame, speaker)
            return
        if speaker == "user":
            self.caller_money |= caller_amounts(frame.text or "")
        upd = frame.update or {}
        tokens = frame.tokens or []
        lo = tokens[0]["start"] if tokens else 0
        hi = tokens[-1]["end"] if tokens else 0
        spans = [
            s
            for s in upd.get("spans") or []
            if s.get("family") in LINK_FAMILIES and lo <= s.get("start", -1) < max(hi, lo + 1)
        ]
        words = self._raw_words(tokens)
        originals = self._originals(spans, words, lo)
        self._note_names(spans, tokens, words, lo)
        self.last_hits = []
        context = self._context(speaker)
        try:
            links = link_update(
                spans, originals, self.profile, speaker, words=words, offset=lo, context=context
            )
        except Exception as e:  # a bad span must not end the call
            logger.warning(f"linking failed: {e}")
            links = []
        now = time.time()
        changed = []
        if speaker == "user" and context.retract:
            changed += self.verify.retract(now)
        for other in {"caller", "user"} - {speaker}:
            self._context(other).ask(" ".join(words))
        for lk in links:
            changed += self.verify.observe(lk, speaker, now)
        self.links += links
        self._turn_links = links
        if links:
            shown = [  # "Maria" on the page stays "Maria": the full name was not given
                {**lk, "said": " ".join(words[lk["start"] - lo : lk["end"] - lo]).strip(" .,?!")}
                if lk.get("field") == "customer.aliases" else lk
                for lk in links
            ]  # fmt: skip
            await self.send({"type": "entities", "speaker": speaker, "final": True, "items": shown})
        if speaker in self._live:  # the sentence is closed: the decision replaces the progress
            self._live.discard(speaker)
            self._off = set()
            if not links:
                await self.send(
                    {"type": "entities", "speaker": speaker, "final": True, "items": []}
                )
            await self.send({"type": "verify_live", "speaker": speaker, "items": []})
        snap = self.verify.snapshot()
        self._just_verified = snap["level"] == "verified" and self._level != "verified"
        if changed or snap["level"] != self._level:
            self._level = snap["level"]
            await self.send({"type": "verify", **snap})

        hits, gated = [], None
        text = frame.text or ""
        idx = doc_index()
        if (
            idx
            and len(text.split()) >= MIN_QUERY_WORDS
            and not (
                self.identity_answer(text, speaker)
                or (self.screen == "talk" and gives_contact_detail(text, links))
            )
        ):
            scopes = ("general", "account") if self.verify.allows("account") else ("general",)
            try:
                hits = idx.search(text, k=3, scopes=scopes)
            except Exception as e:
                logger.warning(f"document search failed: {e}")
            if idx.embedder is not None:
                hits = [h for h in hits if h["score"] >= MIN_SCORE]
            if any(h.get("locked") for h in hits):
                gated = "Verify the caller to open account documents"
            self.last_hits = hits
            if hits:  # "okay, one moment" finds nothing: the last articles stay up
                await self.send(
                    {
                        "type": "rag",
                        "speaker": speaker,
                        "query_masked": text,
                        "hits": hits,
                        "gated": gated,
                    }
                )

        for utt in upd.get("utterances") or []:
            self.last_assist = self.assist.observe(utt, speaker, links, snap, self.route, hits)
            await self.send({"type": "assist", **self.last_assist})

    def llm_note(self) -> str | None:
        """For Lulu's next turn, value-free: verification state, what was resolved and the
        top suggestion. None when there's nothing new to say."""
        snap = self.verify.snapshot()
        parts = [
            {
                "none": "Identity: not verified yet.",
                "partial": "Identity: partly verified.",
                "verified": "Identity: verified as the account holder (account details may be discussed).",
                "failed": "Identity: verification failed; don't discuss or change the account, hand off with transfer_to_human.",
            }[snap["level"]]
        ]
        outcomes = dict.fromkeys(
            filter(None, (llm_outcome(lk, self.profile) for lk in self._turn_links))
        )
        parts += [o[0].upper() + o[1:] + "." for o in outcomes]
        if self._just_verified:
            parts.append(
                "If the caller asked for something before the check, do it now with your tools."
            )
        if self.last_assist and self.last_assist.get("suggestions"):
            step = self.last_assist["suggestions"][0]["text_llm"]
            if self._value_free(step):
                parts.append("Suggested next step: " + step)
        if self.last_hits:
            open_hits = [
                h["title"]
                for h in self.last_hits
                if not h.get("locked") and self._value_free(h["title"])
            ]
            if open_hits:
                parts.append("Relevant help articles: " + "; ".join(open_hits[:2]) + ".")
        return " ".join(parts)

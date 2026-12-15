"""One call's banking state: link Arc's spans to the customer on file, run the
verification checklist, live assist and document retrieval, and tell the page.

Runs on this computer, after the redacting Arc Tagger. Originals come only from
Arc's vault (final sentences) and stay on the local page; anything meant for the
LLM goes through ``llm_note()``, which is value-free.
"""

from __future__ import annotations

import time
from collections.abc import Awaitable, Callable
from pathlib import Path

from loguru import logger

from .assist import LiveAssist
from .linker import link_update, llm_outcome, load_profile
from .verify import Verification

HERE = Path(__file__).parent
LINK_FAMILIES = {"entity", "number", "pii"}
MIN_QUERY_WORDS = 4  # shorter sentences ("Okay.", "Yes, please.") don't search

Send = Callable[[dict], Awaitable[None]]

_DIGIT_WORDS = {"0": ["zero", "oh"], "1": ["one"], "2": ["two"], "3": ["three"], "4": ["four"],
                "5": ["five"], "6": ["six"], "7": ["seven"], "8": ["eight"], "9": ["nine"]}
_TENS = {"2": "twenty", "3": "thirty", "4": "forty", "5": "fifty", "6": "sixty", "7": "seventy", "8": "eighty",
         "9": "ninety"}
_TEENS = {"10": "ten", "11": "eleven", "12": "twelve", "13": "thirteen", "14": "fourteen", "15": "fifteen",
          "16": "sixteen", "17": "seventeen", "18": "eighteen", "19": "nineteen"}


def _say_pair(two: str) -> str | None:
    """"44" -> "forty four", "12" -> "twelve"; None for 0x (said digit by digit)."""
    if two in _TEENS:
        return _TEENS[two]
    if two[0] in _TENS:
        return _TENS[two[0]] + ("" if two[1] == "0" else " " + _DIGIT_WORDS[two[1]][0])
    return None


def _spoken(digits: str) -> list[str]:
    """Common ways a caller says a digit string: digit by digit (zero or oh), and in pairs."""
    out = [" ".join(_DIGIT_WORDS[d][0] for d in digits), " ".join(_DIGIT_WORDS[d][-1] for d in digits)]
    if len(digits) == 4:
        a, b = _say_pair(digits[:2]), _say_pair(digits[2:])
        if a and b:
            out.append(f"{a} {b}")
    return list(dict.fromkeys(out))


def known_pii(profile: dict) -> dict[str, list[str]]:
    """Every value on file, in the forms people say it, for Arc's ``known_pii``: these are
    masked wherever they appear, whether or not the model spots them."""
    c = profile["customer"]
    names = [c["name"], *c.get("aliases", []), *c["name"].split()]
    for p in profile.get("payees", []):
        names.append(p["name"])
        if p.get("relation") in ("brother", "sister", "mother", "father", "son", "daughter", "friend"):
            names.append(p["name"].split()[0])  # people: the first name alone too
    cards = [k["last4"] for k in profile.get("cards", [])] + [a["last4"] for a in profile.get("accounts", []) if a.get("last4")]
    phone = "".join(ch for ch in c.get("phone", "") if ch.isdigit())
    y, m, d = c["dob"].split("-")
    month = ["", "january", "february", "march", "april", "may", "june", "july", "august", "september", "october",
             "november", "december"][int(m)]
    day = int(d)
    day_word = {1: "first", 2: "second", 3: "third", 5: "fifth", 8: "eighth", 9: "ninth", 12: "twelfth"}.get(
        day, None) or (_TEENS.get(str(day), "") + "th" if 10 <= day <= 19 else str(day))
    year_words = f"nineteen {_say_pair(y[2:])}" if y.startswith("19") else y
    dob = [c["dob"], f"{int(m)}/{day}/{y}", f"{m}/{d}/{y}", f"{month} {day} {y}", f"{month} {day_word} {year_words}",
           f"{day_word} of {month} {year_words}", f"{day_word} of {month} in {year_words}",
           f"{month} {day_word} {_say_pair(y[2:])}"]
    street = c.get("address", "").split(",")[0]
    num, _, rest = street.partition(" ")
    address = [street] + ([f"{_say_pair(num)} {rest}"] if len(num) == 2 and _say_pair(num) else []) + [c.get("address", "")]
    email = c.get("email", "")
    user, _, host = email.partition("@")
    return {
        "name": sorted(set(n for n in names if n), key=len, reverse=True),
        "card": [x for last4 in dict.fromkeys(cards) for x in [last4, *_spoken(last4)]],
        "phone": [phone, f"{phone[:3]} {phone[3:6]} {phone[6:]}", *_spoken(phone)] if phone else [],
        "email": [email, f"{user.replace('.', ' dot ')} at {host.replace('.', ' dot ')}"] if email else [],
        "address": [a for a in address if a],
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
        "customer": {k: c.get(k) for k in ("name", "id", "segment", "member_since", "preferred_name",
                                           "risk_flags", "notes")},
        "accounts": [{k: a.get(k) for k in ("label", "type", "currency", "balance", "last4")}
                     for a in profile.get("accounts", [])],
        "cards": [{k: k_.get(k) for k in ("brand", "kind", "last4", "status")} for k_ in profile.get("cards", [])],
        "payees": [{k: p.get(k) for k in ("id", "label", "name", "relation")} for p in profile.get("payees", [])],
        "recent": profile.get("transactions", [])[:3],
    }


class BankSession:
    """Per call. ``screen`` is "watch" (Maria on a call with someone) or "talk" (customer ↔ Ava)."""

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

    async def start(self):
        await self.send(page_profile(self.profile))
        await self.send({"type": "verify", **self.verify.snapshot()})

    def on_guard(self, msg: dict):
        """The guard graph's route (Talk), for live assist."""
        self.route = msg.get("route") or self.route

    def _originals(self, spans: list[dict], tokens: list[dict]) -> list[str | None]:
        """Each span's raw text: a masked span's value from the vault, by the numbered mask
        token that covers it; an unmasked span is its own original."""
        out = []
        for s in spans:
            text = s.get("text") or ""
            if not text.startswith("["):
                out.append(text)
                continue
            tok = next((t for t in tokens if t.get("action") == "mask"
                        and t.get("start", -1) <= s["start"] < t.get("end", -1)), None)
            value = self.vault.get(tok["text"]) if (self.vault and tok) else None
            out.append(value)  # None: not kept (interim, or no vault) -> no link
        return out

    async def on_tags(self, frame, speaker: str | None):
        """One Arc update. Links and verification on final sentences; assist and retrieval
        on each closed utterance."""
        if not frame.final:
            return
        upd = frame.update or {}
        tokens = frame.tokens or []
        lo = tokens[0]["start"] if tokens else 0
        hi = tokens[-1]["end"] if tokens else 0
        spans = [s for s in upd.get("spans") or []
                 if s.get("family") in LINK_FAMILIES and lo <= s.get("start", -1) < max(hi, lo + 1)]
        originals = self._originals(spans, tokens)
        words = [t.get("text", "") for t in tokens]
        try:
            links = link_update(spans, originals, self.profile, speaker, words=words)
        except Exception as e:  # a bad span must not end the call
            logger.warning(f"linking failed: {e}")
            links = []
        now = time.time()
        changed = []
        for lk in links:
            changed += self.verify.observe(lk, speaker, now)
        self.links += links
        if links:
            await self.send({"type": "entities", "speaker": speaker, "final": True, "items": links})
        snap = self.verify.snapshot()
        if changed or snap["level"] != self._level:
            self._level = snap["level"]
            await self.send({"type": "verify", **snap})

        hits, gated = [], None
        text = frame.text or ""
        idx = doc_index()
        if idx and len(text.split()) >= MIN_QUERY_WORDS:
            scopes = ("general", "account") if self.verify.allows("account") else ("general",)
            try:
                hits = idx.search(text, k=3, scopes=scopes)
            except Exception as e:
                logger.warning(f"document search failed: {e}")
            if any(h.get("locked") for h in hits):
                gated = "Verify the caller to open account documents"
            self.last_hits = hits
            await self.send({"type": "rag", "speaker": speaker, "query_masked": text,
                             "hits": hits, "gated": gated})

        for utt in upd.get("utterances") or []:
            self.last_assist = self.assist.observe(utt, speaker, links, snap, self.route, hits)
            await self.send({"type": "assist", **self.last_assist})

    def llm_note(self) -> str | None:
        """For Ava's next turn, value-free: verification state, what was resolved and the
        top suggestion. None when there's nothing new to say."""
        snap = self.verify.snapshot()
        parts = [{"none": "Identity: not verified yet.", "partial": "Identity: partly verified.",
                  "verified": "Identity: verified as the account holder (account details may be discussed).",
                  "failed": "Identity: verification failed; don't discuss the account."}[snap["level"]]]
        for lk in self.links[-4:]:
            o = llm_outcome(lk, self.profile)
            if o:
                parts.append(o[0].upper() + o[1:] + ".")
        if self.last_assist and self.last_assist.get("suggestions"):
            parts.append("Suggested next step: " + self.last_assist["suggestions"][0]["text_llm"])
        if self.last_hits:
            open_hits = [h["title"] for h in self.last_hits if not h.get("locked")]
            if open_hits:
                parts.append("Relevant help articles: " + "; ".join(open_hits[:2]) + ".")
        return " ".join(parts)

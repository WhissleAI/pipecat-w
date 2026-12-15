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
        "payees": [{k: p.get(k) for k in ("label", "name", "relation")} for p in profile.get("payees", [])],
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
        self.assist = LiveAssist(self.profile, screen=screen)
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

"""Identity verification: the checklist a bank agent runs before account work.

Required: the customer's full name plus one second factor (date of birth, the card's
last 4 digits, or the phone on file), as ``profile["verification"]`` says.

Rules (CONTRACT.md "Only the customer's own speech verifies"):

* Only links from speaker ``"user"`` (the customer: Talk's caller to Lulu, Watch's
  Maria) move factors. Links from ``"caller"`` (on Watch, the other party) are
  recorded in ``said_by_caller`` and never verify anyone: a scammer who recites
  Maria's name and card digits proves only that he has them. Speaker ``None`` is
  ignored.
* Only a link the speaker claims as their own (``claim == "self"``, set by
  ``linker.link_update`` from the words around it) moves a factor. "Maria Lopez is my
  mother" and "her card ends in ..." match the file and prove nothing.
* When a turn shows the speaker is someone else after all, ``retract()`` takes back
  what they had matched.
* An alias ("Maria") does not satisfy the name factor; the full name does.
* Two mismatches (any factors) fail verification for the session; ``failed`` is final.
* The other details on file (email, address, ZIP, customer ID, account digits) are checked
  and shown the same way. They are ``supporting``: they never verify or fail anyone.
* Repeats of the same observation (same factor, position and result, e.g. an interim
  then a final update of one phrase) count once.

Evidence strings are value-free (they come from ``linker.llm_outcome``), so a snapshot
can go to the LLM.
"""

from __future__ import annotations

from .linker import Link, llm_outcome

FACTOR_LABELS = {
    "name": "Full name",
    "dob": "Date of birth",
    "card_last4": "Card digits",
    "phone": "Phone number",
    "email": "Email",
    "address": "Address",
    "zip": "ZIP code",
    "customer_id": "Customer ID",
    "account": "Account digits",
}
MAX_MISMATCHES = 2


def factor_of(link: Link) -> str | None:
    """Which checklist factor a link speaks to, if any (only definite matches/mismatches)."""
    kind, field = link["kind"], link.get("field") or ""
    if kind == "account" and field.startswith("accounts[") and link["status"] == "known":
        return "account"
    if link["status"] not in ("verified", "mismatch"):
        return None
    if kind == "person" and field == "customer.name":
        return "name"
    if kind == "date" and field == "customer.dob":
        return "dob"
    if kind == "card" and field.startswith("cards["):
        return "card_last4"
    return {
        "customer.phone": "phone",
        "customer.email": "email",
        "customer.address": "address",
        "customer.zip": "zip",
        "customer.id": "customer_id",
    }.get(field)


class Verification:
    def __init__(self, profile: dict):
        self._profile = profile
        rules = profile.get("verification", {})
        self._second = tuple(rules.get("second_factor_any", ("dob", "card_last4", "phone")))
        self._supporting = tuple(rules.get("supporting", ()))
        self._factors = {
            fid: {
                "id": fid,
                "label": FACTOR_LABELS[fid],
                "state": "pending",
                "at": None,
                "evidence": None,
                "role": "name"
                if fid == "name"
                else "strong"
                if fid in self._second
                else "supporting",
                "mentioned": False,  # right, but said about someone else: proves nothing
            }
            for fid in ("name", *self._second, *self._supporting)
        }
        self._mismatches = 0
        self._failed = False
        self._seen: set[tuple] = set()
        self._said_by_caller: list[dict] = []

    # -- state -------------------------------------------------------------

    @property
    def level(self) -> str:
        if self._failed:
            return "failed"
        matched = {fid for fid, f in self._factors.items() if f["state"] == "matched"}
        if "name" in matched and matched & set(self._second):
            return "verified"
        return "partial" if matched - set(self._supporting) else "none"

    @property
    def factors(self) -> list[dict]:
        return [dict(f) for f in self._factors.values()]

    def allows(self, scope: str) -> bool:
        if scope == "general":
            return True
        if scope == "account":
            return self.level == "verified"
        return False

    def snapshot(self) -> dict:
        """The ``verify`` message body."""
        return {
            "level": self.level,
            "factors": self.factors,
            "unlocks": ["account"] if self.allows("account") else [],
            "said_by_caller": [dict(e) for e in self._said_by_caller],
            "mismatches": self._mismatches,
        }

    # -- input -------------------------------------------------------------

    def observe(self, link: Link | None, speaker: str | None, at: float) -> list[dict]:
        """Feed one Link; returns the events that changed (empty if nothing did)."""
        if not link:
            return []
        if speaker == "caller":
            return self._note_caller(link, at)
        fid = factor_of(link)
        if (
            speaker == "user"
            and link.get("claim") == "mention"
            and link["status"] != "mismatch"
            and fid in self._factors
        ):
            factor = self._factors[fid]
            if factor["mentioned"] or factor["state"] != "pending":
                return []
            factor["mentioned"] = True
            return [{"type": "factor", **factor}]
        if speaker != "user" or link.get("claim") != "self":
            return []
        if fid is None or fid not in self._factors or self._failed:
            return []
        state = "mismatch" if link["status"] == "mismatch" else "matched"
        key = (fid, link["start"], link["end"], state)
        if key in self._seen:
            return []
        self._seen.add(key)

        before = self.level
        factor = self._factors[fid]
        changed = factor["state"] != state
        factor.update(state=state, at=at, evidence=llm_outcome(link, self._profile))
        if state == "mismatch" and fid in self._supporting:
            changed = True  # an old address is not an impostor: shown, not counted
        elif state == "mismatch":
            self._mismatches += 1
            changed = True  # every mismatch is news: it brings failure closer
            if self._mismatches >= MAX_MISMATCHES:
                self._failed = True
        events = [{"type": "factor", **factor}] if changed else []
        if self.level != before:
            events.append({"type": "level", "from": before, "to": self.level, "at": at})
        return events

    def retract(self, at: float) -> list[dict]:
        """The speaker turned out to be someone else: matched factors go back to pending.

        Mismatches stay counted, so this is no way to reset failed attempts.
        """
        before = self.level
        events = []
        for factor in self._factors.values():
            if factor["state"] == "matched":
                factor.update(state="pending", at=None, evidence=None)
                events.append({"type": "factor", **factor})
        if self.level != before:
            events.append({"type": "level", "from": before, "to": self.level, "at": at})
        return events

    def _note_caller(self, link: Link, at: float) -> list[dict]:
        # Only details that touch the profile are worth flagging ("caller knows the card").
        if link["status"] not in ("verified", "known", "mismatch"):
            return []
        entry = {
            "kind": link["kind"],
            "label": FACTOR_LABELS.get(factor_of(link) or ""),
            "status": link["status"],
            "field": link.get("field"),
            "at": at,
            # what the other side knows is the point here, whoever they say it about
            "evidence": llm_outcome({**link, "claim": "self"}, self._profile),
        }
        if any(
            e["field"] == entry["field"] and e["status"] == entry["status"]
            for e in self._said_by_caller
        ):
            return []
        self._said_by_caller.append(entry)
        return [{"type": "said_by_caller", **entry}]

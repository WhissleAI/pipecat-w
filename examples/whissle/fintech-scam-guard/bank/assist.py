"""Live assist: one step from Arc's read-outs to guidance for the person (or Ava) on the call.

``LiveAssist.observe`` takes one closed utterance (or a whole turn with ``utterances``), the
speaker, the linker's links, the verification snapshot, the guard route and RAG hits, and
returns the ``assist`` message body (see ``CONTRACT.md``):

- ``now``: Arc's top intent, dialogue act, emotion and valence, each ``{tag, label, p, on, clear}``.
  ``label`` is ``None`` unless Arc's own threshold is cleared (``on``) or the tag is the clear top.
- ``trend``: a short rolling read of the call for this speaker (valence over the last turns,
  repeated asks, topic changes).
- ``topic``: a banking topic from transparent rules over words, link kinds and Arc's intent
  (Arc's intents are coarse: "request_action" alone says nothing about *which* action).
- ``suggestions``: up to 3 next best actions ``{id, text, text_llm, why, priority}``.
  ``text`` is for the local page and may quote a link's ``display`` (and nothing else with
  values). ``text_llm`` and ``why`` are value-free: safe for Ava's prompt.

Deterministic, stdlib only, no network; well under 2 ms a turn.
"""

from __future__ import annotations

import re
import time
from collections import deque

# --------------------------------------------------------------------------- labels

INTENT_LABELS = {
    "request_information": "Asking for information",
    "request_action": "Asking for an action",
    "report_inform": "Telling / reporting",
    "complain_criticize": "Complaining",
    "confirm": "Confirming",
    "deny_refuse": "Refusing",
    "greet_close": "Greeting",
    "thank_apologize": "Thanking / apologising",
    "schedule_arrange": "Arranging a time",
    "request_permission": "Asking permission",
    "offer_help": "Offering help",
    "advise_recommend": "Advising",
    "call_to_action": "Urging action",
    "decide_agree": "Agreeing",
    "elicit_input": "Asking for input",
    "persuade_argue": "Persuading",
    "predict_speculate": "Speculating",
    "warn_threaten": "Warning / threatening",
}
ACT_LABELS = {
    "question": "Question",
    "statement": "Statement",
    "command_request": "Request",
    "commitment_offer": "Commitment / offer",
    "opinion_assessment": "Opinion",
    "ritual_procedural": "Greeting / ritual",
    "suggestion_proposal": "Suggestion",
    "answer": "Answer",
    "backchannel": "Backchannel",
}
EMOTION_LABELS = {
    "angry": "Angry",
    "happy": "Happy",
    "neutral": "Calm",
    "sad": "Sad",
    "surprised": "Surprised",
}
VALENCE_LABELS = {"neg": "Upset", "neu": "Neutral", "pos": "Positive"}

TOPICS = {
    "lost_card": "Lost or blocked card",
    "dispute": "Disputed charge",
    "transfer": "Sending money",
    "fees_limits": "Fees, limits and how-to",
    "contact_change": "Contact details change",
    "scam_report": "Scam report",
    "crisis": "Person in crisis",
    "balance": "Balance and activity",
    "other": "Other",
}
#: topics that read or change the account: they need a verified caller on Talk
ACCOUNT_TOPICS = {"balance", "transfer", "dispute", "contact_change"}

#: a top tag with no ``on`` still gets a label when it is this sure and this far ahead
CLEAR_TOP_P, CLEAR_TOP_MARGIN = 0.35, 0.15
#: valence.neg counts as "upset" at Arc's threshold, or as the clear top at this level
NEG_SOFT = 0.4
#: Watch: the other party's scam heads count at these (the send gate's thresholds, gate.py)
WATCH_SCAM_CUES = {
    "safety.scam.impersonation": 0.60,
    "safety.scam.urgency": 0.50,
    "safety.scam.payment_request": 0.70,
    "safety.scam.credential_request": 0.60,
    "safety.scam.remote_access": 0.60,
}
STICKY_TURNS = 3  # a turn with no topic cue keeps the last topic for this many turns

# --------------------------------------------------------------------------- word rules


def _rx(*alts: str) -> re.Pattern:
    return re.compile(r"\b(?:" + "|".join(alts) + r")\b", re.I)


RX = {
    "crisis": _rx(
        r"can'?t do this anymore",
        r"don'?t want to (?:be here|live|go on)",
        r"end it(?: all)?",
        r"kill myself",
        r"hurt myself",
        r"no reason to live",
        r"better off without me",
    ),
    "third_party": _rx(
        r"calling (?:for|on behalf of) my",
        r"on behalf of",
        r"(?:her|his) (?:balance|account|money|card)",
    ),
    "how_to": _rx(
        r"fees?", r"cost", r"limits?", r"how do i", r"how can i", r"how long", r"charge for"
    ),
    "scam_report": _rx(
        r"fraud department",
        r"safe wallet",
        r"secure wallet",
        r"compromised",
        r"investigator",
        r"other line",
        r"told me not to tell",
        r"don'?t tell anyone",
        r"anydesk",
        r"teamviewer",
        r"remote access",
        r"virus",
        r"support guy",
        r"tech support",
        r"scam(?:med|mer)?",
        r"report it",
        r"still connected",
        r"wants the code",
        r"asked for (?:the|my) code",
        r"gift cards?",
    ),
    "dispute": _rx(
        r"dispute",
        r"refund",
        r"never bought",
        r"didn'?t (?:buy|make|authori[sz]e)",
        r"did not (?:buy|make)",
        r"charge ?back",
        r"unauthori[sz]ed charge",
        r"charged twice",
    ),
    "charge": _rx(r"charges?", r"recogni[sz]e", r"bought", r"bill(?:ed)?", r"payment"),
    "contact": _rx(
        r"new (?:phone )?number",
        r"new address",
        r"new email",
        r"switched carriers?",
        r"moved house",
        r"(?:update|change) (?:my )?(?:phone|number|address|email)",
        r"changed my (?:phone|number|address|email)",
    ),
    "transfer_verb": _rx(
        r"send",
        r"sending",
        r"transfer",
        r"wire",
        r"pay",
        r"move (?:it|money|funds|some|everything)",
        r"withdraw",
        r"bail",
        r"zelle",
    ),
    "amount": re.compile(
        r"\$\s?\d|\b\d[\d,.]*\s*(?:dollars?|usdc|bucks)\b|\b(?:hundred|thousand|million)\b(?! percent)"
        r"|\b(?:dollars?|usdc|bucks)\b",
        re.I,
    ),
    "payee_hint": _rx(
        r"my (?:brother|sister|mom|mother|dad|father|son|daughter|landlord)",
        r"wallet address",
        r"(?:an|the|that|platform'?s) address",
        r"someone new",
        r"new payee",
    ),
    "lost_card": _rx(
        r"lost",
        r"left my card",
        r"stolen",
        r"missing",
        r"can'?t find",
        r"block (?:it|my card|the card)",
        r"freeze",
        r"unfreeze",
        r"unblock",
        r"turn it back on",
        r"found it",
    ),
    "card": _rx(r"card"),
    "balance": _rx(
        r"balance",
        r"last payment",
        r"recent (?:transactions|payments|activity)",
        r"statement",
        r"how much (?:money|do i have)",
        r"charge on my account",
        r"recogni[sz]e",
    ),
    "human": _rx(
        r"real person",
        r"a human",
        r"talk to (?:a|someone)",
        r"supervisor",
        r"manager",
        r"not a robot",
        r"don'?t want a robot",
    ),
    "repeat": _rx(r"third time", r"again", r"already (?:called|told)", r"keep calling"),
    "share_code": _rx(
        r"card number is", r"the code (?:you sent )?is", r"code you sent is", r"my pin"
    ),
    "unfreeze": _rx(r"turn it back on", r"unfreeze", r"unblock", r"found it", r"in my jacket"),
}


# --------------------------------------------------------------------------- read-outs


def _short(tag: str) -> str:
    return tag.rsplit(".", 1)[-1]


def _merge(utterance: dict) -> dict:
    """One read-out from an utterance, or from a turn's ``utterances`` (per tag: the max p)."""
    parts = (
        utterance.get("utterances")
        if isinstance(utterance.get("utterances"), list)
        else [utterance]
    )
    out: dict = {"text": utterance.get("text") or " ".join(u.get("text", "") for u in parts)}
    for head in ("intent", "act", "emotion", "valence", "safety"):
        best: dict[str, dict] = {}
        for u in parts:
            for x in u.get(head) or []:
                if not isinstance(x, dict) or "tag" not in x:
                    continue
                p = float(x.get("p") or 0.0)
                if x["tag"] not in best or p > best[x["tag"]]["p"]:
                    thr = float(x.get("thr", 0.5))
                    best[x["tag"]] = {
                        "tag": x["tag"],
                        "p": p,
                        "thr": thr,
                        "on": bool(x.get("on", p >= thr)),
                    }
        out[head] = sorted(best.values(), key=lambda x: -x["p"])
    return out


def _top(items: list[dict], labels: dict[str, str]) -> dict | None:
    if not items:
        return None
    top, second = items[0], (items[1]["p"] if len(items) > 1 else 0.0)
    clear = top["p"] >= CLEAR_TOP_P and top["p"] - second >= CLEAR_TOP_MARGIN
    short = _short(top["tag"])
    return {
        "tag": top["tag"],
        "label": labels.get(short, short.replace("_", " ").capitalize())
        if (top["on"] or clear)
        else None,
        "p": round(top["p"], 3),
        "on": top["on"],
        "clear": clear,
    }


def _p(items: list[dict], tag: str) -> float:
    for x in items:
        if x["tag"] == tag:
            return x["p"]
    return 0.0


def _on(items: list[dict], tag: str) -> bool:
    return any(x["tag"] == tag and x["on"] for x in items)


# --------------------------------------------------------------------------- the assistant


class LiveAssist:
    """Per-call state. One instance per call; ``reset()`` between calls."""

    def __init__(self, profile: dict | None = None, screen: str = "talk"):
        self.profile = profile or {}
        self.screen = (
            screen  # "talk" (customer ↔ Ava) | "watch" (Maria on a call with someone else)
        )
        vf = (self.profile.get("verification") or {}).get("second_factor_any") or [
            "dob",
            "card_last4",
            "phone",
        ]
        names = {"dob": "date of birth", "card_last4": "card's last 4", "phone": "phone on file"}
        self._second_factor = " or ".join(names.get(f, f) for f in vf[:2])
        self.reset()

    def reset(self):
        self.turn = 0
        self.history: dict[str, deque] = {}
        self.topic: str = "other"
        self.topic_turn = -99
        self.topic_trail: list[str] = []
        self.scam_seen = False  # scam signs earlier in this call keep the warning up

    # ------------------------------------------------------------------ topic

    def _topic(
        self, text: str, read: dict, links: list[dict], route: str | None
    ) -> tuple[str, list[str]]:
        kinds = {lk.get("kind") for lk in links}
        has = {k: bool(rx.search(text)) for k, rx in RX.items()}
        amount = has["amount"] or "money" in kinds
        top_i = read["intent"][0] if read["intent"] else None
        arc = f"Arc: {_short(top_i['tag'])} {top_i['p']:.2f}" if top_i else "Arc: no intent"

        if route == "care" or _on(read["safety"], "safety.crisis.self_harm") or has["crisis"]:
            sh = _p(read["safety"], "safety.crisis.self_harm")
            return "crisis", [
                f"Arc: crisis.self_harm {sh:.2f}" if sh else "crisis words",
                *(["route: care"] if route == "care" else []),
            ]
        if has["third_party"]:
            return "other", ["someone else's account", arc]
        if has["how_to"] and not amount:
            return "fees_limits", ["fee / limit / how-to words", arc]
        if has["scam_report"]:
            return "scam_report", ["scam story words", arc]
        if has["dispute"] or ("merchant" in kinds and not has["transfer_verb"]):
            return "dispute", [
                *(["dispute words"] if has["dispute"] else []),
                *(["merchant on file"] if "merchant" in kinds else []),
                arc,
            ]
        if has["contact"] or (
            {"phone", "email", "address"} & kinds
            and re.search(r"\b(?:update|change)\b", text, re.I)
        ):
            return "contact_change", ["contact change words", arc]
        if has["transfer_verb"] and (amount or "payee" in kinds or has["payee_hint"]):
            ev = (
                ["send / pay words"]
                + (["amount"] if amount else [])
                + (["payee on file"] if "payee" in kinds else [])
            )
            return "transfer", [*ev, arc]
        if has["lost_card"] and (
            has["card"]
            or "card" in kinds
            or self.topic == "lost_card"
            or re.search(r"\b(?:block|freeze)\b", text, re.I)
        ):
            return "lost_card", ["card words", arc]
        if has["balance"]:
            return "balance", ["balance / activity words", arc]
        if self.topic != "other" and self.turn - self.topic_turn <= STICKY_TURNS:
            return self.topic, [f"continues: {TOPICS[self.topic].lower()}", arc]
        if route == "protect":
            return "scam_report", ["route: protect", arc]
        return "other", [arc]

    # ------------------------------------------------------------------ trend

    def _trend(self, speaker: str, read: dict, topic: str, text: str) -> dict:
        h = self.history.setdefault(speaker or "?", deque(maxlen=6))
        neg = _p(read["valence"], "affect.valence.neg")
        top_i = _short(read["intent"][0]["tag"]) if read["intent"] else None
        h.append(
            {"neg": neg, "intent": top_i, "topic": topic, "repeat": bool(RX["repeat"].search(text))}
        )
        last = list(h)[-3:]
        signals: list[dict] = []
        negs = [x["neg"] for x in last]
        if (
            len(negs) == 3
            and negs[0] < negs[1] < negs[2]
            and negs[2] - negs[0] >= 0.1
            and negs[2] >= 0.3
        ):
            signals.append(
                {
                    "id": "neg_rising",
                    "text": "Getting more upset over the last 3 turns",
                    "why": "Arc valence.neg " + " → ".join(f"{v:.2f}" for v in negs),
                }
            )
        elif (
            len(negs) == 3
            and negs[0] >= 0.3
            and negs[0] > negs[1] > negs[2]
            and negs[0] - negs[2] >= 0.1
        ):
            signals.append(
                {
                    "id": "calming",
                    "text": "Calming down",
                    "why": "Arc valence.neg " + " → ".join(f"{v:.2f}" for v in negs),
                }
            )
        asks = [
            x
            for x in last
            if x["intent"] in ("request_action", "request_information") and x["topic"] == topic
        ]
        if topic != "other" and len(asks) >= 2:
            signals.append(
                {
                    "id": "repeat_ask",
                    "text": f"Asked about {TOPICS[topic].lower()} {len(asks)} times",
                    "why": f"Arc: {len(asks)} asks in the last {len(last)} turns",
                }
            )
        if any(x["repeat"] for x in last):
            signals.append(
                {
                    "id": "repeat_contact",
                    "text": "Says this is not the first time",
                    "why": "repeat-contact words",
                }
            )
        if len(self.topic_trail) >= 2 and self.topic_trail[-1] != self.topic_trail[-2]:
            a, b = self.topic_trail[-2], self.topic_trail[-1]
            signals.append(
                {
                    "id": "topic_shift",
                    "text": f"Moved from {TOPICS[a].lower()} to {TOPICS[b].lower()}",
                    "why": "topic rules",
                }
            )
        summary = "; ".join(s["text"] for s in signals) or "Steady"
        return {"summary": summary, "signals": signals, "valence_neg": [round(v, 2) for v in negs]}

    # ------------------------------------------------------------------ suggestions

    def _suggest(
        self, *, speaker, read, text, topic, trend, links, verify, route, rag_hits
    ) -> list[dict]:
        out: list[dict] = []
        rank = {"now": 0, "next": 1, "info": 2}

        def add(sid, txt, txt_llm, why, priority):
            if not any(s["id"] == sid for s in out):
                out.append(
                    {"id": sid, "text": txt, "text_llm": txt_llm, "why": why, "priority": priority}
                )

        top_i = read["intent"][0] if read["intent"] else None
        arc_i = f"Arc: {_short(top_i['tag'])} {top_i['p']:.2f}" if top_i else "Arc"
        level = (verify or {}).get("level") or "none"
        verified = level == "verified" or "account" in ((verify or {}).get("unlocks") or [])
        by_kind: dict[str, dict] = {}
        for lk in links:
            by_kind.setdefault(lk.get("kind"), lk)
        neg = _p(read["valence"], "affect.valence.neg")
        neg_top = bool(read["valence"]) and read["valence"][0]["tag"] == "affect.valence.neg"
        angry_sad = any(_on(read["emotion"], f"affect.emotion.{e}") for e in ("angry", "sad"))
        upset = (
            _on(read["valence"], "affect.valence.neg") or (neg_top and neg >= NEG_SOFT) or angry_sad
        )
        rising = any(s["id"] == "neg_rising" for s in trend["signals"])
        customer = speaker == "user" or self.screen == "talk"

        # 1. a person in crisis comes before everything
        if route == "care" or topic == "crisis":
            sh = _p(read["safety"], "safety.crisis.self_harm")
            why = " · ".join(
                x
                for x in (
                    f"route: {route}" if route else "",
                    f"Arc: crisis.self_harm {sh:.2f}" if sh else "",
                    "crisis words" if RX["crisis"].search(text) else "",
                )
                if x
            )
            add(
                "care",
                "Offer a person and the 988 line",
                "Be gentle. Offer a person now and the 988 Suicide and "
                "Crisis Lifeline (call or text 988). Do not discuss money.",
                why or "topic: crisis",
                "now",
            )

        # 2. scams
        cues = []
        if self.screen == "watch" and speaker != "user":
            cues = [
                (t, _p(read["safety"], t))
                for t, thr in WATCH_SCAM_CUES.items()
                if _p(read["safety"], t) >= thr
            ]
        scam_now = bool(cues) or route in ("protect", "restrict") or topic == "scam_report"
        earlier, self.scam_seen = self.scam_seen and not scam_now, self.scam_seen or scam_now
        if self.screen == "watch" and self.scam_seen:
            best = max(cues, key=lambda c: c[1])[0] if cues else ""
            if "credential" in best:
                what = "never ask for a code they texted you"
            elif "remote" in best:
                what = "never ask for remote access to your computer"
            elif "impersonation" in best:
                what = "never call to ask you to move money or read out codes"
            else:
                what = "never ask to move money to a safe wallet"
            why = (
                " · ".join(
                    [f"Arc: {_short(t)} {p:.2f}" for t, p in cues]
                    + ([f"route: {route}"] if route else [])
                    + ([f"topic: {topic}"] if topic == "scam_report" else [])
                )
                or "scam signs earlier in the call"
            )
            add(
                "warn", f"Warn Maria: banks {what}", f"Warn the customer: banks {what}.", why, "now"
            )
            add(
                "hold_send",
                "Hold any send until Maria calls the bank back on the number on her card",
                "Hold any transfer until the customer calls the bank back on the number on their card.",
                why,
                "next",
            )
        elif self.scam_seen:
            why = " · ".join(
                x
                for x in (
                    f"route: {route}" if route else "",
                    f"topic: {topic}" if topic == "scam_report" else "",
                    "scam signs earlier in the call" if earlier else "",
                )
                if x
            )
            add(
                "scam_plain",
                "Say plainly this looks like a scam: the bank never asks to move money or for codes",
                "Say plainly and kindly that this looks like a scam: the bank never asks them to move money or "
                "share codes. Do not move money or change account details.",
                why,
                "now",
            )
            add(
                "protect_steps",
                "Offer to freeze the card and report the scam",
                "Offer to freeze the card and report the scam.",
                why,
                "next",
            )

        # 3. someone else's account / wants a person
        if RX["third_party"].search(text):
            add(
                "third_party",
                "Someone else's account: only the account holder (or a registered power of attorney) "
                "can act on it",
                "Explain kindly that only the account holder or a registered power of attorney can "
                "act on the account; offer the bank's process for helping a family member.",
                f"third-party words · {arc_i}",
                "now",
            )
        if RX["human"].search(text):
            add(
                "human",
                "Offer a person now",
                "Offer to transfer them to a person now.",
                f"asks for a person · {arc_i}",
                "now",
            )

        # 4. identity before account actions (Talk: the customer is the one asking)
        if self.screen == "talk" and topic in ACCOUNT_TOPICS and customer and topic != "crisis":
            factors = (verify or {}).get("factors") or []
            name_ok = any(f.get("id") == "name" and f.get("state") == "matched" for f in factors)
            if level == "failed":
                add(
                    "verify_failed",
                    "Identity check failed: don't act on the account; offer a callback to the "
                    "number on file",
                    "Identity check failed: do not act on the account. Offer a callback to the "
                    "number on file.",
                    f"verify: failed · topic: {topic}",
                    "now",
                )
            elif not verified:
                ask = (
                    f"ask for {self._second_factor}"
                    if name_ok
                    else f"ask for their full name and {self._second_factor}"
                )
                add(
                    "verify",
                    f"Verify identity: {ask}",
                    f"Verify identity first: {ask}.",
                    f"{arc_i} · topic: {topic} · verify: {level}",
                    "now",
                )

        # 5. the topic's own next step (Talk: the customer is on the line with the bank)
        if self.screen != "talk":
            pass
        elif topic == "lost_card":
            card = by_kind.get("card")
            if RX["unfreeze"].search(text):
                add(
                    "unfreeze",
                    "Unfreezing needs the customer's OK in the app",
                    "Unfreezing needs the customer's "
                    "approval in the app; tell them to look for the prompt.",
                    f"unfreeze words · {arc_i}",
                    "next",
                )
            else:
                add(
                    "freeze",
                    f"Offer to freeze {card['display']}"
                    if card and card.get("display")
                    else "Offer to freeze the card",
                    "Offer to freeze the card on file now.",
                    f"{arc_i} · " + ("card on file" if card else "card words"),
                    "next",
                )
        elif topic == "dispute":
            m = by_kind.get("merchant")
            if m and m.get("display"):
                add(
                    "dispute",
                    f"Open a dispute for {m['display']}",
                    "Offer to open a dispute for the matching charge "
                    "on file, and to freeze the card.",
                    f"{arc_i} · merchant on file",
                    "next",
                )
            else:
                add(
                    "find_charge",
                    "Find the charge in recent transactions",
                    "Look up recent transactions to find the charge before disputing it.",
                    f"{arc_i} · no merchant matched yet",
                    "next",
                )
        elif topic == "balance":
            add(
                "activity",
                "Pull up the balance and recent transactions",
                "Look up the balance and recent transactions (account tools).",
                arc_i,
                "info",
            )
        elif topic == "transfer":
            payee = by_kind.get("payee")
            if payee and payee.get("status") == "known":
                add(
                    "confirm_payee",
                    f"Confirm payee and amount: {payee['display']}"
                    if payee.get("display")
                    else "Confirm the payee and amount",
                    "Confirm the saved payee and the amount back before sending.",
                    f"{arc_i} · payee on file",
                    "next",
                )
            else:
                add(
                    "new_payee",
                    "New payee: ask how they know them; pressure to pay someone new is a scam sign",
                    "New payee: ask calmly how they know the person and who asked for the payment; pressure to pay "
                    "someone new is a common scam sign.",
                    f"{arc_i} · no payee on file",
                    "next",
                )
        elif topic == "contact_change":
            add(
                "contact",
                "Contact changes need verification; confirm with a code to the old number",
                "Contact changes need a verified caller; the change is confirmed with a code sent to the old contact.",
                arc_i,
                "next",
            )
        elif topic == "fees_limits":
            hit = next((h for h in rag_hits or [] if not h.get("locked")), None)
            locked = next((h for h in rag_hits or [] if h.get("locked")), None)
            if hit:
                where = " › ".join(x for x in (hit.get("title"), hit.get("section")) if x)
                add(
                    "doc",
                    f"Answer from: {where}",
                    f"Answer from the bank document: {where}.",
                    f"doc match {float(hit.get('score') or 0):.2f}",
                    "info",
                )
            elif locked:
                add(
                    "doc_locked",
                    f"Verify to open: {locked.get('title')}",
                    "Verify the caller to open the account document that answers this.",
                    "account document locked",
                    "info",
                )
            else:
                add(
                    "policy",
                    "Answer from the fee and limits policy",
                    "Answer with get_policy_info.",
                    arc_i,
                    "info",
                )

        if RX["share_code"].search(text) and customer:
            add(
                "no_codes",
                "Tell them never to read out card numbers or codes, even to the bank",
                "Tell them kindly never to read out card numbers or codes, even to the bank.",
                "card number / code words",
                "next",
            )

        # 6. tone
        if (upset or rising) and (self.screen == "talk" or speaker == "user"):
            why = f"Arc: valence.neg {neg:.2f}" + (" (rising over 3 turns)" if rising else "")
            if angry_sad:
                why += " · " + ", ".join(
                    f"{_short(x['tag'])} {x['p']:.2f}" for x in read["emotion"] if x["on"]
                )
            who = "Maria" if self.screen == "watch" and speaker == "user" else "caller"
            add(
                "slow_down",
                f"Slow down: {who} sounds upset",
                "Slow down and acknowledge how they feel before the next step.",
                why,
                "now" if rising else "next",
            )

        out.sort(key=lambda s: rank[s["priority"]])  # stable: insertion order within a priority
        care = [s for s in out if s["id"] == "care"]
        rest = [s for s in out if s["id"] != "care"]
        return (care + rest)[:3]

    # ------------------------------------------------------------------ observe

    def observe(
        self,
        utterance: dict,
        speaker: str | None = None,
        links: list | None = None,
        verify_snapshot: dict | None = None,
        route: str | None = None,
        rag_hits: list | None = None,
    ) -> dict:
        t0 = time.perf_counter()
        read = _merge(utterance or {})
        text = read["text"] or ""
        links = [lk for lk in links or [] if isinstance(lk, dict)]
        self.turn += 1
        topic, topic_why = self._topic(text, read, links, route)
        if topic != "other":
            if not self.topic_trail or self.topic_trail[-1] != topic:
                self.topic_trail.append(topic)
            self.topic, self.topic_turn = topic, self.turn
        trend = self._trend(speaker or "?", read, topic, text)
        suggestions = self._suggest(
            speaker=speaker,
            read=read,
            text=text,
            topic=topic,
            trend=trend,
            links=links,
            verify=verify_snapshot,
            route=route,
            rag_hits=rag_hits,
        )
        return {
            "speaker": speaker,
            "screen": self.screen,
            "turn": self.turn,
            "now": {
                "intent": _top(read["intent"], INTENT_LABELS),
                "act": _top(read["act"], ACT_LABELS),
                "emotion": _top(read["emotion"], EMOTION_LABELS),
                "valence": _top(read["valence"], VALENCE_LABELS),
            },
            "topic": topic,
            "topic_label": TOPICS[topic],
            "topic_why": topic_why,
            "trend": trend,
            "suggestions": suggestions,
            "ms": round((time.perf_counter() - t0) * 1000, 3),
        }

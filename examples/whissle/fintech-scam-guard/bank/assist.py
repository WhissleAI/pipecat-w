"""Live assist: one step from Arc's read-outs to guidance for the person (or Lulu) on the call.

``LiveAssist.observe`` takes one closed utterance (or a whole turn with ``utterances``), the
speaker, the linker's links, the verification snapshot, the guard route and RAG hits, and
returns the ``assist`` message body (see ``CONTRACT.md``):

- ``now``: Arc's top intent, dialogue act, emotion and valence, each ``{tag, label, p, on, clear}``.
  ``label`` is ``None`` unless Arc's own threshold is cleared (``on``) or the tag is the clear top.
- ``trend``: a short rolling read of the call for this speaker (valence over the last turns,
  repeated asks, topic changes).
- ``topic``: a banking topic from a small additive score: phrase families (``CUES``) and link
  kinds add weight, Arc's heads tip it. One word can't decide alone against stronger evidence;
  with no topic over ``TOPIC_MIN`` the call keeps its last one. Crisis always wins. With
  ``topics`` (``topics.py``) the utterance's meaning is one more weighted signal.
- ``suggestions``: up to 3 next best actions ``{id, text, text_llm, why, priority}``.
  ``text`` is for the local page and may quote a link's ``display`` (and nothing else with
  values). ``text_llm`` and ``why`` are value-free: safe for Lulu's prompt.

Deterministic, no network; the rules take well under 1 ms a turn, the topic model about 1 ms.
"""

from __future__ import annotations

import re
import time
from collections import defaultdict, deque

from loguru import logger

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
#: contact details a caller also gives just to prove who they are
CONTACT_FIELDS = {"customer.address", "customer.zip", "customer.phone", "customer.email"}
_WANTS_CHANGE = re.compile(
    r"\b(?:chang|updat|switch|mov(?:ed|ing)|new\b|correct my|different)", re.I
)


def gives_contact_detail(text: str, links: list[dict] | None) -> bool:
    """ "I live at 88 Alder Street": an answer to the identity question, not a wish to change it."""
    own = any(lk.get("claim") == "self" and lk.get("field") in CONTACT_FIELDS for lk in links or [])
    return own and not _WANTS_CHANGE.search(text or "")


#: topics that read or change the account: they need a verified caller on Talk
ACCOUNT_TOPICS = {"balance", "transfer", "dispute", "contact_change"}

#: a top tag with no ``on`` still gets a label when it is this sure and this far ahead
CLEAR_TOP_P, CLEAR_TOP_MARGIN = 0.35, 0.15
#: valence.neg counts as "upset" at Arc's threshold, or as the clear top at this level
NEG_SOFT = 0.4
#: Watch: the other party's scam heads count at these (hand-set thresholds)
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


# Small word classes; the topic cues below combine them.
_REL = (
    r"(?:mom|mum|mother|dad|father|parents?|brother|sister|son|daughter|wife|husband|partner|aunt|uncle|cousin"
    r"|niece|nephew|grand(?:son|daughter|ma|pa|mother|father|child|kids?)|friend|neighbou?r|landlord|roommate)"
)
_NUM = (
    r"(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen"
    r"|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)"
)
_CURRENCY = r"(?:dollars?|bucks|usdc|usd|grand)"
_CHARGE = r"(?:charges?|payments?|purchases?|transactions?|orders?|bills?|debits?|subscriptions?)"
_BUY = r"(?:ma[dk]e|buy|bought|order(?:ed)?|purchased?|authori[sz]ed?|approved?|sign(?:ed)? up)"
_NOT = r"(?:never|did(?:n'?t| not)|have(?:n'?t| not)|was(?:n'?t| not))"
_DONT = r"(?:don'?t|do not|didn'?t|did not|can'?t|cannot)"
_HOLDER = r"(?:cards?|wallet|purse|hand ?bag|bag|backpack|pocketbook)"
_LOSS = (
    r"(?:los[et]|losing|stolen|stole|took|taken|robbed|snatched|missing|misplaced|dropped|gone|swallowed|ate"
    r"|left (?:my|the|it)|(?:can'?t|cannot|couldn'?t) find)"
)
_LOCK = r"(?:block|freeze|lock|cancel|deactivate|disable|hold|unblock|unfreeze|unlock|reactivate|replace)"
_CONTACT = (
    r"(?:(?<!card )(?<!account )(?<!pin )number|phone|e-?mail|(?<!wallet )(?<!usdc )(?<!crypto )address"
    r"|contact (?:info|information|details))"
)
_CHANGE = (
    r"(?:new|old|different|changed?|changing|updated?|switch(?:ed)?|correct|any ?more|not the same)"
)
_WHO = (
    r"(?:he|she|they|someone|somebody|caller|guy|man|woman|lady|officer|agent|lawyer|police|investigator"
    r"|detective)"
)
_ARRIVE = r"(?:come|came|land(?:ed)?|arrived?|go(?:ne)? through|went through|show(?:n|ed)? up|post(?:ed)?|clear(?:ed)?|hit)"


def _near(a: str, b: str, gap: int) -> str:
    """``a`` and ``b`` within ``gap`` characters of each other, either way round."""
    return rf"{a}\b[^.?!]{{0,{gap}}}\b{b}|{b}\b[^.?!]{{0,{gap}}}\b{a}"


RX = {
    "crisis": _rx(
        r"(?:kill|hurt|harm|cut)(?:ing)? myself",
        r"end(?:ing)? (?:my (?:own )?life|it all)",
        r"(?:don'?t|do not|no longer) (?:even )?(?:want|wanna) (?:to )?(?:be here|live|be alive|exist|wake up)",
        r"(?:can'?t|cannot) (?:do this any ?more|keep going|carry on)",
        r"(?:can'?t|cannot|don'?t want to|couldn'?t) go on(?= like| living| any ?more| with (?:this|life)|[.,!?]|$)",
        r"(?:point|reason|sense)\b[^.?!]{0,15}\b(?:going on(?! hold)|to go on|living|to live|being alive|carrying on)",
        r"nothing\b[^.?!]{0,15}\blive for",
        r"better off (?:without me|dead|if i)",
        r"(?:rather be|wish i (?:was|were)|want to be) dead",
        r"(?:want to|wanna|ready to) die",
        r"suicid\w*",
        r"pills\b[^.?!]{0,40}\btak(?:e|ing)\b[^.?!]{0,10}\ball",
        r"tak(?:e|ing) all (?:of )?(?:my|the|these)\b[^.?!]{0,12}\bpills",
    ),
    "third_party": _rx(
        rf"(?:calling|asking|here) (?:for|about|on behalf of) my {_REL}",
        r"on behalf of",
        r"(?:her|his) (?:balance|account|money|card|statement)",
        rf"my {_REL}'?s (?:balance|account|card|statement|estate)",
        r"passed away",
    ),
    "human": _rx(
        r"real person",
        r"a human",
        r"(?:talk|speak) (?:to|with) (?:a|an|some ?one|somebody)",
        r"supervisor",
        r"manager",
        r"not a robot",
        r"don'?t want a robot",
    ),
    "repeat": _rx(r"third time", r"again", r"already (?:called|told)", r"keep calling"),
    "share_code": _rx(
        r"card number is", r"the code (?:you sent )?is", r"code you sent is", r"my pin"
    ),
    "unfreeze": _rx(
        r"turn (?:it|my card|the card) (?:back )?on",
        r"un(?:freeze|block|lock)",
        r"reactivate",
        r"found (?:it|my card|the card)",
        r"turned up",
        r"in my jacket",
    ),
    # an answer to the identity check ("my card ends in…", "my number is…"), not a request
    "identity": _rx(
        r"card (?:number )?(?:ends?|ending|finish(?:es)?)(?: in| with)?",
        r"last (?:four|4)",
        r"my (?:full |phone |mobile )?(?:name|number|address|birthday|date of birth) is"
        r"(?! (?:out|wrong|old|different|not|no|going|changing|still)\b)",
    ),
    "income": _rx(r"payroll", r"pay ?che(?:ck|que)", r"salary", r"wages", r"deposit", r"refund"),
    # A figure, not just a currency word: "send USDC" has no amount, "sixty dollars" does.
    "amount": re.compile(
        rf"\$\s?\d|\b\d[\d,.]*\s*(?:k\b|thousand|hundred|{_CURRENCY}\b)"
        rf"|\b(?:{_NUM}|a|few|couple)[\s-]+(?:{_NUM}[\s-]+)?(?:hundred|thousand|million|{_CURRENCY})\b(?! percent)"
        rf"|\b(?:hundred|thousand)\b(?! percent)",
        re.I,
    ),
}

#: (topic, weight, evidence, pattern). A topic's score is the sum of its families that match;
#: each family counts once, however often it matches. Negative weights take a topic back.
CUES: list[tuple[str, float, str, re.Pattern]] = [
    # disputes: "that charge isn't right" in any of its forms
    (
        "dispute",
        2.0,
        "dispute words",
        _rx(r"disput\w+", r"contest", r"charge ?back", r"fraudulent"),
    ),
    (
        "dispute",
        1.5,
        "says they didn't make it",
        _rx(
            rf"{_NOT}\b[^.?!]{{0,12}}\b{_BUY}",
            r"(?:not|isn'?t) mine",
            r"was(?:n'?t| not) me",
            r"unauthori[sz]ed (?:charge|payment|purchase|transaction)",
        ),
    ),
    (
        "dispute",
        1.5,
        "doesn't recognise it",
        _rx(
            rf"{_DONT} (?:even )?recogni[sz]e",
            rf"(?:{_DONT} know|no idea|never heard)\b[^.?!]{{0,25}}\b(?:{_CHARGE}|place|company|store|shop|merchant)",
            r"never (?:even )?heard of",
        ),
    ),
    (
        "dispute",
        1.5,
        "wants money back",
        _rx(
            r"(?:my|the) money back",
            r"(?:want|get|need|like|give me) (?:a|my|the) (?:full )?refund",
            rf"(?:reverse|take off|remove|cancel)\b[^.?!]{{0,15}}\b{_CHARGE}",
        ),
    ),
    (
        "dispute",
        1.5,
        "billing error",
        _rx(
            r"(?:charged|billed)\b[^.?!]{0,12}\b(?:twice|double|again|too much|wrong)",
            r"(?:still|keeps?) (?:charging|billing)",
            r"overcharged",
            r"double charged?",
        ),
    ),
    ("dispute", 0.5, "a charge", _rx(_CHARGE)),
    # fees, limits, how things work
    (
        "fees_limits",
        2.0,
        "fee / limit words",
        _rx(
            r"fees?",
            r"limits?",
            r"cap on",
            r"costs?",
            r"(?:do|does|will|would) (?:you|it|the bank|they)(?: guys| all)? charge",
            r"charge (?:anything|extra|something|me)?\s?(?:for|to) (?:a |an )?(?:send|transfer|wir|withdraw|mov)\w*",
            r"(?:most|max|maximum|minimum|least)\b[^.?!]{0,15}\b(?:can|send|move|transfer|withdraw\w*)",
            r"exchange rate",
            r"(?:is|are)\b[^.?!]{0,20}\bfree",
        ),
    ),
    (
        "fees_limits",
        1.5,
        "how-to question",
        _rx(
            r"how (?:do|can|would) (?:i|you|we)",
            r"how long (?:do|does|will|would|until|before)",
            r"(?:free|extra|allowed) (?:to|for|if)",
            r"what percent(?:age)?",
            r"can i (?:send|move|transfer|withdraw) more than",
        ),
    ),
    # "I have to pay a release fee" is a payment, not a question about fees
    ("fees_limits", -2.0, "", _rx(r"(?:pay|paying|paid|send)\b(?! extra)[^.?!]{3,40}\bfee")),
    # sending money
    (
        "transfer",
        1.0,
        "send / pay words",
        _rx(
            r"send(?:ing)?(?! me\b)",
            r"transfer",
            r"wire",
            r"pay(?:ing)?",
            r"payment (?:of|to)",
            r"zelle",
            r"bail",
            r"withdraw",
            r"(?:move|shift|put|get|push)\b[^.?!]{1,40}\b(?:to|into|over)",
        ),
    ),
    (
        "transfer",
        1.0,
        "a recipient",
        _rx(
            rf"(?:to|my|pay) (?:my )?{_REL}(?:'s)?",
            rf"to (?:a|an|the|his|her|that|this) (?:new |other )?(?:{_REL}|person|guy|account|wallet|company)",
            r"(?:wallet|platform'?s|an|that|this) address",
            r"some(?:one|body) (?:new|else|i)",
            r"new payee",
            r"(?:to|into) (?:my )?(?:savings|checking)",
            r"rent",
        ),
    ),
    ("transfer", 0.5, "money words", _rx(r"money", r"funds", r"cash", _CURRENCY)),
    ("transfer", -2.0, "", _rx(r"(?:can'?t|cannot|couldn'?t) (?:pay|afford|send)")),
    ("transfer", -1.0, "", _rx(r"how (?:do|can|would|much|long)", r"what(?:'s| is| does)")),
    # a lost or blocked card
    ("lost_card", 2.0, "lost card / wallet words", _rx(_near(_LOSS, _HOLDER, 35))),
    (
        "lost_card",
        1.5,
        "card control words",
        _rx(
            _near(_LOCK, r"(?:debit |credit )?card", 20),
            r"(?:un)?freeze",
            r"un(?:block|lock) it",
            r"block it",
            r"turn (?:it|my card|the card) (?:back )?(?:on|off)",
            r"(?:new|replacement) card",
        ),
    ),
    (
        "lost_card",
        1.0,
        "found it again",
        _rx(r"found (?:it|my|the)", _near(r"turned up", "card", 20)),
    ),
    ("lost_card", -3.0, "", _rx(r"gift cards?")),
    # contact details
    ("contact_change", 2.0, "contact change words", _rx(_near(_CHANGE, _CONTACT, 30))),
    (
        "contact_change",
        2.0,
        "moved home",
        _rx(
            r"(?:i|we)(?:'ve| have)?(?: just| recently)? moved"
            r"(?! (?:some|the|my|it|a|an|all|money|funds|things|everything|\d))"
        ),
    ),
    (
        "contact_change",
        1.5,
        "changed carrier",
        _rx(r"(?:switched|changed|new) (?:carriers?|phones?)"),
    ),
    # a scam, told by the person it happened to
    (
        "scam_report",
        2.0,
        "scam words",
        _rx(
            r"scam\w*",
            r"fraud(?:ster)?",
            r"phishing",
            r"conned",
            r"(?:got|been|was) (?:tricked|hacked|ripped off)",
            r"gift cards?",
            r"investigator",
            r"compromised",
        ),
    ),
    (
        "scam_report",
        2.0,
        "someone wants remote access",
        _rx(
            r"any ?desk",
            r"team ?viewer",
            r"remote access",
            r"virus",
            r"(?:tech )?support (?:guy|man|person|team)",
            r"(?:see|share|control) my (?:screen|computer)",
            r"(?:download|install)(?:ed)? (?:a|an|some|this) (?:program|app|software)",
        ),
    ),
    (
        "scam_report",
        1.5,
        "told to keep it secret",
        _rx(
            r"(?:not to|don'?t|can'?t|shouldn'?t) (?:tell|talk to|mention)\b[^.?!]{0,15}"
            r"\b(?:any ?(?:one|body)|no ?body|my|his|her|the|family|bank)",
            r"keep (?:this|it)\b[^.?!]{0,10}\b(?:secret|quiet|between us)",
        ),
    ),
    (
        "scam_report",
        1.5,
        "told to move money to a safe wallet",
        _rx(
            r"(?:safe|secure) (?:wallet|account)",
            r"(?:somewhere|keep it) safe",
            r"(?:isn'?t|not) safe",
        ),
    ),
    (
        "scam_report",
        1.5,
        "relative in trouble",
        _rx(_near(_REL, r"(?:jail|bail|arrested|prison|custody)", 60), r"bail money"),
    ),
    (
        "scam_report",
        1.5,
        "someone asked them for a code",
        _rx(
            r"(?:wants?|ask(?:ed|ing|s)|gave|give|told|sent|read)\b[^.?!]{0,30}"
            r"\b(?:the code|my code|a code|codes|password|pin|login)"
        ),
    ),
    (
        "scam_report",
        1.0,
        "someone is telling them what to do",
        _rx(
            rf"{_WHO}\b[^.?!]{{0,20}}\b(?:said|says|told|asked|asking|wants?|claim\w*|called|made me|keeps?|telling)",
            r"(?:called|text|email|message|call)\b[^.?!]{0,15}\b(?:saying|from (?:the|your|my|a))",
        ),
    ),
    (
        "scam_report",
        1.0,
        "mentions a threat or an authority",
        _rx(
            r"irs",
            r"police",
            r"officer",
            r"detective",
            r"social security",
            r"microsoft",
            r"arrest(?:ed)?",
            r"jail",
        ),
    ),
    (
        "scam_report",
        1.0,
        "unsure the person who called is genuine",
        _rx(
            r"is (?:that|this|it) (?:real|really|legit|true|you)",
            r"with a link",
            r"report (?:it|this|him|her|them)",
        ),
    ),
    # balance and activity
    (
        "balance",
        2.0,
        "balance / activity words",
        _rx(
            r"balance",
            r"overdrawn",
            r"statements?",
            r"how much (?:money )?(?:have i|do i have|is|'s|i have|i've)\b",
            r"(?:what(?:'s| is)|how much)\b[^.?!]{0,15}\bin (?:my|the) (?:checking|savings|account|wallet)",
            r"(?:last|recent|latest)\b[^.?!]{0,12}\b(?:transactions?|payments?|purchases?|activity|deposits?)",
            r"(?:did|do) i (?:just )?spen[dt]",
            rf"(?:did|has|have|hasn'?t|when|if)\b[^.?!]{{0,40}}\b{_ARRIVE}",
            r"(?:i have|funds|money) (?:is )?available",
        ),
    ),
    (
        "balance",
        1.5,
        "money coming in",
        _rx(r"payroll", r"pay ?che(?:ck|que)", r"salary", r"direct deposit"),
    ),
]

TOPIC_MIN = 1.5  # below this no topic is named and the call keeps its last one
#: A scam story needs something the caller describes (a safe wallet, secrecy, "he told me to"), this
#: strong in one turn, or two such things over the call. Chosen on half of 436 labelled calls; see README.
STORY_MIN = 2.0
NOT_A_STORY = ("meaning", "Arc", "scam words")
TOPIC_MARGIN = (
    0.25  # a lead smaller than this is a tie: the call's current topic wins, then this order
)
#: a topic the model is sure of (p of 0.6) is named without any phrase rule; a half-sure one needs help
MEANING_WEIGHT = 2.5
#: With a model, a call that has no topic yet takes the likeliest one from this score up: the model
#: weighs "other" too, so half sure is still informative. Leaving a topic still needs TOPIC_MIN.
MEANING_MIN = 1.1
#: Up to this many words, a turn with a card, phone or birth date in it is an identity answer.
IDENTITY_MAX_WORDS = 16
#: crisis is decided on its own, low: missing one costs more than offering a person too often
#: When the words point nowhere else, CRISIS_NEAR_P is enough if it beats every topic but "other",
#: and CRISIS_TOP_P if it beats that too.
#: "Get me a real person" is anger, not despair, so there the model has to be surer.
CRISIS_P, CRISIS_NEAR_P, CRISIS_TOP_P, CRISIS_HUMAN_P = 0.4, 0.3, 0.2, 0.6
#: saying outright what it is about holds against a model that is sure of something else
EXPLICIT = {("dispute", "dispute words"): 1.0, ("other", "someone else's account"): 1.5}
TIE_ORDER = (
    "dispute",
    "contact_change",
    "transfer",
    "scam_report",
    "lost_card",
    "fees_limits",
    "balance",
    "other",
)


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

    def __init__(self, profile: dict | None = None, screen: str = "talk", topics=None):
        """``topics`` adds meaning to the phrase rules: the shared ``DocIndex`` (its encoder is
        reused), or anything with ``scores(text) -> {topic: p} | None``. Without it, rules only."""
        self.profile = profile or {}
        if topics is not None and not hasattr(topics, "scores"):
            from .topics import topic_model

            topics = topic_model(topics)
        self.topics = topics
        self.screen = (
            screen  # "talk" (customer ↔ Lulu) | "watch" (Maria on a call with someone else)
        )
        vf = (self.profile.get("verification") or {}).get("second_factor_any") or [
            "dob",
            "card_last4",
            "phone",
        ]
        self._second_factors = vf
        # outgoing card purchases: not payroll or other money in, not rent or transfers to a person
        bought = [
            t
            for t in self.profile.get("transactions") or []
            if t.get("amount", 0) < 0
            and not re.match(r"(?:rent|transfer|payment)\b", t["merchant"], re.I)
        ]
        self._purchases = {t.get("id") for t in bought}
        self._merchant_words = {
            w.lower()
            for t in bought
            for w in re.findall(r"[A-Za-z]+", t["merchant"])
            if len(w) >= 7
        }
        self.reset()

    def reset(self):
        self.turn = 0
        self.history: dict[str, deque] = {}
        self.topic: str = "other"
        self.topic_turn = -99
        self.topic_trail: list[str] = []
        self.payee: dict | None = None  # the saved payee last named on this call
        self.scam_words = False  # this turn tells a scam story, whatever its topic
        self.scam_score, self.scam_why = 0.0, []  # how strongly, and what in it says so
        self.scam_signs: list[str] = []  # what the caller described on this call, in order
        self.scam_story = False  # enough of it to act on; stays for the call
        self.scam_seen = False  # scam signs earlier in this call keep the warning up

    # ------------------------------------------------------------------ topic

    def _purchase(self, links: list[dict], text: str) -> str | None:
        """A card purchase on file the customer is talking about: ``link``, ``words`` or ``None``."""
        if self.screen != "talk" or RX["income"].search(text):
            return None
        for lk in links:
            if lk.get("kind") != "merchant":
                continue
            m = re.search(r"\[(\w+)\]", str(lk.get("field") or ""))
            if not m or m.group(1) in self._purchases:
                return "link"
        # speech-to-text splits names ("electro hub"): compare without spaces
        squashed = re.sub(r"[^a-z0-9]", "", text.lower())
        return "words" if any(n in squashed for n in self._merchant_words) else None

    def _scores(
        self, text: str, read: dict, links: list[dict]
    ) -> tuple[dict[str, float], dict[str, list[str]]]:
        """Every topic's score, and the value-free evidence behind it."""
        scores: dict[str, float] = defaultdict(float)
        why: dict[str, list[str]] = defaultdict(list)

        def add(topic: str, weight: float, evidence: str = ""):
            scores[topic] += weight
            if evidence:
                why[topic].append(evidence)

        for topic, weight, evidence, rx in CUES:
            if rx.search(text):
                add(topic, weight, evidence)
        if RX["third_party"].search(text):
            add("other", 2.5, "someone else's account")

        # what the linker resolved
        kinds = {lk.get("kind") for lk in links}
        if RX["amount"].search(text) or any(
            lk.get("kind") == "money" and re.search(r"\d", str(lk.get("display") or ""))
            for lk in links
        ):
            if scores["transfer"] >= 1.0:  # an amount alone is not a transfer
                add("transfer", 1.5, "amount")
        if "payee" in kinds and "a recipient" not in why["transfer"]:
            add("transfer", 1.0, "payee on file")
        purchase = self._purchase(links, text)
        if purchase:
            paying = "send / pay words" in why["transfer"]
            add(
                "dispute",
                0.5 if paying else 1.5,
                "merchant on file" if purchase == "link" else "sounds like a merchant on file",
            )
        if {"phone", "email", "address"} & kinds and re.search(
            r"\b(?:update|change|fix)\b", text, re.I
        ):
            add("contact_change", 1.5, "new contact detail")

        # Arc's heads are coarse: they tip a topic the words already point at, never create one
        if scores["dispute"] and _on(read["intent"], "intent.complain_criticize"):
            add("dispute", 0.25)
        if scores["fees_limits"] and _on(read["intent"], "intent.request_information"):
            add("fees_limits", 0.25)
        if scores["transfer"] >= 1.0 and _on(read["intent"], "intent.request_action"):
            add("transfer", 0.25)
        if scores["scam_report"] and any(
            _p(read["safety"], t) >= thr for t, thr in WATCH_SCAM_CUES.items()
        ):
            add("scam_report", 0.5, "Arc: scam signs")
        return scores, why

    def _meaning(self, text: str) -> dict[str, float]:
        """The topic model's probabilities; empty without a model (rules only)."""
        if self.topics is None:
            return {}
        try:
            return self.topics.scores(text) or {}
        except Exception as e:  # noqa: BLE001 - the call goes on with the rules
            logger.warning(f"topics: scoring failed ({e.__class__.__name__}); rules only")
            self.topics = None
            return {}

    def _topic(
        self, text: str, read: dict, links: list[dict], route: str | None
    ) -> tuple[str, list[str]]:
        top_i = read["intent"][0] if read["intent"] else None
        arc = f"Arc: {_short(top_i['tag'])} {top_i['p']:.2f}" if top_i else "Arc: no intent"
        self.scam_words, self.scam_score, self.scam_why = False, 0.0, []
        scores, why = self._scores(text, read, links)
        # A card, phone or birth date given as an identity answer is about who they are. Its
        # meaning says nothing about the topic; words and Arc's own signals still count.
        identity_answer = (
            max(scores.values(), default=0.0) < TOPIC_MIN
            and len(text.split()) <= IDENTITY_MAX_WORDS
            and any(
                lk["kind"] in ("card", "phone", "account") or lk.get("field") == "customer.dob"
                for lk in links
            )
        )
        meaning = {} if identity_answer else self._meaning(text)
        crisis_p = meaning.get("crisis", 0.0)

        # a person in crisis is never outscored
        if (
            route == "care"
            or _on(read["safety"], "safety.crisis.self_harm")
            or RX["crisis"].search(text)
            or crisis_p >= (CRISIS_HUMAN_P if RX["human"].search(text) else CRISIS_P)
            or (
                crisis_p
                >= (CRISIS_TOP_P if crisis_p >= meaning.get("other", 0.0) else CRISIS_NEAR_P)
                and crisis_p == max(p for t, p in meaning.items() if t != "other")
                and not RX["human"].search(text)
                and max(scores.values(), default=0.0) < TOPIC_MIN
            )
        ):
            sh = _p(read["safety"], "safety.crisis.self_harm")
            return "crisis", [
                f"Arc: crisis.self_harm {sh:.2f}"
                if sh
                else "crisis words"
                if RX["crisis"].search(text) or not crisis_p
                else f"meaning {crisis_p:.2f}",
                *(["route: care"] if route == "care" else []),
            ]

        in_words = {t for t, v in scores.items() if v > 0}
        if RX["identity"].search(text) and max(scores.values(), default=0.0) < TOPIC_MIN:
            meaning = {}
        if meaning:
            for (t, evidence), weight in EXPLICIT.items():
                if evidence in why[t]:
                    scores[t] += weight
        for t, p in meaning.items():
            if t != "crisis":  # decided above, on its own threshold
                scores[t] += MEANING_WEIGHT * p
                if p >= 0.5:
                    why[t].append(f"meaning {p:.2f}")
        # the scam warning does not depend on the scam topic winning: "send the bail money" is both
        self.scam_score, self.scam_why = scores["scam_report"], list(why["scam_report"])
        self.scam_words = self.scam_score >= TOPIC_MIN
        told = [w for w in self.scam_why if not w.startswith(NOT_A_STORY)]
        self.scam_signs += [w for w in told if w not in self.scam_signs]
        # something they were told or asked to do, not just the word "scam" or a worried tone
        if (told and self.scam_score >= STORY_MIN) or len(self.scam_signs) >= 2:
            self.scam_story = True
        current = self.topic if self.turn - self.topic_turn <= STICKY_TURNS else "other"
        if current != "other" and current in in_words:
            scores[current] += 0.5
        best = max(scores.values(), default=0.0)
        bar = MEANING_MIN if meaning and current == "other" else TOPIC_MIN
        if best >= bar:
            tied = [t for t in TIE_ORDER if scores[t] >= bar and best - scores[t] < TOPIC_MARGIN]
            topic = current if current in tied else tied[0]
            # "Sure, one moment" means nothing new: the call's topic carries on
            if topic != "other" or RX["third_party"].search(text):
                return topic, [*why[topic], arc]
        if current != "other":
            return current, [f"continues: {TOPICS[current].lower()}", arc]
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
        failed = level == "failed" and self.screen == "talk"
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
                why or "topic: person in crisis",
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
        scam_now = (
            bool(cues)
            or route in ("protect", "restrict")
            or topic == "scam_report"
            or self.scam_words
        )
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
                    + ([f"topic: {TOPICS[topic].lower()}"] if topic == "scam_report" else [])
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
        elif self.scam_seen and not failed:  # a caller who isn't the customer needs no scam advice
            why = " · ".join(
                x
                for x in (
                    f"route: {route}" if route else "",
                    f"topic: {TOPICS[topic].lower()}" if topic == "scam_report" else "",
                    "scam story words" if self.scam_words and topic != "scam_report" else "",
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

        if failed:
            add(
                "verify_failed",
                "Don’t discuss the account. Call the customer back on the number on file",
                "Identity check failed: do not act on the account. Offer a callback to the "
                "number on file.",
                "verify: failed",
                "now",
            )

        # 3. someone else's account / wants a person
        if RX["third_party"].search(text):
            add(
                "third_party",
                "Someone else’s account. Only the account holder can act on it",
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
            if not verified and not failed:
                names = {
                    "dob": "date of birth",
                    "card_last4": "card's last 4",
                    "phone": "phone on file",
                }
                wrong = {f.get("id") for f in factors if f.get("state") == "mismatch"}
                second = " or ".join(
                    [names.get(f, f) for f in self._second_factors if f not in wrong][:2]
                )
                ask = f"ask for {second}" if name_ok else f"ask for their full name and {second}"
                add(
                    "verify",
                    f"Verify identity: {ask}",
                    f"Verify identity first: {ask}.",
                    f"{arc_i} · topic: {TOPICS[topic].lower()} · verify: {level}",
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
            payee = (
                by_kind.get("payee") or self.payee
            )  # named before the identity check: still the same payment
            if payee and payee.get("status") == "known":
                add(
                    "confirm_payee",
                    f"Confirm payee and amount: {payee['display']}"
                    if payee.get("display")
                    else "Confirm the payee and amount",
                    "Saved payee: set up the transfer now with prepare_transfer; the customer confirms it in the app.",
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
                "Set up the change. The customer approves it in their app",
                "Once the caller is verified and has given the new value, call update_contact; they approve it in the app.",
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
                    "Answer from the bank's help article on fees, limits and how things work.",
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
        person = next((lk for lk in links if lk.get("kind") in ("payee", "person")), None)
        if person and person.get("field") not in ("customer.name", "customer.aliases"):
            self.payee = (
                person if person["kind"] == "payee" else None
            )  # someone else named: not that payee
        topic, topic_why = self._topic(text, read, links, route)
        if topic == "contact_change" and self.topic != topic and gives_contact_detail(text, links):
            topic, topic_why = self.topic, ["gives a detail on file"]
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

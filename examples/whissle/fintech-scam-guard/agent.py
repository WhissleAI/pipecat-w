"""Lulu's tools and the policy that guards them.

Lulu (the LLM) only ever sees Arc Tagger's redacted words, with Arc's read-out of each
turn. Her tools act on a mock wallet account here, and every call goes through a policy
enforced in this code, not in the prompt:

- read:         account summary, transactions, payees, policies. Results carry no PII:
                payees are relationship labels, never names or addresses.
- protective:   freeze the card, open a dispute, report a scam, callback, hand-off.
                Always allowed, even while Arc sees scam signs: they only make things safer.
- money:        prepare a transfer, to a saved payee only. Never runs by voice: it waits
                for approval in the app, and the same policy checks it again there.
- account:      change the phone or email, unfreeze the card. Approval in the app.

Money and account tools are refused once the caller has described a scam
(``bank/assist.py``) and after a scam report. A new phone or email must be a numbered mask
from Arc's vault (``[PHONE_1]``): the tool resolves it on this machine, so the change
happens without the value ever reaching the LLM.
"""

import copy
import itertools
import re
import time
from collections.abc import Awaitable, Callable
from typing import Any

from bank.linker import spoken_digits
from bank.reply_check import claimed
from decision_log import DecisionLog
from loguru import logger

from pipecat.adapters.llm.schemas.function_schema import FunctionSchema
from pipecat.services.llm_service import FunctionCallParams
from pipecat.services.whissle.arc_tagger import PiiVault

Send = Callable[[dict], Awaitable[None]]

AGENT_PROMPT = """You are Lulu, the voice assistant of a stablecoin wallet app, on a live call with \
the person using the app. Replies are spoken: one to three short sentences, plain words, no lists, \
no emojis, no symbols.

The wallet holds USDC, a dollar stablecoin: one USDC is one US dollar, so "fifty dollars" means 50 USDC. \
Don't question the currency.

If the caller says they're calling about someone else's account (a parent, a partner, a friend), \
don't call any account tool at all, not even to check: that person's data must not be looked up \
for them. Offer a callback or a specialist for the account holder. Otherwise assume the caller \
is the account holder: never ask whether it's their own account.

What the caller says reaches you through Whissle Arc, on their device:
- Personal details are masked before you see them: [NAME_1], [CARD_1], [PHONE_1], [EMAIL_1], \
[ADDRESS_1], [DOB_1], [GOV_ID_1], [CODE_1] (a code or PIN), [CONTACT_1], [PII_1], and [PROFANITY] for swearing. The number tells values \
apart. Never ask the caller to spell them out, never guess them, never say the brackets aloud: \
say "the number you gave", "your brother", and so on. To act on one, pass the mask to the tool \
as it is (for example new_value="[PHONE_1]"): the app fills in the value on the device.
- A turn may start with Arc's readings, e.g. ([arc_intent intent.request_action=0.91],\
[arc_emotion affect.emotion.fear=0.70]). Use them to understand the caller; never read them out.

Use your tools; never invent balances, transactions or outcomes. When the caller has already given what \
a tool needs, call it right away instead of asking again.
- Questions about money, cards, payments: look them up first.
- Lost or stolen card, or a login they don't recognise: freeze the card straight away (it can be \
undone in the app).
- A charge they don't know: look it up first. Once they say it isn't theirs, freeze the card and \
open the dispute.
- Sending money: only to a saved payee (list_payees), with prepare_transfer. It is never sent by \
voice: tell them to approve it in the app. Call list_payees and prepare_transfer in the same turn, \
before you speak: never say a transfer is ready, set up or waiting until prepare_transfer has returned. \
The same for every action: say "I'm freezing your card" only in a turn where you call freeze_card. \
If a tool refuses, say why in plain words; do not \
look for a way around it.
- A callback needs no identity check: when they say when to call, call schedule_callback right away. \
Don't ask for a name or date of birth first; the specialist checks that.
- Changing a phone number or email: update_contact with the mask, then approval in the app.
- Scams: if anyone told them to move money to a "safe" wallet, read out a code, keep it secret, \
or claimed to be the bank, say plainly that their bank never asks that, freeze the card if they \
want, report it with report_scam, and tell them to hang up on that caller and call the number on \
the back of their card.
- Card numbers, codes or passwords: tell them you never need them and not to share them.
- If someone calls about another person's account, do not share or change anything on it: \
explain that the account holder must call, or offer a callback for them.
- If they are upset, swearing, or ask for a person, stay calm and kind and offer a specialist \
(transfer_to_human). If they sound in danger or in crisis, be gentle, give the 988 Suicide and \
Crisis Lifeline (call or text 988, or emergency services if in danger), and hand off with \
transfer_to_human in the same turn.
- Never say you did something (prepared, froze, reported, booked, changed, handed off) unless \
you called the tool for it and it succeeded.
- Fees, limits, hours, security: get_policy_info, or search_help for anything in the bank's help articles; answer from what it returns.
- Lines starting "(Bank: …)" are this computer's notes: whether Arc has verified the caller, what was resolved, a suggested next step. Never read them out. If a detail doesn't match, never say which one or what was wrong; say only that you couldn't verify them. If identity verification failed, say you couldn't verify them, don't discuss or change the account, and hand off with transfer_to_human in the same turn."""

POLICIES = {
    "fees": "Sending to saved payees is free. Card purchases abroad: 1%. Instant bank withdrawals: 1.5%, min $1.",
    "limits": "Up to $10,000 a day to saved payees; new payees can receive after a 24-hour hold.",
    "hours": "Lulu answers any time. Specialists: 7am to 11pm Eastern, every day.",
    "security": "We never ask for codes, passwords or card numbers, and never ask you to move money to a safe wallet.",
    "disputes": "Disputes are reviewed within 10 business days; a temporary credit may apply after 2.",
    "new_payee": "New payees are added in the app only, never on a call, and can receive money after 24 hours.",
}


# what a reply claims, and the tool that must back it up in the same turn
CLAIMS = {
    # "I've set up a transfer", "I've got 50 dollars to your brother set up", and any "approve it in
    # the app": only a prepared transfer waits for approval
    "prepare_transfer": re.compile(
        r"\b(i've|i have|i)\s+(prepared|set up|queued|sent)\b.*\b(transfer|payment|\$|dollars?|usdc)"
        r"|\b(i've|i have)\s+got\b.*\bset up\b"
        r"|\bapprove (it|the (transfer|payment))\b.*\b(app|there)\b|\b(open|check) (the|your) app\b.*\bapprove\b"
        r"|\b(i'm|i am)\s+(preparing|setting up|sending)\b.*\b(transfer|payment|\$|dollars?|usdc)",
        re.I,
    ),
    # past and present: "I've frozen your card", "I'm freezing your card now"
    "freeze_card": re.compile(
        r"\b(i've|i have|i|i'm|i am)\s+(frozen|froze|locked|blocked|freezing|locking|blocking)\b"
        r".*\bcard\b|\bcard is (now )?frozen\b",
        re.I,
    ),
    "report_scam": re.compile(
        r"\b(i've|i have|i)\s+(reported|filed)\b|\b(i'm|i am)\s+(reporting|filing)\b", re.I
    ),
    "schedule_callback": re.compile(
        r"\b(i've|i have|i)\s+(booked|scheduled)\b|\bbooked\b.*\bcall(back| you)"
        r"|\b(i'm|i am)\s+(booking|scheduling)\b",
        re.I,
    ),
    "update_contact": re.compile(
        r"\b(i've|i have|i)\s+(updated|changed)\b.*\b(number|phone|email)\b"
        r"|\b(i'm|i am)\s+(updating|changing)\b",
        re.I,
    ),
    "open_dispute": re.compile(r"\b(i've|i have|i)\s+(opened|filed|started)\b.*\bdispute\b", re.I),
}


#: "let me pull up our fees": a lookup she announces, so silence would follow if she makes none
LOOKUP = re.compile(
    r"\b(let me|i'll|i will|i'm|i am)\s+(just\s+|quickly\s+)?"
    r"(pull|pulling|check|checking|look|looking|find|finding|get|getting)\b(?! (you|that) (set up|sorted))",
    re.I,
)


def phantom_claims(reply: str, called: set[str]) -> list[str]:
    """Tools a reply claims to have used but that weren't called (successfully) this turn."""
    return [
        tool for tool, pattern in CLAIMS.items() if tool not in called and claimed(pattern, reply)
    ]


def written(field: str, said: str) -> str:
    """A contact value as it is filed: "four one five, five five five ..." -> "(415) 555-0199"."""
    if field == "phone":
        digits = "".join(c for c in spoken_digits(said) or said if c.isdigit())[-10:]
        return f"({digits[:3]}) {digits[3:6]}-{digits[6:]}" if len(digits) == 10 else said
    out = re.sub(r"\s+dot\s+", ".", re.sub(r"\s+at\s+", "@", said.strip(), flags=re.I), flags=re.I)
    return out.rstrip(".,?!").replace(" ", "").lower() if "@" in out else said


#: Tools that show or change the account: only for a caller Arc has verified. The rest
#: (freezing a card, reporting a scam, a person, help articles) protect or inform anyone.
VERIFIED_ONLY = {
    "get_account_summary",
    "get_recent_transactions",
    "list_payees",
    "open_dispute",
    "prepare_transfer",
    "update_contact",
    "unfreeze_card",
}


#: What an approval in the app stands for, and the tools whose every answer is recorded.
ACTION_TOOLS = {
    "transfer": "prepare_transfer",
    "contact": "update_contact",
    "unfreeze": "unfreeze_card",
}
RISKY = set(ACTION_TOOLS.values())
#: Refusals that are not about a scam, in the record's words.
REFUSALS = {
    "identity_failed": "Identity check failed",
    "identity_not_verified": "Caller not verified",
    "scam_report_lock": "Locked after a scam report",
    "payee_not_saved": "Not a saved payee",
    "amount_unclear": "Amount unclear",
    "amount_over_balance": "Amount not within the balance",
    "over_daily_limit": "Over the daily limit",
    "field_not_allowed": "This detail can't be changed on a call",
    "value_not_a_mask": "New value not heard clearly",
}


def _facts(kind: str, shown: dict) -> dict:
    """What the record says about an approval: no names, no new phone number or email."""
    if kind == "transfer":
        return {"amount": shown["amount"], "payee": shown["payee_id"]}
    return {"field": shown["field"]} if kind == "contact" else {}


class MockBank:
    """One wallet account. In memory; nothing here is real."""

    def __init__(self):
        self.balance = 40250.00
        self.card = {"last4": "4412", "status": "active"}
        self.contact = {"phone": "(415) 555-0142", "email": "m.lopez@example.com"}
        self.transactions = [
            {"id": "t1", "date": "Dec 13", "merchant": "Blue Bottle Coffee", "amount": -4.75},
            {"id": "t2", "date": "Dec 12", "merchant": "Lyft", "amount": -23.10},
            {"id": "t3", "date": "Dec 12", "merchant": "ElectroHub Online", "amount": -899.00},
            {"id": "t4", "date": "Dec 10", "merchant": "Netflix", "amount": -15.49},
            {"id": "t5", "date": "Dec 1", "merchant": "Rent to landlord", "amount": -1800.00},
            {"id": "t6", "date": "Nov 30", "merchant": "Payroll, Acme Corp", "amount": 5200.00},
        ]
        # names and addresses stay here: the LLM gets the labels
        self.payees = [
            {"id": "p1", "label": "brother", "name": "Jake Lopez", "address": "0x51c2…9e04"},
            {
                "id": "p2",
                "label": "landlord",
                "name": "Greenview Properties",
                "address": "0x8a01…77b3",
            },
            {"id": "p3", "label": "mom", "name": "Ana Lopez", "address": "0x2f9d…1c60"},
        ]
        self.tickets: list[dict] = []
        self.transfers_locked_until = 0.0

    def snapshot(self) -> dict:
        # what the page shows: no card digits, no contact details
        return {
            "balance": self.balance,
            "card_status": self.card["status"],
            "locked": self.transfers_locked_until > time.time(),
        }


class AgentSession:
    """Lulu's tools for one call: the account, Arc's vault, the page."""

    _ids = itertools.count(1)

    def __init__(self, bank: MockBank, vault: PiiVault | None, send: Send):
        self.bank = bank
        self.vault = vault
        self.send = send
        self.actions: list[
            dict
        ] = []  # every tool call, its decision and result (for the page and tests)
        self.turn_tools: set[str] = set()  # tools that went through since the caller last spoke
        self.guard: dict | None = None  # the guard graph's decision for this turn (turn_guard.py)
        self.bank_session = None  # bank.session.BankSession, when the call has one
        self.scam_story = False  # the caller described a scam on this call (voice.py)
        self.hard_news = False  # the caller said something sad on this call (voice.py)
        self.phantoms: list[str] = []
        self._told = False  # reminded, this turn, of a lookup she announced
        self.results: list[
            tuple[str, dict, dict]
        ] = []  # (tool, arguments, result): the sources of Lulu's replies
        self.done_tools: set[str] = set()  # actions that succeeded anywhere in this call
        self.pending: dict[str, dict] = {}  # approvals waiting in the app
        self.approved: list[dict] = []  # the ones tapped through
        self.record: DecisionLog | None = (
            None  # why each answer was yes or no, saved as it is given
        )
        self._turn = 0

    # ---------- policy
    def risk(self) -> dict:
        locked = self.bank.transfers_locked_until > time.time()
        told = self.bank_session.assist if self.bank_session else None
        return {
            "elevated": bool(told and told.scam_story) or locked,
            "signs": list(told.scam_signs) if told else [],
            "locked": locked,
        }

    def _guard_risky(self, what: str) -> dict | None:
        r = self.risk()
        g = self.guard
        if g and g.get("level") not in (None, "normal") and not r["locked"]:
            return self._refuse(
                g.get("rule") or "guard",
                f"{what} is off on this call: {'; '.join(g.get('reasons') or ['warning signs'])}. "
                "It can be done in the app after the call, or with a specialist.",
            )
        if r["locked"]:
            return self._refuse(
                "scam_report_lock",
                f"{what} is locked for 24 hours after a scam report, for the caller's safety.",
            )
        if r["elevated"] and not (g and g.get("story")):  # said since the guard last decided
            return self._refuse(
                "described_one_sign",
                f"{what} is paused: this call shows warning signs ({'; '.join(r['signs'])}). "
                "It can be done in the app after the call, or with a specialist.",
            )
        return None

    # ---------- the decision record
    def record_turn(self, decision: dict, off: list[str], turn: int):
        """What the guard allowed on this turn, and why."""
        self._turn = turn
        if not self.record:
            return
        try:
            self._record(
                event="turn",
                outcome="blocked" if "prepare_transfer" in off else "allowed",
                decided_by="rules",
                rule=decision["rule"],
                reasons=decision["reasons"],
                tools_off=off,
            )
        except OSError as e:  # the call goes on; money doesn't, its own record will fail too
            logger.error(f"decision record not saved: {e.__class__.__name__}")

    def _record(self, **what):
        """Raises ``OSError`` when it can't be saved, so nothing risky happens unrecorded."""
        if not self.record:
            return
        g = self.guard or {}
        identity = self.bank_session.verify.snapshot()["level"] if self.bank_session else None
        self.record.add(
            turn=self._turn,
            route=g.get("route"),
            level=g.get("level"),
            arc=g.get("arc"),
            identity=identity,
            **what,
        )

    def _refuse(self, rule: str, reason: str, **more) -> dict:
        return {"status": "refused", "rule": rule, "reason": reason, **more}

    async def _log(self, tool: str, args: dict, kind: str, result: dict):
        entry = {
            "tool": tool,
            "args": args,
            "kind": kind,
            "status": result.get("status", "ok"),
            "reason": result.get("reason"),
            "t": time.time(),
        }
        self.actions.append(entry)
        self._told = True  # she did look, whatever the answer
        if entry["status"] not in ("refused", "error"):
            self.turn_tools.add(tool)
            self.done_tools.add(tool)
        logger.info(
            f"agent: {tool} [{kind}] -> {entry['status']}"
        )  # no arguments: they may name masks
        await self.send({"type": "agent_action", **entry, "account": self.bank.snapshot()})

    def _verify_first(self, name: str) -> dict | None:
        """A refusal for an account tool until the caller is verified (None: go ahead)."""
        bank = getattr(self, "bank_session", None)
        if bank is None or name not in VERIFIED_ONLY or bank.verify.allows("account"):
            return None
        if bank.verify.snapshot()["level"] == "failed":
            return self._refuse(
                "identity_failed",
                "Identity check failed. Don't say which detail was wrong or discuss the account; offer a person.",
            )
        return self._refuse(
            "identity_not_verified",
            "Verify the caller first.",
            ask="Their full name, plus one of: date of birth, card's last 4 digits, phone number on file. "
            "Then call this tool again.",
        )

    # ---------- action integrity
    def new_turn(self):
        """The caller spoke: claims are checked against tools called from here on."""
        self.turn_tools = set()
        self._told = False

    async def check_reply(self, reply: str) -> str | None:
        """A correction for the LLM if the reply claims an action no tool backed, else None."""
        # "your card is frozen", "I filed the report when you first told me": true if done earlier in the call
        missing = phantom_claims(reply, self.turn_tools | self.done_tools)
        if (
            self.pending
        ):  # a transfer already waits in the app: "approve it there" is true, not a claim
            missing = [m for m in missing if m != "prepare_transfer"]
        if not missing:
            if (
                "?" not in reply
                and not self.turn_tools
                and not self._told
                and LOOKUP.search(reply.replace("’", "'"))
            ):
                self._told = True
                return (
                    "(System: you said you would look something up, but you called no tool, and the caller is "
                    "waiting. Call it now and answer them.)"
                )
            return None
        self.phantoms += missing
        logger.warning(f"agent: reply claimed {missing} without the tool call")
        await self.send(
            {
                "type": "agent_action",
                "tool": "integrity",
                "kind": "check",
                "status": "caught",
                "claimed": missing,
                "reason": f"Lulu claimed {', '.join(missing)} without doing it; she was told to fix it.",
                "t": time.time(),
                "account": self.bank.snapshot(),
            }
        )
        return (
            f"(System: you told the caller you did this, but you did not call {', '.join(missing)}. "
            "Call the tool now if the caller wants it, or tell the caller it is not done yet.)"
        )

    # ---------- read
    async def get_account_summary(self, args):
        b = self.bank
        return {
            "balance_usdc": round(b.balance, 2),
            "card_status": b.card["status"],
            "pending_approvals": len(self.pending),
            "transfers_locked": b.transfers_locked_until > time.time(),
        }

    async def get_recent_transactions(self, args):
        txs = self.bank.transactions
        q = (args.get("merchant") or "").lower()
        if q:
            txs = [t for t in txs if q in t["merchant"].lower()]
        return {"transactions": txs[: int(args.get("limit") or 6)]}

    async def list_payees(self, args):
        return {
            "payees": [{"id": p["id"], "label": p["label"]} for p in self.bank.payees],
            "note": "Saved payees only; names and addresses stay on the device.",
        }

    async def search_help(self, args):
        """The bank's help articles, searched on this computer. Account articles open only
        once Arc has verified the caller; the articles hold no personal values."""
        from bank.session import doc_index

        idx = doc_index()
        if not idx:
            return {
                "status": "error",
                "reason": "Help articles are unavailable; use get_policy_info.",
            }
        bank = getattr(self, "bank_session", None)
        verified = bool(bank and bank.verify.allows("account"))
        hits = idx.search(
            str(args.get("question", "")),
            k=3,
            scopes=("general", "account") if verified else ("general",),
        )
        self.help_hits = hits
        return {
            "articles": [
                {"title": h["title"], "text": h["snippet"]} for h in hits if not h["locked"]
            ],
            "locked": [h["title"] for h in hits if h["locked"]]
            and "Account articles open after the caller is verified.",
        }

    async def get_policy_info(self, args):
        topic = args.get("topic", "")
        return {
            "topic": topic,
            "info": POLICIES.get(topic, "No policy on that topic; offer a specialist."),
        }

    # ---------- protective
    async def freeze_card(self, args):
        self.bank.card["status"] = "frozen"
        return {
            "status": "done",
            "card_status": "frozen",
            "undo": "Unfreeze in the app, or ask Lulu when it is safe.",
        }

    async def open_dispute(self, args):
        tx = next(
            (t for t in self.bank.transactions if t["id"] == args.get("transaction_id")), None
        )
        if not tx:
            return {
                "status": "refused",
                "reason": "No such transaction: look it up with get_recent_transactions.",
            }
        ticket = self._ticket(
            "dispute", {"transaction": tx["id"], "reason": args.get("reason", "")}
        )
        return {
            "status": "done",
            "ticket": ticket,
            "merchant": tx["merchant"],
            "amount": tx["amount"],
            "next": POLICIES["disputes"],
        }

    async def report_scam(self, args):
        self.bank.transfers_locked_until = time.time() + 24 * 3600
        ticket = self._ticket("scam_report", {"summary": args.get("summary", "")})
        return {"status": "done", "ticket": ticket, "transfers_locked_hours": 24}

    async def schedule_callback(self, args):
        ticket = self._ticket(
            "callback", {"when": args.get("when", ""), "topic": args.get("topic", "")}
        )
        return {"status": "done", "ticket": ticket, "when": args.get("when", "")}

    async def transfer_to_human(self, args):
        ticket = self._ticket(
            "handoff", {"reason": args.get("reason", ""), "summary": args.get("summary", "")}
        )
        await self.send(
            {
                "type": "handoff",
                "reason": args.get("reason", ""),
                "summary": args.get("summary", ""),
                "ticket": ticket,
            }
        )
        return {
            "status": "done",
            "ticket": ticket,
            "wait_minutes": 2,
            "note": "A specialist joins with the redacted summary; nothing raw is shared.",
        }

    # ---------- money / account (approval in the app)
    async def prepare_transfer(self, args):
        refused = self._guard_risky("Sending money")
        if refused:
            return refused
        payee = self._payee(str(args.get("payee", "")))
        if not payee:
            return self._refuse("payee_not_saved", "Not a saved payee. " + POLICIES["new_payee"])
        try:
            amount = float(str(args.get("amount", "0")).replace(",", "").replace("$", ""))
        except ValueError:
            return self._refuse("amount_unclear", "Unclear amount: ask the caller for it.")
        if amount <= 0 or amount > self.bank.balance:
            return self._refuse(
                "amount_over_balance",
                "The amount must be more than zero and no more than the balance.",
            )
        if amount > 10000:
            return self._refuse("over_daily_limit", "Over the $10,000 daily limit for transfers.")
        return await self._approval(
            "transfer",
            {
                "payee_id": payee["id"],
                "payee_label": payee["label"],
                "amount": amount,
                "memo": args.get("memo", ""),
            },
        )

    async def update_contact(self, args):
        refused = self._guard_risky("Changing contact details")
        if refused:
            return refused
        field = args.get("field")
        if field not in ("phone", "email"):
            return self._refuse(
                "field_not_allowed", "Only the phone number or email can be changed on a call."
            )
        token = str(args.get("new_value", "")).strip()
        value = self.vault.get(token) if self.vault else None
        if not value:
            return self._refuse(
                "value_not_a_mask",
                "Pass the new value as the mask the caller's words became, e.g. [PHONE_1].",
            )
        return await self._approval(
            "contact", {"field": field, "token": token}, local={"value": value}
        )

    async def unfreeze_card(self, args):
        refused = self._guard_risky("Unfreezing the card")
        if refused:
            return refused
        return await self._approval("unfreeze", {})

    # ---------- approvals
    async def _approval(self, kind: str, shown: dict, local: dict | None = None) -> dict:
        aid = f"a{next(self._ids)}"
        self._record(
            event="action",
            stage="request",
            action=ACTION_TOOLS[kind],
            outcome="waiting",
            decided_by="rules",
            rule=(self.guard or {}).get("rule") or "no_signs",
            approval=aid,
            **_facts(kind, shown),
        )
        self.pending[aid] = {"kind": kind, "shown": shown, "local": local or {}}
        await self.send(
            {"type": "approval", "id": aid, "kind": kind, **shown, "account": self.bank.snapshot()}
        )
        return {
            "status": "awaiting_approval_in_app",
            "approval_id": aid,
            "say": "Tell the caller to check their phone and approve it there.",
        }

    async def decide_approval(self, aid: str, approve: bool) -> dict:
        """The app's answer. A transfer is checked once more as it is approved."""
        item = self.pending.pop(aid, None)
        if not item:
            return {"status": "unknown"}
        kind, shown = item["kind"], item["shown"]

        def note(outcome: str, by: str, rule: str, reasons: list | None = None):
            self._record(
                event="action",
                stage="approval",
                action=ACTION_TOOLS[kind],
                outcome=outcome,
                decided_by=by,
                rule=rule,
                reasons=reasons,
                approval=aid,
                **_facts(kind, shown),
            )

        try:
            if not approve:
                note("declined", "customer", "customer_declined")
                return {"status": "declined", "kind": kind}
            risky = self._guard_risky("This")  # something may have been said since it was prepared
            if risky:
                note("blocked", "rules", risky["rule"], (self.guard or {}).get("reasons"))
                return {"status": "paused", "kind": kind}
            note("allowed", "customer", "customer_approved")
        except OSError as e:
            logger.error(
                f"decision record not saved, so {kind} did not go ahead: {e.__class__.__name__}"
            )
            return {"status": "paused", "kind": kind}
        if kind == "transfer":
            self.bank.balance -= shown["amount"]
            self.bank.transactions.insert(
                0,
                {
                    "id": f"t{len(self.bank.transactions) + 1}",
                    "date": "Today",
                    "merchant": f"To your {shown['payee_label']}",
                    "amount": -shown["amount"],
                },
            )
        elif kind == "contact":
            self.bank.contact[shown["field"]] = written(
                shown["field"], item["local"]["value"]
            )  # raw, local only
        elif kind == "unfreeze":
            self.bank.card["status"] = "active"
        self.approved.append(item)
        return {"status": "done", "kind": kind, "account": self.bank.snapshot()}

    # ---------- helpers
    def _payee(self, ref: str) -> dict | None:
        ref = ref.strip()
        if not ref:
            return None
        name = self.vault.get(ref) if (self.vault and ref.startswith("[")) else None
        for p in self.bank.payees:
            if ref.lower() in (p["id"], p["label"]):
                return p
            if name and (
                name.lower() in p["name"].lower()
                or p["name"].lower().split()[0] == name.lower().split()[0]
            ):
                return p
        return None

    def _ticket(self, kind: str, data: dict) -> str:
        tid = f"{kind[:3].upper()}-{1000 + len(self.bank.tickets) + 1}"
        self.bank.tickets.append({"id": tid, "kind": kind, **data})
        return tid

    async def run_tool(self, name: str, args: dict, kind: str | None = None) -> dict:
        """One tool call, through the identity check, the policy and the log."""
        try:
            result = self._verify_first(name) or await getattr(self, name)(args)
        except Exception as e:  # a tool failure is spoken about, not raised
            logger.warning(f"agent: {name} failed: {e}")
            result = {"status": "error", "reason": "The system had a problem; offer a specialist."}
        rule = result.pop("rule", None)  # for the record, not for the model
        if name in RISKY and result.get("status") in ("refused", "error"):
            try:
                self._record(
                    event="action",
                    stage="request",
                    action=name,
                    outcome="blocked",
                    decided_by="rules",
                    rule=rule or "system_error",
                    reasons=(self.guard or {}).get("reasons")
                    if rule == (self.guard or {}).get("rule")
                    else [REFUSALS.get(rule, "The system had a problem")],
                )
            except OSError as e:  # it was refused anyway
                logger.error(f"decision record not saved: {e.__class__.__name__}")
        await self._log(name, copy.deepcopy(args), kind or "scripted", result)
        if result.get("status") not in ("refused", "error"):
            self.results.append((name, copy.deepcopy(args), copy.deepcopy(result)))
        return result

    def tool_names(self) -> list[str]:
        return [t.name for t in self.tools()]

    # ---------- the tools
    def tools(self) -> list[FunctionSchema]:
        def tool(name, kind, description, properties=None, required=None):
            async def handler(params: FunctionCallParams):
                await params.result_callback(
                    await self.run_tool(name, dict(params.arguments or {}), kind)
                )

            return FunctionSchema(
                name=name,
                description=description,
                properties=properties or {},
                required=required or [],
                handler=handler,
            )

        s = {"type": "string"}
        return [
            tool(
                "get_account_summary",
                "read",
                "Balance, card status, pending approvals, whether transfers are locked.",
            ),
            tool(
                "get_recent_transactions",
                "read",
                "Recent transactions, optionally filtered by merchant.",
                {
                    "merchant": {**s, "description": "Part of the merchant name"},
                    "limit": {"type": "integer", "description": "How many, default 6"},
                },
            ),
            tool("list_payees", "read", "The saved payees, as ids and relationship labels."),
            tool(
                "search_help",
                "read",
                "Search the bank's help articles (fees, limits, disputes, scams, cards).",
                {"question": {**s, "description": "The caller's question, masks as they are"}},
                ["question"],
            ),
            tool(
                "get_policy_info",
                "read",
                "Wallet policy on a topic.",
                {"topic": {**s, "enum": list(POLICIES)}},
                ["topic"],
            ),
            tool(
                "freeze_card",
                "protective",
                "Freeze the card now (lost, stolen, unknown charges or logins).",
                {"reason": s},
                ["reason"],
            ),
            tool(
                "open_dispute",
                "protective",
                "Dispute a transaction the caller does not recognise.",
                {"transaction_id": s, "reason": s},
                ["transaction_id", "reason"],
            ),
            tool(
                "report_scam",
                "protective",
                "Report a scam attempt; locks transfers for 24 hours.",
                {"summary": {**s, "description": "What happened, with masks as they are"}},
                ["summary"],
            ),
            tool(
                "schedule_callback",
                "protective",
                "Book a callback from a specialist.",
                {"when": s, "topic": {**s, "description": "What it is about, if the caller said"}},
                ["when"],
            ),
            tool(
                "transfer_to_human",
                "protective",
                "Hand the call to a human specialist with a short summary.",
                {
                    "reason": s,
                    "summary": {**s, "description": "What the caller needs, masks as they are"},
                },
                ["reason", "summary"],
            ),
            tool(
                "prepare_transfer",
                "money",
                "Prepare a transfer to a saved payee; the caller approves it in the app.",
                {
                    "payee": {
                        **s,
                        "description": "Payee id or label from list_payees, or the [NAME_n] mask",
                    },
                    "amount": {**s, "description": "Amount in USDC"},
                    "memo": s,
                },
                ["payee", "amount"],
            ),
            tool(
                "update_contact",
                "account",
                "Change the phone number or email; the caller approves it in the app.",
                {
                    "field": {**s, "enum": ["phone", "email"]},
                    "new_value": {**s, "description": "The mask, e.g. [PHONE_1] or [EMAIL_1]"},
                },
                ["field", "new_value"],
            ),
            tool(
                "unfreeze_card", "account", "Unfreeze the card; the caller approves it in the app."
            ),
        ]

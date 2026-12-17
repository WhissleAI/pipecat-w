"""How a call ended, read from what really happened on it: for the card the page shows last."""

from agent import VERIFIED_ONLY, AgentSession
from decision_log import rows

DONE = {
    "freeze_card": "Card frozen",
    "open_dispute": "Dispute opened",
    "report_scam": "Scam reported",
    "schedule_callback": "Callback booked",
    "transfer_to_human": "Sent to a specialist",
}


def waiting(kind: str, shown: dict) -> str:
    if kind == "transfer":
        return f"${shown['amount']:,.0f} to {shown['payee_label']}"
    return f"New {shown['field']}" if kind == "contact" else "Card unfreeze"


def outcome(agent: AgentSession) -> dict:
    """``who`` and ``state`` (ok, warn, stop) for the headline, and one row per thing that happened."""
    snap = agent.bank_session.verify.snapshot()
    other = snap["level"] in ("none", "partial") and any(f["mentioned"] for f in snap["factors"])
    ok = [a for a in agent.actions if a["status"] not in ("refused", "error", "caught")]
    items = [
        {"state": "ok", "text": DONE[t]} for t in dict.fromkeys(a["tool"] for a in ok) if t in DONE
    ]
    items += [
        {"state": "ok", "text": f"{waiting(d['kind'], d['shown'])}: approved"}
        for d in agent.approved
    ]
    items += [
        {"state": "warn", "text": f"{waiting(p['kind'], p['shown'])}: waiting for approval"}
        for p in agent.pending.values()
    ]
    if agent.bank.snapshot()["locked"]:
        items.append({"state": "ok", "text": "Transfers locked for 24 hours"})
    if not any(
        a["tool"] in VERIFIED_ONLY for a in ok
    ):  # nothing about the account was said or touched
        items.append(
            {
                "state": "ok",
                "text": "Nothing shared or changed"
                if snap["level"] != "verified"
                else "No money moved",
            }
        )
    elif agent.risk()["elevated"] and not agent.approved:
        items.append({"state": "ok", "text": "No money moved"})
    if snap["level"] == "failed":
        who, state = "Not verified", "stop"
    elif other:
        who, state = "Not the account holder", "warn"
    elif snap["level"] == "verified":
        who, state = "Verified customer", "ok"
    else:
        who, state = "Caller not verified", "warn"
    return {
        "type": "outcome",
        "who": who,
        "state": state,
        "scam": agent.risk()["elevated"],
        "items": items,
        "decisions": rows(agent.record.records) if agent.record else [],
    }

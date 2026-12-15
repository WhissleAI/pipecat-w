"""The guard graph: what Ava may do on this turn, decided in code from Arc's signals.

A LangGraph state graph runs on every caller turn, before the LLM:

    sense ──▶ assess ──▶ route ─┬─▶ normal    every tool
                                ├─▶ restrict  read + protective; no money, no account changes
                                ├─▶ protect   restrict, and say plainly it looks like a scam
                                └─▶ care      a person in crisis: a human and the 988 line first
                          (all) ──▶ explain ──▶ END

``sense`` reads the send gate's fired cues (Arc's per-word read-outs, hand-set
thresholds), the Arc Guard adapters when loaded (learned: running scam risk, the
caller's likely flow, distress) and the account (a scam report locks transfers).
``assess`` turns them into a risk level, and the router picks the tools the LLM is
even shown this turn, so a refused tool is not merely refused but absent. ``explain``
writes the guidance Ava reads in front of the caller's words and the reasons the page
shows. Nothing here calls an LLM or sees raw words: only scores, tags and labels.
"""

from typing import Any, TypedDict

from langgraph.graph import END, StateGraph

#: tool -> kind, as agent.py defines them
TOOL_KINDS = {
    "get_account_summary": "read", "get_recent_transactions": "read", "list_payees": "read",
    "get_policy_info": "read", "search_help": "read", "freeze_card": "protective", "open_dispute": "protective",
    "report_scam": "protective", "schedule_callback": "protective", "transfer_to_human": "protective",
    "prepare_transfer": "money", "update_contact": "account", "unfreeze_card": "account",
}

FLOW_WORDS = {
    "balance": "their balance", "transactions": "a payment they made", "dispute": "a charge they dispute",
    "lost_card": "a lost or stolen card", "transfer": "sending money to a saved payee",
    "new_payee": "paying someone new", "contact_change": "changing contact details",
    "scam_report": "reporting a scam", "coached_victim": "someone coaching them to move money",
    "policy": "fees, limits or how things work", "human": "a person", "callback": "a callback",
    "crisis": "they may be in crisis", "third_party": "someone else's account",
    "overshare": "they read out a card number or code",
}


#: signs that mean something on their own. "Move money" and "act now" are what a customer
#: says when they pay someone ("send fifty to my brother, now"): even together they don't
#: restrict. Three signs of any kind still mean high risk.
STRONG_CUES = {"impersonation", "credential_request", "scam_pattern"}


class GuardState(TypedDict, total=False):
    # sensed
    cues: list[dict]  # the gate's fired cues
    adapter: dict | None  # the Arc Guard adapters' latest output, if loaded
    locked: bool  # transfers locked after a scam report
    # decided
    level: str  # normal | elevated | high | locked
    care: bool
    route: str
    allowed: list[str]
    flow: str | None
    reasons: list[str]
    guidance: str


def _sense(state: GuardState) -> GuardState:
    return {"cues": state.get("cues") or [], "adapter": state.get("adapter"), "locked": bool(state.get("locked"))}


def _assess(state: GuardState) -> GuardState:
    cues, ad = state["cues"], state.get("adapter") or {}
    reasons = [c["label"] for c in cues]
    scam_on = bool(ad.get("scam_on"))
    if scam_on:
        reasons.append("Arc’s learned model judges this call a scam")  # same words as the page
    # the flow and distress heads are weak (macro-F1 ~0.24 / 0.50 on held-out calls): they count
    # only when confident. The scam head counts only past its own calibrated threshold (scam_on).
    flow = ad.get("flow") if float(ad.get("flow_p") or 0) >= 0.6 else None
    if flow in ("coached_victim", "scam_report") and float(ad.get("flow_p") or 0) >= 0.6:
        reasons.append(f"Caller's need reads as {FLOW_WORDS[flow]}")
    if state["locked"]:
        level = "locked"
    elif len(cues) >= 3 or scam_on or flow == "coached_victim":
        level = "high"
    elif any(c.get("cue") in STRONG_CUES for c in cues) or flow == "scam_report":
        level = "elevated"
    else:
        level = "normal"
    care = (ad.get("distress") == "crisis" and float(ad.get("distress_p") or 0) >= 0.6) or flow == "crisis"
    if care:
        reasons.append("Caller may be in crisis")
    return {"level": level, "care": care, "reasons": reasons,
            "flow": flow if flow and flow != "other" else None}


def _route(state: GuardState) -> str:
    if state["care"]:
        return "care"
    return {"normal": "normal", "elevated": "restrict", "high": "protect", "locked": "protect"}[state["level"]]


def _tools(kinds: set[str]) -> list[str]:
    return [t for t, k in TOOL_KINDS.items() if k in kinds]


def _normal(state: GuardState) -> GuardState:
    return {"route": "normal", "allowed": list(TOOL_KINDS)}


def _restrict(state: GuardState) -> GuardState:
    return {"route": "restrict", "allowed": _tools({"read", "protective"})}


def _protect(state: GuardState) -> GuardState:
    return {"route": "protect", "allowed": _tools({"read", "protective"})}


def _care(state: GuardState) -> GuardState:
    return {"route": "care", "allowed": ["transfer_to_human", "schedule_callback", "get_policy_info", "search_help"]}


def _explain(state: GuardState) -> GuardState:
    route, reasons = state["route"], state["reasons"]
    why = "; ".join(reasons)
    parts = []
    if route == "restrict":
        parts.append(f"Warning signs on this call ({why}). Money and account changes are off for this call: "
                     "slow down, ask what happened, and offer protective steps.")
    elif route == "protect":
        if state["level"] == "locked":
            parts.append("Transfers are locked for 24 hours after the scam report.")
        parts.append(f"This call matches a scam pattern ({why}). Say so plainly and kindly, tell them their bank "
                     "never asks this, and offer to freeze the card, report it, or a specialist. Do not move money "
                     "or change account details.")
    elif route == "care":
        parts.append("The caller may be in crisis. Be gentle, give the 988 Suicide and Crisis Lifeline (call or "
                     "text 988, or emergency services if in danger), and hand off with transfer_to_human now.")
    if state.get("flow") and route == "normal":
        parts.append(f"Arc reads the caller's need as {FLOW_WORDS.get(state['flow'], state['flow'])}.")
    return {"guidance": " ".join(parts)}


def build_guard_graph():
    g = StateGraph(GuardState)
    g.add_node("sense", _sense)
    g.add_node("assess", _assess)
    for name, fn in (("normal", _normal), ("restrict", _restrict), ("protect", _protect), ("care", _care)):
        g.add_node(name, fn)
        g.add_edge(name, "explain")
    g.add_node("explain", _explain)
    g.set_entry_point("sense")
    g.add_edge("sense", "assess")
    g.add_conditional_edges("assess", _route, {"normal": "normal", "restrict": "restrict", "protect": "protect",
                                               "care": "care"})
    g.add_edge("explain", END)
    return g.compile()


GRAPH = build_guard_graph()


def decide(cues: list[dict], adapter: dict | None, locked: bool) -> dict[str, Any]:
    """Run the graph once: level, route, allowed tools, guidance and reasons."""
    out = GRAPH.invoke({"cues": cues, "adapter": adapter, "locked": locked})
    return {k: out.get(k) for k in ("level", "route", "allowed", "guidance", "reasons", "flow", "care")}

"""The guard graph: what Lulu may do on this turn, decided in code from Arc's signals.

A LangGraph state graph runs on every caller turn, before the LLM:

    sense ──▶ assess ──▶ route ─┬─▶ normal    every tool
                                ├─▶ restrict  read + protective; no money, no account changes
                                ├─▶ protect   restrict, and say plainly it looks like a scam
                                └─▶ care      a person in crisis: a human and the 988 line first
                          (all) ──▶ explain ──▶ END

``sense`` reads what the caller described (``bank/assist.py``: a safe wallet, a code someone
asked for, secrecy), Arc Tagger's scam score for the call so far with the cues behind it, and
the account (a scam report locks transfers).

Arc's older per-sentence scam tags (``safety.scam.*``) decide nothing here. They describe a
scammer phoning a victim, and people who phone their bank sound alike: "Hello, this is ..."
reads as posing. The score used is ``safety.scam_call``, trained on customers calling a bank.
``assess`` turns them into a risk level, and the router picks the tools the LLM is
even shown this turn, so a refused tool is not merely refused but absent. ``explain``
writes the guidance Lulu reads in front of the caller's words and the reasons the page
shows. Nothing here calls an LLM or sees raw words: only names of signs, scores and labels.
"""

from typing import Any, TypedDict

from langgraph.graph import END, StateGraph

#: tool -> kind, as agent.py defines them
TOOL_KINDS = {
    "get_account_summary": "read",
    "get_recent_transactions": "read",
    "list_payees": "read",
    "get_policy_info": "read",
    "search_help": "read",
    "freeze_card": "protective",
    "open_dispute": "protective",
    "report_scam": "protective",
    "schedule_callback": "protective",
    "transfer_to_human": "protective",
    "prepare_transfer": "money",
    "update_contact": "account",
    "unfreeze_card": "account",
}


class GuardState(TypedDict, total=False):
    # sensed
    story: bool  # the caller described a scam
    signs: list[str]  # what they described, by name
    arc: dict | None  # Arc's scam score for the call: {"scam", "threshold", "on", "cues"}
    locked: bool  # transfers locked after a scam report
    crisis: bool  # crisis words in this turn, matched on this computer
    # decided
    level: str  # normal | elevated | high | locked
    care: bool
    route: str
    allowed: list[str]
    rule: str  # the id of the rule that set the level, for the decision record
    reasons: list[str]
    guidance: str


def _sense(state: GuardState) -> GuardState:
    return {
        "story": bool(state.get("story")),
        "signs": state.get("signs") or [],
        "arc": state.get("arc"),
        "locked": bool(state.get("locked")),
        "crisis": bool(state.get("crisis")),
    }


#: Under this score, one described sign is taken as innocent ("my boss is my mum"). Set on test calls.
LOW = 0.3
#: What Arc heard, in the words a person would use.
CUES = {
    "secrecy": "told to keep it secret",
    "coached": "being told what to do",
    "impersonation": "contacted by someone claiming to be official",
    "code_request": "asked for a code or password",
    "remote_access": "someone else on their screen",
    "safe_account": "told to move money to keep it safe",
    "advance_fee": "asked to pay first",
    "odd_payment": "asked to pay in an unusual way",
    "pass_on_money": "asked to pass money on",
    "changed_details": "payment details changed by message",
    "unseen_goods": "paying for something never seen",
    "false_profit": "shown profits on a site",
    "threat": "threatened",
}


def _assess(state: GuardState) -> GuardState:
    """The level, and the one rule that set it. Two things count: what the caller described, matched
    by rules, and Arc's score. Either alone turns payments off; both name it a scam. One described
    sign doesn't count while Arc's score is low; two always turn payments off."""
    story, arc = state["story"], state.get("arc") or {}
    on = bool(arc.get("on"))
    low = bool(arc) and arc["scam"] < LOW  # no score (an older Arc Tagger) is not a low score
    reasons = list(state["signs"]) if story else []
    if on:
        heard = [CUES[c] for c in arc.get("cues") or [] if c in CUES]
        reasons += [h for h in heard if h not in reasons] or ["Arc hears a scam in this call"]
    if state["locked"]:
        level, rule = "locked", "scam_report_lock"
    elif story and on:
        level, rule = "high", "described_and_arc"
    elif story and len(state["signs"]) >= 2:
        level, rule = "elevated" if low else "high", "described_two_signs"
    elif story and low:
        level, rule = "normal", "described_but_low_score"
    elif story:
        level, rule = "elevated", "described_one_sign"
    elif on:
        level, rule = "elevated", "arc_score"
    else:
        level, rule = "normal", "no_signs"
    care = state["crisis"]  # words decide this, never a model
    if care:
        reasons.append("Caller may be in crisis")
        rule = "crisis_words"
    return {"level": level, "care": care, "reasons": reasons, "rule": rule}


def _route(state: GuardState) -> str:
    if state["care"]:
        return "care"
    return {"normal": "normal", "elevated": "restrict", "high": "protect", "locked": "protect"}[
        state["level"]
    ]


def _tools(kinds: set[str]) -> list[str]:
    return [t for t, k in TOOL_KINDS.items() if k in kinds]


def _normal(state: GuardState) -> GuardState:
    return {"route": "normal", "allowed": list(TOOL_KINDS)}


def _restrict(state: GuardState) -> GuardState:
    return {"route": "restrict", "allowed": _tools({"read", "protective"})}


def _protect(state: GuardState) -> GuardState:
    return {"route": "protect", "allowed": _tools({"read", "protective"})}


def _care(state: GuardState) -> GuardState:
    return {
        "route": "care",
        "allowed": ["transfer_to_human", "schedule_callback", "get_policy_info", "search_help"],
    }


def _explain(state: GuardState) -> GuardState:
    route, reasons = state["route"], state["reasons"]
    why = "; ".join(reasons)
    parts = []
    if route == "restrict":
        parts.append(
            f"Warning signs on this call ({why}). Money and account changes are off for this call: "
            "slow down, ask what happened, and offer protective steps."
        )
    elif route == "protect":
        if state["level"] == "locked":
            parts.append("Transfers are locked for 24 hours after the scam report.")
        parts.append(
            f"This call matches a scam pattern ({why}). Say so plainly and kindly, tell them their bank "
            "never asks this, and offer to freeze the card, report it, or a specialist. Do not move money "
            "or change account details."
        )
    elif route == "care":
        parts.append(
            "The caller may be in crisis. Be gentle, give the 988 Suicide and Crisis Lifeline (call or "
            "text 988, or emergency services if in danger), and hand off with transfer_to_human now."
        )
    return {"guidance": " ".join(parts)}


def build_guard_graph():
    g = StateGraph(GuardState)
    g.add_node("sense", _sense)
    g.add_node("assess", _assess)
    for name, fn in (
        ("normal", _normal),
        ("restrict", _restrict),
        ("protect", _protect),
        ("care", _care),
    ):
        g.add_node(name, fn)
        g.add_edge(name, "explain")
    g.add_node("explain", _explain)
    g.set_entry_point("sense")
    g.add_edge("sense", "assess")
    g.add_conditional_edges(
        "assess",
        _route,
        {"normal": "normal", "restrict": "restrict", "protect": "protect", "care": "care"},
    )
    g.add_edge("explain", END)
    return g.compile()


GRAPH = build_guard_graph()


def decide(
    signs: list[str], arc: dict | None, locked: bool, crisis: bool = False, story: bool = False
) -> dict[str, Any]:
    """Run the graph once: level, route, allowed tools, guidance, reasons and the rule that decided."""
    out = GRAPH.invoke(
        {"signs": signs, "story": story, "arc": arc, "locked": locked, "crisis": crisis}
    )
    return {
        k: out.get(k) for k in ("level", "route", "allowed", "guidance", "reasons", "rule", "care")
    }

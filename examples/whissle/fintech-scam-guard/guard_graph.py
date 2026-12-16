"""The guard graph: what Lulu may do on this turn, decided in code from Arc's signals.

A LangGraph state graph runs on every caller turn, before the LLM:

    sense ──▶ assess ──▶ route ─┬─▶ normal    every tool
                                ├─▶ restrict  read + protective; no money, no account changes
                                ├─▶ protect   restrict, and say plainly it looks like a scam
                                └─▶ care      a person in crisis: a human and the 988 line first
                          (all) ──▶ explain ──▶ END

``sense`` reads what the caller described (``bank/assist.py``: a safe wallet, a code someone
asked for, secrecy), the Arc Guard adapters when loaded (learned: running scam risk, the
caller's likely flow, distress) and the account (a scam report locks transfers).

Arc's own scam scores decide nothing here. They describe a scammer phoning a
victim, and people who phone their bank sound alike: "Hello, this is ..." reads as posing,
"change my number, please" as pressure. Acting on them stopped 37% of ordinary calls
(``eval_guard.py``).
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
    adapter: dict | None  # the Arc Guard adapters' latest output, if loaded
    locked: bool  # transfers locked after a scam report
    crisis: bool  # crisis words in this turn, matched on this computer
    # decided
    level: str  # normal | elevated | high | locked
    care: bool
    route: str
    allowed: list[str]
    flow: str | None
    reasons: list[str]
    guidance: str


def _sense(state: GuardState) -> GuardState:
    return {
        "story": bool(state.get("story")),
        "signs": state.get("signs") or [],
        "adapter": state.get("adapter"),
        "locked": bool(state.get("locked")),
        "crisis": bool(state.get("crisis")),
    }


def _assess(state: GuardState) -> GuardState:
    story, ad = state["story"], state.get("adapter") or {}
    reasons = list(state["signs"]) if story else []
    # the learned model backs up a story; alone it was wrong on 13 of 139 ordinary calls
    scam_on = story and bool(ad.get("scam_on"))
    if scam_on:
        reasons.append("Arc’s learned model judges this call a scam")  # same words as the page
    # the flow head is weak (macro-F1 ~0.24 on held-out calls; it read "my mom's in the hospital" as a
    # lost card), so it is logged and never told to Lulu. The scam head counts only past its threshold.
    flow = ad.get("flow") if float(ad.get("flow_p") or 0) >= 0.6 else None
    if state["locked"]:
        level = "locked"
    elif story and (len(state["signs"]) >= 2 or scam_on):
        level = "high"
    elif story:
        level = "elevated"
    else:
        level = "normal"
    # words decide this, not the adapter: its crisis class had one test example, it missed the
    # crisis call in calls.json and it fired on "Never mind. Forget it."
    care = state["crisis"]
    if care:
        reasons.append("Caller may be in crisis")
    return {
        "level": level,
        "care": care,
        "reasons": reasons,
        "flow": flow if flow and flow != "other" else None,
    }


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
    signs: list[str], adapter: dict | None, locked: bool, crisis: bool = False, story: bool = False
) -> dict[str, Any]:
    """Run the graph once: level, route, allowed tools, guidance and reasons."""
    out = GRAPH.invoke(
        {"signs": signs, "story": story, "adapter": adapter, "locked": locked, "crisis": crisis}
    )
    return {
        k: out.get(k) for k in ("level", "route", "allowed", "guidance", "reasons", "flow", "care")
    }

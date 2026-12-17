"""Every payment and account decision is saved, says why, holds no personal data, and can't be edited quietly."""

import asyncio
import json

import decision_log
import pytest
from agent import AgentSession, MockBank
from decision_log import DecisionLog, rows, verify
from guard_graph import decide

MODEL = {"name": "arc-tagger", "version": "test", "sha256": "abc"}
SCORE = {"scam": 0.91, "threshold": 0.8, "on": True, "cues": ["secrecy"], "word": 12}
PAY = {"payee": "brother", "amount": 50, "memo": "for Jake, card 4412"}


async def send(_):
    pass


@pytest.fixture
def agent(tmp_path):
    a = AgentSession(MockBank(), None, send)
    a.record = DecisionLog("call1", MODEL, tmp_path)
    return a


def turn(agent, n, arc=None, signs=(), story=False):
    d = decide(list(signs), arc, False, story=story)
    d["arc"] = arc
    agent.guard = d
    agent.record_turn(d, sorted(set(agent.tool_names()) - set(d["allowed"])), n)


def run(*steps):
    async def go():
        return [await s for s in steps]

    return asyncio.run(go())


def saved(agent):
    return [json.loads(line) for line in agent.record.path.read_text().splitlines()]


def test_a_blocked_payment_says_which_rule_score_threshold_and_versions(agent):
    turn(agent, 3, SCORE)
    (result,) = run(agent.run_tool("prepare_transfer", PAY))
    assert result["status"] == "refused" and "rule" not in result  # the model isn't told the rule
    r = saved(agent)[-1]
    assert (r["action"], r["outcome"], r["rule"], r["turn"]) == (
        "prepare_transfer",
        "blocked",
        "arc_score",
        3,
    )
    assert r["reasons"] == ["told to keep it secret"]
    assert (r["arc"]["scam"], r["arc"]["threshold"]) == (0.91, 0.8)
    assert r["model"] == MODEL and r["rules"] == decision_log.RULES


def test_an_allowed_payment_is_recorded_too_with_who_approved_it(agent):
    turn(agent, 1, {**SCORE, "scam": 0.1, "on": False, "cues": []})
    (r,) = run(agent.run_tool("prepare_transfer", PAY))
    (done,) = run(agent.decide_approval(r["approval_id"], True))
    assert done["status"] == "done"
    asked, given = saved(agent)[-2:]
    assert (asked["outcome"], asked["decided_by"]) == ("waiting", "rules")
    assert (given["outcome"], given["decided_by"]) == ("allowed", "customer")
    assert asked["approval"] == given["approval"] and given["arc"]["scam"] == 0.1
    assert (given["amount"], given["payee"]) == (50, "p1")


def test_a_declined_one_and_one_stopped_at_approval(agent):
    turn(agent, 1)
    (a,) = run(agent.run_tool("prepare_transfer", PAY))
    run(agent.decide_approval(a["approval_id"], False))
    assert saved(agent)[-1]["rule"] == "customer_declined"
    (b,) = run(agent.run_tool("prepare_transfer", PAY))
    before = agent.bank.balance
    turn(agent, 2, SCORE)  # something was said while it waited
    (stopped,) = run(agent.decide_approval(b["approval_id"], True))
    assert stopped["status"] == "paused" and agent.bank.balance == before
    r = saved(agent)[-1]
    assert (r["outcome"], r["stage"], r["rule"]) == ("blocked", "approval", "arc_score")


@pytest.mark.parametrize(
    "args,rule",
    [
        ({"payee": "Bob", "amount": 5}, "payee_not_saved"),
        ({"payee": "mom", "amount": 20000}, "over_daily_limit"),
        ({"payee": "mom", "amount": "lots"}, "amount_unclear"),
    ],
)
def test_ordinary_refusals_name_their_own_rule(agent, args, rule):
    turn(agent, 1)
    run(agent.run_tool("prepare_transfer", args))
    r = saved(agent)[-1]
    assert r["rule"] == rule and r["reasons"] != []


def test_the_file_holds_no_names_words_or_new_values(agent):
    turn(agent, 1, SCORE)
    run(agent.run_tool("prepare_transfer", PAY))
    run(agent.run_tool("update_contact", {"field": "phone", "new_value": "415 555 0199"}))
    text = agent.record.path.read_text().lower()
    for secret in ("jake", "4412", "0199", "lopez", "0x51c2", "brother"):
        assert secret not in text
    with pytest.raises(ValueError):
        agent.record.add(event="turn", outcome="allowed", text="what they said")
    assert agent.record.path.stat().st_mode & 0o077 == 0  # only this user can read it


def test_no_record_no_payment(agent, monkeypatch):
    turn(agent, 1)
    (waiting,) = run(agent.run_tool("prepare_transfer", PAY))

    def full(*_a, **_k):
        raise OSError("disk full")

    monkeypatch.setattr(decision_log.os, "open", full)
    before = agent.bank.balance
    (again, late) = run(
        agent.run_tool("prepare_transfer", PAY), agent.decide_approval(waiting["approval_id"], True)
    )
    assert again["status"] == "error" and late["status"] == "paused"
    assert agent.bank.balance == before and not agent.pending


def test_edits_removals_and_swaps_show(agent):
    for n in range(1, 5):
        turn(agent, n, SCORE if n > 2 else None)
    path = agent.record.path
    good = path.read_text().splitlines()
    assert verify(path) == []
    for bad in (
        [good[0], good[1].replace('"allowed"', '"blocked"'), *good[2:]],
        [good[0], *good[2:]],
        [good[1], good[0], *good[2:]],
        [*good[:3], "{"],
    ):
        path.write_text("\n".join(bad) + "\n")
        assert verify(path)


def test_the_page_gets_each_change_of_answer_once(agent):
    for n, score in enumerate([None, None, SCORE, SCORE], 1):
        turn(agent, n, score)
    run(agent.run_tool("prepare_transfer", PAY))
    assert [(r["turn"], r["what"]) for r in rows(agent.record.records)] == [
        (3, "Payments off"),
        (4, "Payment blocked"),
    ]

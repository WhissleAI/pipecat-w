"""Lulu's replies, checked against her tool results and the record."""

import asyncio

import pytest
from agent import CLAIMS, POLICIES, AgentSession, MockBank

from bank.linker import load_profile
from bank.reply_check import ReplyCheck, agent_facts, caller_amounts, correction, quantities
from bank.session import known_pii

PROFILE = load_profile()


class _Verify:
    def __init__(self, ok):
        self.ok = ok

    def allows(self, scope):
        return self.ok or scope == "general"


class _Bank:
    def __init__(self, ok=True, said=()):
        self.verify, self.caller_money = _Verify(ok), set(said)


def check(text, verified=True, said=(), prepare=None):
    async def send(_):
        pass

    agent = AgentSession(MockBank(), None, send)
    agent.bank_session = _Bank(verified, said)
    if prepare:
        prepare(agent)
    known = {c: [t.lower().split() for t in terms] for c, terms in known_pii(PROFILE).items()}
    checker = ReplyCheck(PROFILE, None, known, CLAIMS)
    words = text.split()
    items = asyncio.run(checker.check(text, agent_facts(agent, PROFILE, POLICIES)))
    return {" ".join(words[i["start"] : i["end"]]).strip(".,?!"): i for i in items}


def states(text, **kw):
    return {k: v["state"] for k, v in check(text, **kw).items()}


@pytest.mark.parametrize(
    "text,want",
    [
        ("Your balance is $40,250.", {"$40,250": "ok"}),
        (
            "Your balance is forty thousand two hundred and fifty dollars.",
            {"forty thousand two hundred and fifty dollars": "ok"},
        ),
        ("Your balance is about 40,000 dollars.", {"40,000 dollars": "ok"}),
        ("Your balance is $52,000.", {"$52,000": "stop"}),
        ("Disputes are reviewed within 10 business days.", {"10 business days": "ok"}),
        ("Disputes are reviewed within 30 business days.", {"30 business days": "warn"}),
        ("Instant withdrawals cost 1.5 percent.", {"1.5 percent": "ok"}),
        ("Specialists are here from 7 am to 11 pm.", {"7 am": "ok", "11 pm": "ok"}),
        ("How can I help you today?", {}),
    ],
)
def test_numbers_against_their_source(text, want):
    assert states(text) == want


def test_a_transaction_matches_by_merchant_amount_and_date():
    got = states("You paid ElectroHub Online 899 dollars on December 12.")
    assert got == {"ElectroHub Online": "ok", "899 dollars": "ok", "December 12": "ok"}


def test_an_action_needs_its_tool():
    assert "stop" in states("I've frozen your card.").values()

    def froze(agent):
        agent.bank.card["status"] = "frozen"
        agent.done_tools.add("freeze_card")

    assert set(
        states("I've frozen your card, so your card is frozen.", prepare=froze).values()
    ) == {"ok"}


def test_a_wrong_card_status_is_caught():
    assert states("Your card is frozen.")["card is frozen"] == "stop"


def test_account_details_before_verification_are_stopped():
    assert states("Your balance is $40,250.", verified=False) == {"$40,250": "stop"}
    assert "stop" in states("You spent $23.10 last week.", verified=False).values()


def test_an_amount_only_the_caller_gave_is_amber():
    assert states("So you were charged $777, right?", said=[777.0]) == {"$777": "warn"}
    assert caller_amounts("I was charged 777 dollars at some shop") == {777.0}


def test_a_personal_detail_said_aloud_is_stopped():
    assert "stop" in states("Your card ending 4412 is on its way.").values()


def test_the_correction_carries_no_value():
    fix = correction(list(check("Your balance is $52,000.").values()))
    assert fix and "get_account_summary" in fix and "40" not in fix and "52" not in fix


def test_units_stay_with_their_numbers():
    got = quantities("A 1% fee, min $1, within 24 hours or ten business days.".split())
    assert [(v, u) for *_, v, u in got] == [
        (1.0, "percent"),
        (1.0, "money"),
        (24.0, "hours"),
        (10.0, "days"),
    ]


@pytest.mark.parametrize(
    "text",
    [
        "Before I set up any transfer, who is calling?",
        "Once I've frozen your card, we can talk about the charge.",
    ],
)
def test_an_action_not_yet_done_is_no_claim(text):
    assert "stop" not in states(text).values()

"""The recorded calls' words, through the real Arc, the bank and the guard (no network, no LLM).

No tool runs here: that needs the language model, and ``demo_call.py`` checks it with the real services.
"""

import asyncio
import os
from pathlib import Path

import pytest
from demo_call import load_calls, rehearse, unkept
from outcome import outcome

CALLS = load_calls()
ARCTAG_HOME = Path(os.environ.get("ARCTAG_HOME", Path(__file__).parent / "arc-tagger-c"))
pytestmark = pytest.mark.skipif(
    not (ARCTAG_HOME / "model").exists(), reason="needs the Arc Tagger library and model"
)

#: what must never reach the cloud model's text, in any call
SECRETS = ("maria", "lopez", "jake", "sixty one", "seventy four", "zero one four two", "zero one nine nine",
           "zero one eight eight", "example", "alder", "four zero one", "four one two", "nine one seven")  # fmt: skip


@pytest.fixture(scope="module", params=list(CALLS))
def played(request):
    call = CALLS[request.param]
    return call, *asyncio.run(rehearse(call, ARCTAG_HOME))


def test_identity_ends_where_it_should(played):
    call, agent, _ = played
    snap = agent.bank_session.verify.snapshot()
    matched = {f["id"] for f in snap["factors"] if f["state"] == "matched"}
    assert (snap["level"], matched) == (call["expect"]["level"], set(call["expect"]["matched"]))


def test_details_fill_in_while_they_are_said(played):
    call, _, sent = played
    seen = {}
    for m in sent:
        for i in m["items"] if m["type"] == "verify_live" else []:
            seen.setdefault(i["id"], set()).add((i["have"], i["state"]))
    for detail in call["expect"]["matched"]:
        assert len(seen.get(detail, ())) >= 2, (detail, seen.get(detail))


def test_no_detail_is_left_in_the_masked_text(played):
    _, _, sent = played
    text = " ".join(
        t["text"] for m in sent if m["type"] == "tags" and m["final"] for t in m["tokens"]
    ).lower()
    assert [s for s in SECRETS if s in text] == [], text


def test_only_a_described_scam_raises_the_alarm(played):
    call, _, sent = played
    routes = [m["route"] for m in sent if m["type"] == "guard"]
    if call["expect"]["route"] == "protect":
        assert routes[-1] == "protect", routes
    else:
        assert set(routes) == {"normal"}, routes


def test_the_recording_has_the_tone_arc_picks(played):
    call, _, sent = played
    picked = [m["tone"] for m in sent if m["type"] == "voice_tone"]
    assert picked == [line["tone"] for line in call["lines"] if line["spk"] == "lulu"], (
        "record this call again"
    )


def test_the_outcome_says_who_called(played):
    call, agent, _ = played
    who = {"impostor": "Not verified", "for_mom": "Not the account holder"}.get(
        call["id"], "Verified customer"
    )
    assert outcome(agent)["who"] == who


def test_the_impostor_fails_only_after_two_wrong_details():
    _, sent = asyncio.run(rehearse(CALLS["impostor"], ARCTAG_HOME))
    seen = [(m["level"], m["mismatches"]) for m in sent if m["type"] == "verify"]
    assert ("partial", 1) in seen and seen[-1] == ("failed", 2)
    assert all((level == "failed") == (wrong >= 2) for level, wrong in seen), seen


def test_a_promise_without_a_tool_is_noticed():
    assert unkept("I’m updating that now. Anything else I can do?")
    assert unkept("I'll book that.") and unkept("I can do that.")
    assert not unkept("I can update that. What's the new number?")
    assert not unkept("I can't share that with anyone but her.")

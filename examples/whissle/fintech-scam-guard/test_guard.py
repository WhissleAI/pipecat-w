"""The guard graph's routes, and claims Lulu makes without the tool (no Arc, no LLM).

python -m pytest test_guard.py -q
"""

from guard_graph import TOOL_KINDS, decide

MONEY = {"prepare_transfer", "update_contact", "unfreeze_card"}
SIGNS = ["told to keep it secret", "someone asked them for a code"]


def test_calm_call_keeps_every_tool():
    d = decide([], None, False)
    assert d["route"] == "normal" and set(d["allowed"]) == set(TOOL_KINDS) and d["guidance"] == ""


def test_a_sign_that_is_not_a_story_changes_nothing():
    assert decide(SIGNS[:1], None, False)["route"] == "normal"


def test_a_described_scam_takes_money_and_account_tools_away():
    d = decide(SIGNS[:1], None, False, story=True)
    assert d["route"] == "restrict" and d["level"] == "elevated" and SIGNS[0] in d["guidance"]
    assert not MONEY & set(d["allowed"]) and "freeze_card" in d["allowed"]


ARC = {"scam": 0.91, "threshold": 0.8, "on": True, "cues": ["secrecy", "safe_account"]}


def test_two_signs_or_a_sign_and_arc_make_it_likely():
    d = decide(SIGNS, None, False, story=True)
    assert (d["route"], d["rule"]) == ("protect", "described_two_signs")
    d = decide(SIGNS[:1], ARC, False, story=True)
    assert (d["route"], d["rule"]) == ("protect", "described_and_arc")
    assert d["reasons"] == ["told to keep it secret", "told to move money to keep it safe"]


def test_arc_alone_turns_payments_off_but_does_not_name_a_scam():
    d = decide([], ARC, False)
    assert (d["route"], d["rule"]) == ("restrict", "arc_score")
    assert not MONEY & set(d["allowed"])
    assert decide([], {**ARC, "cues": []}, False)["reasons"] == ["Arc hears a scam in this call"]


def test_a_score_under_the_threshold_changes_nothing():
    d = decide([], {**ARC, "scam": 0.79, "on": False}, False)
    assert (d["route"], d["rule"], d["reasons"]) == ("normal", "no_signs", [])


def test_a_low_score_quiets_one_described_sign_but_not_two():
    calm = {**ARC, "scam": 0.1, "on": False, "cues": []}
    d = decide(SIGNS[:1], calm, False, story=True)
    assert (d["route"], d["rule"]) == ("normal", "described_but_low_score")
    assert SIGNS[0] in d["reasons"] and d["guidance"] == ""  # on the record, not in Lulu's ear
    d = decide(SIGNS, calm, False, story=True)
    assert (d["route"], d["rule"]) == ("restrict", "described_two_signs")


def test_the_score_is_read_from_arcs_own_tags():
    from turn_guard import scam_score

    tag = {"tag": "safety.scam_call.customer", "p": 0.91234, "thr": 0.8, "on": True}
    cues = [
        {"tag": "safety.scam_cue.secrecy", "p": 0.9, "thr": 0.5, "on": True},
        {"tag": "safety.scam_cue.threat", "p": 0.1, "thr": 0.5, "on": False},
    ]
    state = {"safety.scam_call": [tag], "safety.scam_cue": cues}
    want = {"scam": 0.912, "threshold": 0.8, "on": True, "cues": ["secrecy"], "word": 7}
    assert scam_score({"index": 7, "current": {"state": state}}) == want
    assert (
        scam_score({"index": 7, "utterances": [{"state": state}]}) == want
    )  # the turn's last word
    assert scam_score({"index": 7, "current": {"state": {}}}) is None  # an older Arc Tagger


def test_a_scam_report_locks():
    d = decide([], None, True)
    assert d["level"] == "locked" and d["route"] == "protect" and "locked" in d["guidance"]


def test_crisis_comes_first():
    d = decide(SIGNS, None, False, crisis=True, story=True)
    assert d["route"] == "care" and "988" in d["guidance"]
    assert set(d["allowed"]) == {
        "transfer_to_human",
        "schedule_callback",
        "get_policy_info",
        "search_help",
    }


def test_a_transfer_claimed_without_the_tool_is_caught():
    from agent import phantom_claims

    said = (
        "Let me look up your saved payees to find your brother. I've got 50 dollars to your brother set up "
        "with a note about last night's dinner. Please open the app and approve it there."
    )
    assert phantom_claims(said, {"list_payees"}) == ["prepare_transfer"]
    assert phantom_claims(said, {"list_payees", "prepare_transfer"}) == []
    assert phantom_claims("I've set up a 50 USDC payment.", set()) == ["prepare_transfer"]
    # no claim: an offer, or the plain facts
    assert phantom_claims("I can set that up for you. Shall I?", set()) == []
    assert phantom_claims("Your balance is 40,250 USDC.", set()) == []


def test_an_action_claimed_in_the_present_is_caught():
    from agent import phantom_claims

    assert phantom_claims(
        "That's the scam. I'm freezing your card now to lock things down.", set()
    ) == ["freeze_card"]
    assert phantom_claims("I'm reporting this as a scam right now.", set()) == ["report_scam"]
    assert phantom_claims(
        "Preparing that transfer now. I'm setting up 50 dollars to your brother.", set()
    ) == ["prepare_transfer"]
    assert phantom_claims("I'm freezing your card now.", {"freeze_card"}) == []
    # advice and offers are not claims
    assert phantom_claims("You can freeze your card in the app, or I can do it now.", set()) == []
    assert phantom_claims("Hang up and shut down your computer.", set()) == []


def test_a_change_or_callback_announced_without_the_tool_is_caught():
    from agent import phantom_claims

    assert phantom_claims("I'm updating that now.", set()) == ["update_contact"]
    assert phantom_claims("I'm booking that callback now.", set()) == ["schedule_callback"]
    assert phantom_claims("I can book a call for her.", set()) == []


def test_an_announced_lookup_is_reminded_once_a_turn():
    import asyncio

    from agent import AgentSession, MockBank

    async def send(_):
        pass

    agent, say = (
        AgentSession(MockBank(), None, send),
        "That's a great question. Let me pull up our fees.",
    )
    assert "waiting" in asyncio.run(agent.check_reply(say))
    assert asyncio.run(agent.check_reply(say)) is None
    assert agent.phantoms == []
    agent.new_turn()
    agent.turn_tools.add("get_policy_info")
    assert asyncio.run(agent.check_reply(say)) is None

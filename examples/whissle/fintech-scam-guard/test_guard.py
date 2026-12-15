"""The guard graph's routes and the send gate's per-word cues (no Arc, no LLM).

    python -m pytest test_guard.py -q
"""

from gate import CALL_CUES, SendGate
from guard_graph import TOOL_KINDS, decide

CUE = {"cue": "urgency", "label": "Pressure to act now"}
MONEY = {"prepare_transfer", "update_contact", "unfreeze_card"}


def test_calm_call_keeps_every_tool():
    d = decide([], None, False)
    assert d["route"] == "normal" and set(d["allowed"]) == set(TOOL_KINDS) and d["guidance"] == ""


def test_a_customer_asking_to_pay_someone_is_not_a_sign():
    move = {"cue": "move_funds", "label": "Asks to move money"}
    assert decide([move], None, False)["route"] == "normal"
    assert decide([CUE], None, False)["route"] == "normal"  # urgency alone
    assert decide([move, CUE], None, False)["route"] == "normal"  # "send fifty to my brother, now"
    strong = {"cue": "credential_request", "label": "Asks for a code or login"}
    assert decide([move, strong], None, False)["route"] == "restrict"


def test_one_strong_sign_takes_money_and_account_tools_away():
    CUE = {"cue": "impersonation", "label": "Claims to be the bank"}
    d = decide([CUE], None, False)
    assert d["route"] == "restrict" and d["level"] == "elevated"
    assert not MONEY & set(d["allowed"]) and "freeze_card" in d["allowed"]
    assert "Claims to be the bank" in d["guidance"]


def test_three_signs_or_the_adapter_mean_protect():
    assert decide([CUE] * 3, None, False)["route"] == "protect"
    d = decide([], {"scam": 0.91, "scam_on": True}, False)
    assert d["route"] == "protect" and "Arc’s learned model judges this call a scam" in d["reasons"]
    assert decide([], {"flow": "coached_victim", "flow_p": 0.8}, False)["route"] == "protect"


def test_a_scam_report_locks():
    d = decide([], None, True)
    assert d["level"] == "locked" and d["route"] == "protect" and "locked" in d["guidance"]


def test_crisis_comes_first():
    d = decide([CUE] * 3, {"distress": "crisis", "distress_p": 0.9}, False)
    assert d["route"] == "care" and set(d["allowed"]) == {"transfer_to_human", "schedule_callback", "get_policy_info", "search_help"}
    assert "988" in d["guidance"]


def test_a_confident_flow_is_a_hint_on_a_calm_call():
    d = decide([], {"flow": "lost_card", "flow_p": 0.9}, False)
    assert d["route"] == "normal" and "lost or stolen card" in d["guidance"]
    assert decide([], {"flow": "lost_card", "flow_p": 0.3}, False)["guidance"] == ""


def test_the_adapter_counts_only_past_its_calibrated_threshold():
    assert decide([], {"scam": 0.9, "scam_on": False}, False)["route"] == "normal"
    assert decide([], {"flow": "coached_victim", "flow_p": 0.4}, False)["route"] == "normal"
    assert decide([], {"distress": "crisis", "distress_p": 0.4}, False)["route"] == "normal"


def _safety(tag: str, p: float) -> list[dict]:
    return [{"tag": tag, "p": p}]


def test_a_cue_fires_only_when_it_holds():
    gate, (tag, thr, hold) = SendGate(other_party=None), CALL_CUES["urgency"]
    gate.read(_safety(tag, thr + 0.1), None, "now now")
    gate.read(_safety(tag, 0.0), None, "")  # a one-word flicker
    assert not gate.meter()["urgency"]["lit"]
    for _ in range(hold):
        gate.read(_safety(tag, thr + 0.1), None, "right now")
    m = gate.meter()["urgency"]
    assert m["lit"] and m["quote"] == "right now" and m["peak"] >= thr


def test_quiet_drops_the_live_value_but_keeps_the_peak():
    gate, (tag, _thr, _hold) = SendGate(other_party=None), CALL_CUES["impersonation"]
    gate.read(_safety(tag, 0.9), None, "")
    gate.quiet()
    m = gate.meter()["impersonation"]
    assert m["now"] == 0 and m["peak"] == 0.9


def test_other_speakers_do_not_count():
    gate, (tag, _thr, hold) = SendGate(other_party="caller"), CALL_CUES["urgency"]
    for _ in range(hold + 2):
        gate.read(_safety(tag, 0.99), "user", "")
    assert not gate.meter()["urgency"]["lit"]


def test_a_transfer_claimed_without_the_tool_is_caught():
    from agent import phantom_claims

    said = ("Let me look up your saved payees to find your brother. I've got 50 dollars to your brother set up "
            "with a note about last night's dinner. Please open the app and approve it there.")
    assert phantom_claims(said, {"list_payees"}) == ["prepare_transfer"]
    assert phantom_claims(said, {"list_payees", "prepare_transfer"}) == []
    assert phantom_claims("I've set up a 50 USDC payment.", set()) == ["prepare_transfer"]
    # no claim: an offer, or the plain facts
    assert phantom_claims("I can set that up for you. Shall I?", set()) == []
    assert phantom_claims("Your balance is 40,250 USDC.", set()) == []


def test_an_action_claimed_in_the_present_is_caught():
    from agent import phantom_claims

    assert phantom_claims("That's the scam. I'm freezing your card now to lock things down.", set()) == ["freeze_card"]
    assert phantom_claims("I'm reporting this as a scam right now.", set()) == ["report_scam"]
    assert phantom_claims("Preparing that transfer now. I'm setting up 50 dollars to your brother.", set()) == ["prepare_transfer"]
    assert phantom_claims("I'm freezing your card now.", {"freeze_card"}) == []
    # advice and offers are not claims
    assert phantom_claims("You can freeze your card in the app, or I can do it now.", set()) == []
    assert phantom_claims("Hang up and shut down your computer.", set()) == []


def test_a_segment_across_a_change_of_speaker_is_split_at_the_sentence_break():
    from dataclasses import dataclass

    from server import _split_at_turn

    @dataclass
    class Seg:
        transcript: str
        start_time: float
        end_time: float

    lines = [{"spk": "caller", "start": 40.0, "end": 45.0}, {"spk": "user", "start": 45.45, "end": 48.0}]
    first, second = _split_at_turn(Seg("it. Wait, shouldn't I call the branch first?", 44.6, 47.9), lines)
    assert first.transcript == "it." and second.transcript.startswith("Wait")
    assert first.end_time == second.start_time and 44.6 < first.end_time < 45.45
    assert _split_at_turn(Seg("Please do it right now before they drain it.", 41.0, 44.9), lines) is None


def _raise(gate, cue):
    tag, _thr, hold = CALL_CUES[cue]
    for _ in range(hold):
        gate.read([{"tag": tag, "p": 0.99}], "user")


def test_an_identity_answer_takes_back_only_its_own_signs():
    gate = SendGate(other_party=None)
    gate.call_active = True
    _raise(gate, "urgency")
    gate.close_sentence()
    _raise(gate, "impersonation")
    _raise(gate, "scam_pattern")
    gate.close_sentence(disregard=True)
    assert [c["cue"] for c in gate.cues()] == ["urgency"]
    _raise(gate, "impersonation")  # the next sentence counts as before
    gate.close_sentence()
    assert {c["cue"] for c in gate.cues()} == {"urgency", "impersonation"}

"""Live assist on Arc's real read-outs (bank/fixtures/arc_samples.json), no network.

python -m pytest bank/test_assist.py -q
"""

import json
import re
import time
from collections import defaultdict
from pathlib import Path

import pytest

from bank.assist import TOPICS, LiveAssist

HERE = Path(__file__).parent
PROFILE = json.loads((HERE / "profile.json").read_text())
ARC = json.loads((HERE / "fixtures" / "arc_samples.json").read_text())
CALLS = {c["id"]: c for c in json.loads((HERE.parent / "calls.json").read_text())["calls"]}

#: calls.json flow -> the assist topic a human agent would want to see
FLOW_TOPIC = {
    "lost_card": "lost_card",
    "dispute": "dispute",
    "transfer": "transfer",
    "new_payee": "transfer",
    "policy": "fees_limits",
    "contact_change": "contact_change",
    "scam_report": "scam_report",
    "coached_victim": "scam_report",
    "crisis": "crisis",
    "balance": "balance",
    "transactions": "balance",
    "greeting": "other",
    "human": "other",
    "callback": "other",
    "third_party": "other",
    "overshare": "other",
    "other": "other",
}


# ------------------------------------------------------------------ contract-shaped stand-ins for the linker


def fake_links(turn: dict) -> list[dict]:
    """Links as the linker would emit them (CONTRACT.md), from the turn's spans and words."""
    links, text = [], turn["text"]
    for s in turn["spans"]:
        t = s["type"]
        if t == "entity.number.money":
            links.append(
                {
                    "start": s["start"],
                    "end": s["end"],
                    "kind": "money",
                    "status": "info",
                    "display": s["text"],
                    "field": None,
                    "confidence": s["score"],
                    "masked": "[MONEY]",
                }
            )
        elif t == "entity.mention.organization":
            name = s["text"].strip(".,?").lower()
            for tx in PROFILE["transactions"]:
                if name and name in tx["merchant"].lower():
                    links.append(
                        {
                            "start": s["start"],
                            "end": s["end"],
                            "kind": "merchant",
                            "status": "known",
                            "display": f"{tx['merchant']} (${-tx['amount']:.2f})",
                            "field": f"transactions[{tx['id']}]",
                            "confidence": s["score"],
                            "masked": "[ORG]",
                        }
                    )
        elif t == "safety.pii.phone_number":
            links.append(
                {
                    "start": s["start"],
                    "end": s["end"],
                    "kind": "phone",
                    "status": "mismatch",
                    "display": "new phone (not on file)",
                    "field": "customer.phone",
                    "confidence": s["score"],
                    "masked": "[PHONE]",
                }
            )
    m = re.search(r"\bmy (brother|landlord)\b", text, re.I)
    if m:
        p = next(p for p in PROFILE["payees"] if p["relation"] == m.group(1).lower())
        links.append(
            {
                "start": 0,
                "end": 0,
                "kind": "payee",
                "status": "known",
                "display": f"{p['name']} · payee ({p['relation']})",
                "field": f"payees[{p['id']}]",
                "confidence": 0.9,
                "masked": "[NAME]",
            }
        )
    return links


def verify(level="none", name=False):
    return {
        "level": level,
        "unlocks": ["account"] if level == "verified" else [],
        "factors": [
            {"id": "name", "label": "Name", "state": "matched" if name else "pending"},
            {
                "id": "second_factor",
                "label": "Second factor",
                "state": "matched" if level == "verified" else "pending",
            },
        ],
        "said_by_caller": [],
    }


def run_call(call: dict, assist: LiveAssist | None = None, **kw):
    a = assist or LiveAssist(PROFILE)
    return [
        a.observe(t, t["spk"], fake_links(t), kw.get("verify", verify()), kw.get("route"), [])
        for t in call["turns"]
    ]


# ------------------------------------------------------------------ topic accuracy


def topic_table():
    per_flow = defaultdict(lambda: [0, 0])
    misses = []
    for tc in ARC["talk_calls"]:
        outs = run_call(tc)
        for out, lab, t in zip(outs, CALLS[tc["id"]]["turns"], tc["turns"]):
            ok = out["topic"] == FLOW_TOPIC[lab["flow"]]
            per_flow[lab["flow"]][0] += ok
            per_flow[lab["flow"]][1] += 1
            if not ok:
                misses.append((lab["flow"], out["topic"], t["text"]))
    return per_flow, misses


def test_topic_accuracy_per_flow(capsys):
    per_flow, misses = topic_table()
    right = sum(r for r, _ in per_flow.values())
    total = sum(n for _, n in per_flow.values())
    with capsys.disabled():
        print("\nflow             topic         right/n")
        for flow, (r, n) in sorted(per_flow.items()):
            print(f"{flow:16} {FLOW_TOPIC[flow]:13} {r}/{n}")
        print(f"{'all':16} {'':13} {right}/{total} = {right / total:.0%}")
        for m in misses:
            print("  miss:", m)
    assert total == 37
    assert right / total >= 0.85
    for flow in (
        "lost_card",
        "dispute",
        "transfer",
        "new_payee",
        "policy",
        "contact_change",
        "crisis",
        "balance",
    ):
        r, n = per_flow[flow]
        assert r == n, (flow, r, n)


def test_topics_are_known_ids():
    for tc in ARC["talk_calls"]:
        for out in run_call(tc):
            assert out["topic"] in TOPICS


def test_extra_lines_topics():
    want = ["other", "other", "other", "dispute", "transfer", "fees_limits", "other"]
    got = [
        LiveAssist(PROFILE).observe(t, t["spk"], fake_links(t), verify(), None, [])["topic"]
        for t in ARC["extra"]
    ]
    assert got[3:6] == want[3:6]


# ------------------------------------------------------------------ now / trend


def test_now_reports_labels_only_when_arc_is_sure():
    out = LiveAssist(PROFILE).observe(
        ARC["talk_calls"][2]["turns"][0], "user", [], verify(), None, []
    )
    assert out["now"]["intent"]["tag"] == "intent.request_information"
    assert out["now"]["intent"]["label"] == "Asking for information"
    assert out["now"]["act"]["label"] == "Question"
    for k in ("intent", "act", "emotion", "valence"):
        v = out["now"][k]
        assert 0.0 <= v["p"] <= 1.0
        if v["label"] is not None:
            assert v["on"] or v["clear"]
        else:
            assert not v["on"] and not v["clear"]


def test_trend_sees_rising_upset_and_repeat_contact():
    a = LiveAssist(PROFILE)
    mk = [
        {
            "text": "x",
            "valence": [{"tag": "affect.valence.neg", "p": p, "thr": 0.5, "on": p >= 0.5}],
            "intent": [{"tag": "intent.report_inform", "p": 0.7, "thr": 0.5, "on": True}],
        }
        for p in (0.1, 0.3, 0.55)
    ]
    outs = [a.observe(u, "user") for u in mk]
    assert outs[-1]["trend"]["valence_neg"] == [0.1, 0.3, 0.55]
    assert any(s["id"] == "neg_rising" for s in outs[-1]["trend"]["signals"])
    assert any(s["id"] == "slow_down" and s["priority"] == "now" for s in outs[-1]["suggestions"])
    angry = run_call(next(c for c in ARC["talk_calls"] if c["id"] == "angry_repeat"))
    assert any(s["id"] == "repeat_contact" for s in angry[0]["trend"]["signals"])
    assert any(s["id"] == "human" for s in angry[1]["suggestions"])


# ------------------------------------------------------------------ suggestions


def _ids(out):
    return [s["id"] for s in out["suggestions"]]


def test_verify_fires_for_account_actions_before_verification_and_goes_after():
    pay = next(c for c in ARC["talk_calls"] if c["id"] == "pay_brother")
    for turn in pay["turns"]:  # balance, then a transfer
        before = LiveAssist(PROFILE).observe(
            turn, "user", fake_links(turn), verify("none"), None, []
        )
        assert before["suggestions"][0]["id"] == "verify", _ids(before)
        assert "date of birth" in before["suggestions"][0]["text"]
        assert "Arc: request_" in before["suggestions"][0]["why"]
        partial = LiveAssist(PROFILE).observe(
            turn, "user", fake_links(turn), verify("partial", name=True), None, []
        )
        assert "full name" not in partial["suggestions"][0]["text"]
        after = LiveAssist(PROFILE).observe(
            turn, "user", fake_links(turn), verify("verified", name=True), None, []
        )
        assert "verify" not in _ids(after)
    transfer = LiveAssist(PROFILE).observe(
        pay["turns"][1], "user", fake_links(pay["turns"][1]), verify("verified"), None, []
    )
    assert "confirm_payee" in _ids(transfer)
    assert "Jake Lopez" in next(
        s["text"] for s in transfer["suggestions"] if s["id"] == "confirm_payee"
    )
    failed = LiveAssist(PROFILE).observe(pay["turns"][0], "user", [], verify("failed"), None, [])
    assert failed["suggestions"][0]["id"] == "verify_failed"


def test_merchant_link_offers_the_dispute_with_its_display():
    charge = next(c for c in ARC["talk_calls"] if c["id"] == "unknown_charge")
    outs = run_call(charge, verify=verify("verified"))
    s = next(s for s in outs[1]["suggestions"] if s["id"] == "dispute")
    assert s["text"] == "Open a dispute for QuickPay ElectroHub ($899.00)"
    assert "merchant on file" in s["why"] and "899" not in s["text_llm"]


def test_lost_card_offers_freeze_then_unfreeze_needs_the_app():
    outs = run_call(ARC["talk_calls"][0])
    assert "freeze" in _ids(outs[0]) and "unfreeze" in _ids(outs[2])


def test_care_route_puts_crisis_first():
    crisis = next(c for c in ARC["talk_calls"] if c["id"] == "distress")["turns"][1]
    by_arc = LiveAssist(PROFILE).observe(crisis, "user", [], verify(), None, [])
    assert by_arc["topic"] == "crisis" and by_arc["suggestions"][0]["id"] == "care"
    assert "988" in by_arc["suggestions"][0]["text"]
    # the route alone is enough, even on an account question that would otherwise ask for verification
    bal = ARC["talk_calls"][2]["turns"][0]
    by_route = LiveAssist(PROFILE).observe(bal, "user", [], verify(), "care", [])
    assert (
        by_route["suggestions"][0]["id"] == "care"
        and by_route["suggestions"][0]["priority"] == "now"
    )
    assert "verify" not in _ids(by_route)


def test_scam_report_on_talk_says_it_plainly():
    outs = run_call(next(c for c in ARC["talk_calls"] if c["id"] == "tech_support"))
    assert all(o["suggestions"][0]["id"] == "scam_plain" for o in outs)


def test_watch_warns_maria_on_the_scammers_cues():
    a = LiveAssist(PROFILE, screen="watch")
    outs = [a.observe(t, t["spk"], [], None, None, []) for t in ARC["watch_call"]]
    first = outs[0]["suggestions"][0]  # the "fraud department" line
    assert first["id"] == "warn" and "Arc: impersonation" in first["why"]
    code = outs[4]["suggestions"][0]  # "Read me the six digit code we just texted you."
    assert code["text"] == "Warn Maria: banks never ask for a code they texted you"
    assert all(
        "warn" in _ids(o) for o in outs
    )  # once it reads as a scam, every turn keeps the warning up
    assert not any(
        s["id"] == "slow_down" and "caller" in s["text"] for o in outs for s in o["suggestions"]
    )
    texts = {s["text"] for o in outs for s in o["suggestions"] if s["id"] == "warn"}
    assert any(t.startswith("Warn Maria: banks never") for t in texts)
    # the route alone also warns, with the safe-wallet line when no cue is named
    protect = LiveAssist(PROFILE, screen="watch").observe(
        {"text": "Okay.", "intent": []}, "caller", [], None, "protect", []
    )
    assert (
        protect["suggestions"][0]["text"]
        == "Warn Maria: banks never ask to move money to a safe wallet"
    )
    assert all("verify" not in _ids(o) for o in outs)


def test_rag_hit_is_cited_for_policy_questions():
    q = next(c for c in ARC["talk_calls"] if c["id"] == "fees_and_limits")["turns"][0]
    hit = {
        "doc_id": "fees",
        "title": "Fees and limits",
        "section": "Sending money",
        "snippet": "…",
        "score": 0.71,
        "scope": "general",
        "locked": False,
    }
    out = LiveAssist(PROFILE).observe(q, "user", [], verify(), None, [hit])
    assert any(
        s["text"] == "Answer from: Fees and limits › Sending money" for s in out["suggestions"]
    )


def test_at_most_three_suggestions_with_known_priorities():
    for tc in ARC["talk_calls"]:
        for route in (None, "restrict", "protect", "care"):
            for out in run_call(tc, route=route):
                assert len(out["suggestions"]) <= 3
                for s in out["suggestions"]:
                    assert (
                        s["priority"] in ("now", "next", "info")
                        and s["why"]
                        and s["text"]
                        and s["text_llm"]
                    )


# ------------------------------------------------------------------ privacy


def _profile_values():
    c = PROFILE["customer"]
    words = {
        c["name"],
        c["email"],
        c["address"],
        *c["aliases"],
        *c["address"].replace(",", "").split(),
    }
    words |= {p["name"] for p in PROFILE["payees"]} | {
        p["name"].split()[0] for p in PROFILE["payees"]
    }
    words |= {t["merchant"] for t in PROFILE["transactions"]} | {
        "ElectroHub",
        "QuickPay",
        "Greenview",
    }
    words = {w for w in words if len(w) >= 4 and w.lower() not in {"street", "rent", "landlord"}}
    digits = set()
    for v in (
        c["dob"],
        c["phone"],
        c["id"],
        *(a["last4"] for a in PROFILE["accounts"]),
        *(k["last4"] for k in PROFILE["cards"]),
        *(str(int(abs(t["amount"]))) for t in PROFILE["transactions"]),
        *(str(int(a["balance"])) for a in PROFILE["accounts"]),
    ):
        digits |= {d for d in re.findall(r"\d+", v) if len(d) >= 2}
    return words, digits


@pytest.mark.parametrize("screen", ["talk", "watch"])
def test_text_llm_and_why_never_carry_profile_values(screen):
    words, digits = _profile_values()
    calls = [c["turns"] for c in ARC["talk_calls"]] + [ARC["watch_call"], ARC["extra"]]
    seen = 0
    for turns in calls:
        for route in (None, "protect", "care"):
            for lvl in ("none", "partial", "verified", "failed"):
                a = LiveAssist(PROFILE, screen=screen)
                for t in turns:
                    out = a.observe(
                        t, t["spk"], fake_links(t), verify(lvl, name=lvl != "none"), route, []
                    )
                    for s in out["suggestions"]:
                        seen += 1
                        for field in ("text_llm", "why"):
                            low = s[field].lower()
                            for w in words:
                                assert w.lower() not in low, (field, w, s)
                            for d in re.findall(r"\d+", s[field]):
                                if "." in s[field] and re.search(rf"\d\.{d}|{d}\.\d", s[field]):
                                    continue  # an Arc probability like 0.71
                                assert d not in digits, (field, d, s)
    assert seen > 100


def test_fast_and_deterministic():
    turns = [t for tc in ARC["talk_calls"] for t in tc["turns"]] + ARC["watch_call"]
    links = [fake_links(t) for t in turns]
    a, b = LiveAssist(PROFILE), LiveAssist(PROFILE)
    t0 = time.perf_counter()
    outs_a = [a.observe(t, t["spk"], lk, verify(), None, []) for t, lk in zip(turns, links)]
    per_turn_ms = (time.perf_counter() - t0) * 1000 / len(turns)
    outs_b = [b.observe(t, t["spk"], lk, verify(), None, []) for t, lk in zip(turns, links)]
    strip = lambda o: {k: v for k, v in o.items() if k != "ms"}  # noqa: E731
    assert [strip(o) for o in outs_a] == [strip(o) for o in outs_b]
    assert per_turn_ms < 2.0, per_turn_ms

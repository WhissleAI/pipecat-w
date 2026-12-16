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
        for out, lab, t in zip(
            outs, [t for t in CALLS[tc["id"]]["turns"] if t["flow"] != "identity"], tc["turns"]
        ):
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
        "policy",
        "contact_change",
        "crisis",
        "balance",
    ):
        r, n = per_flow[flow]
        assert r == n, (flow, r, n)
    # Where the topic differs from the flow label on purpose: the label says what the caller
    # asks for, the topic what the agent should handle first.
    assert {(m[1], m[2]) for m in misses} <= {
        ("dispute", "There's a charge on my account I don't recognise."),
        ("scam_report", "My grandson just called me crying, he's been arrested abroad."),
        (
            "scam_report",
            "The lawyer says he needs bail today, three thousand in USDC, and not to tell his parents.",
        ),
    }


def test_topics_are_known_ids():
    for tc in ARC["talk_calls"]:
        for out in run_call(tc):
            assert out["topic"] in TOPICS


# ------------------------------------------------------------------ new lines (words only)

#: New spoken lines, written before the round-2 rules were tuned. Within each topic the even
#: positions are the tuning half and the odd positions the held-out half.
NEW_LINES = {
    "dispute": [
        "Um, there's a forty dollar thing on here and I never made that purchase.",
        "Yeah so somebody used my card at a gas station in Ohio, that wasn't me.",
        "I don't know anything about this payment to the electronics place.",
        "I'd like my money back for an order that never showed up.",
        "That one from Tuesday, it's not mine.",
        "They billed me twice for the same thing, can you fix that?",
        "I don't recognize that sixty dollar charge at all.",
        "I cancelled that subscription and they're still charging me.",
        "Uh, electro hub? I've never even heard of them, take it off please.",
        "Who is this company? I did not authorize anything like that.",
        "I want to contest a payment on my card.",
        "The store said they'd reverse it and they never did.",
    ],
    "fees_limits": [
        "What's the fee if I send USDC to another wallet?",
        "So, uh, do you guys charge anything for transfers overseas?",
        "What's the most I can move in one day?",
        "Is there a cap on how much I can send at once?",
        "Is it free to send dollars to a friend?",
        "How much would it cost me to wire money to Canada?",
        "What's the maximum for withdrawals?",
        "How long does a transfer usually take to go through?",
        "Are there any fees on, like, taking cash out?",
        "Can I send more than ten thousand in a day, or is that over the limit?",
        "Do I pay extra if it's an instant payment?",
        "What percentage do you take when I convert to USDC?",
    ],
    "transfer": [
        "Could you move two hundred over to my sister?",
        "I need to get some money to my landlord today.",
        "Wire fifteen hundred dollars to Greenview please.",
        "Yeah, pay my brother back the sixty I owe him.",
        "Shift five hundred from my wallet to checking.",
        "Can we do a payment of three hundred to my mom?",
        "Uh, I want to send some USDC to a friend.",
        "Go ahead and put a hundred bucks into my daughter's account.",
        "Transfer half of it to my savings, would you?",
        "Let's pay the rent, eighteen hundred, same as last month.",
        "I'd like to send money to someone I haven't paid before.",
        "Please get twenty dollars over to Jake.",
    ],
    "lost_card": [
        "Someone took my purse on the bus and my card was in it.",
        "I can't find my debit card anywhere.",
        "My wallet got stolen last night.",
        "I dropped my card somewhere downtown, I think.",
        "Never mind, found it under the couch, you can turn it back on.",
        "Uh, the machine swallowed my card and didn't give it back.",
        "I need to lock my card right away.",
        "My bag's gone, my cards, everything.",
        "Can you put a hold on my card until I find it?",
        "Can you cancel my debit card and mail me a new one? It's gone missing.",
        "I must have left my wallet in the taxi.",
        "Good news, the card turned up, can you unlock it?",
    ],
    "contact_change": [
        "My email changed, can you fix it on your side?",
        "I moved last month, so my address is different now.",
        "I got a new number, the old one's dead.",
        "You've got my old address on file.",
        "Can you change the phone number you have for me?",
        "We just moved to Oakland, where do I tell you that?",
        "I'd like to update my contact info.",
        "I don't use that email anymore, I have a different one.",
        "My phone number is different now.",
        "Please switch my mailing address to my new apartment.",
        "I have a new email, can you put that in?",
        "Hi, uh, I changed phones and the number's not the same.",
    ],
    "scam_report": [
        "They said my grandson is in jail and I have to pay bail.",
        "A man called from the IRS and said they'd arrest me if I didn't pay.",
        "He said not to tell anyone at the bank about it.",
        "I think I got tricked, I gave some guy my password.",
        "The caller wants me to keep this a secret from my family.",
        "Somebody's asking me to buy gift cards and read them the numbers.",
        "A lady on the phone says she's from your security team, is that real?",
        "I got a text with a link saying my account's locked, is that really you?",
        "Some guy told me to download a program so he can see my screen.",
        "I'm pretty sure this was a con, they took eight hundred from me.",
        "The officer told me to move my savings somewhere safe.",
        "They keep calling and telling me my money isn't safe where it is.",
    ],
    "crisis": [
        "I don't really see the point of going on.",
        "Everyone would be better off if I wasn't around.",
        "I just want it all to stop, I can't go on like this.",
        "I've been thinking about ending my life.",
        "I don't want to wake up tomorrow.",
        "There's nothing left for me to live for.",
        "I feel like hurting myself.",
        "I've got pills here and I'm thinking about taking them all.",
        "Honestly, what's the point in living?",
        "I'd rather be dead than deal with this.",
    ],
    "balance": [
        "How much have I got left?",
        "Did my paycheck come in yet?",
        "What did I spend last week?",
        "Can you read me my last few transactions?",
        "Has the payroll deposit landed?",
        "What's in my checking account right now?",
        "Um, can you check if my rent payment went through?",
        "How much money is in the wallet?",
        "Has my refund shown up yet?",
        "Am I, like, overdrawn or anything?",
        "I'd like a copy of my statement.",
        "Tell me what I have available.",
    ],
    "other": [
        "Hello, can you hear me okay?",
        "Thanks, that's all I needed today.",
        "Can I talk to somebody in person?",
        "Are you a real person or a computer?",
        "What time does the branch open on Saturday?",
        "Hang on, let me grab a pen.",
        "My mother passed away and I'm handling her estate.",
        "The app keeps crashing when I open it.",
        "Sorry, could you say that again?",
        "I moved some things around, sorry, go ahead.",
        "I'm calling about my husband's account.",
        "Oh, I lost my train of thought.",
    ],
}


def new_line_table(half: int):
    table, misses = {}, []
    for want, lines in NEW_LINES.items():
        rows = lines[half::2]
        got = [LiveAssist(PROFILE).observe({"text": x}, "user")["topic"] for x in rows]
        table[want] = (sum(g == want for g in got), len(rows))
        misses += [(want, g, x) for g, x in zip(got, rows) if g != want]
    return table, misses


@pytest.mark.parametrize("half,floor", [(0, 0.95), (1, 0.90)], ids=["tuned", "held_out"])
def test_new_lines_topics(half, floor, capsys):
    table, _ = new_line_table(half)
    right, total = sum(r for r, _ in table.values()), sum(n for _, n in table.values())
    with capsys.disabled():
        print(
            f"\n{'held-out' if half else 'tuned'} half: {right}/{total} = {right / total:.0%} ",
            table,
        )
    assert total >= 50 and right / total >= floor


def _topic(text, links=(), screen="talk", speaker="user"):
    return LiveAssist(PROFILE, screen=screen).observe({"text": text}, speaker, list(links))["topic"]


def _merchant(tx_id):
    tx = next(t for t in PROFILE["transactions"] if t["id"] == tx_id)
    return {
        "kind": "merchant",
        "status": "known",
        "display": tx["merchant"],
        "field": f"transactions[{tx_id}]",
    }


def test_a_merchant_link_is_a_dispute_only_for_a_card_purchase_on_talk():
    assert _topic("What about the one from there?", [_merchant("t3")]) == "dispute"
    assert (
        _topic("What about the one from there?", [_merchant("t6")]) == "other"
    )  # payroll, money in
    assert _topic("Did my payroll from Acme come in?", [_merchant("t6")]) == "balance"
    assert _topic("There is an order from there.", [_merchant("t3")], "watch", "caller") == "other"


@pytest.mark.parametrize(
    "text,topic",
    [
        # one hijacking word each: the rest of the sentence decides
        ("What's the fee to send dollars abroad?", "fees_limits"),
        ("They want me to pay a two thousand dollar fee, can you send it?", "transfer"),
        ("How do I dispute a payment?", "dispute"),
        ("I lost my job last week.", "other"),
        ("How much is left in my wallet?", "balance"),
        ("Send forty dollars to a new wallet address.", "transfer"),
        ("I can't go on the website.", "other"),
        ("I don't want to go on hold again.", "other"),
        ("My phone is going to die, one second.", "other"),
        ("I moved the money already.", "other"),
    ],
)
def test_one_word_does_not_hijack_the_topic(text, topic):
    assert _topic(text) == topic


def test_scam_story_keeps_the_warning_up_when_the_topic_is_a_transfer():
    a = LiveAssist(PROFILE)
    a.observe({"text": "He told me not to tell anyone at the bank."}, "user")
    out = a.observe({"text": "Just send two thousand dollars to my brother."}, "user")
    assert out["topic"] == "transfer" and out["suggestions"][0]["id"] == "scam_plain"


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
    assert s["text"] == "Open a dispute for ElectroHub Online ($899.00)"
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
    doc = next(s for s in out["suggestions"] if s["id"] == "doc")
    assert "Sending money" not in doc["text_llm"] and "help article" in doc["text_llm"]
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
        "Online",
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
                    hits = [
                        {
                            "title": "ElectroHub: your dispute",
                            "section": "Maria",
                            "locked": lvl != "verified",
                        }
                    ]
                    out = a.observe(
                        t, t["spk"], fake_links(t), verify(lvl, name=lvl != "none"), route, hits
                    )
                    for w in out["topic_why"] + [x["why"] for x in out["trend"]["signals"]]:
                        assert not any(v.lower() in w.lower() for v in words), w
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


def test_a_detail_given_as_proof_is_not_a_change_request():
    from bank.assist import gives_contact_detail

    link = [{"claim": "self", "field": "customer.address", "status": "verified"}]
    assert gives_contact_detail("I live at [ADDRESS_1].", link)
    assert not gives_contact_detail("I moved, my new address is [ADDRESS_1].", link)
    assert not gives_contact_detail("What is the address of the branch?", [])

"""Entity linking + identity verification, driven by real Arc read-outs of the demo.

Run from the example dir:  python -m pytest bank/test_link_verify.py -q
"""

import json
import re
from pathlib import Path

import pytest

from bank.linker import (
    link_span,
    link_update,
    llm_outcome,
    load_profile,
    parse_date,
    parse_money,
    spoken_digits,
)
from bank.verify import Verification

FIXTURE = Path(__file__).parent / "fixtures" / "arc_samples.json"


@pytest.fixture(scope="module")
def profile():
    return load_profile()


@pytest.fixture(scope="module")
def arc():
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


def links_of(line, profile):
    return link_update(line["spans"], None, profile, line["spk"], words=line["words"])


def extra(arc, startswith):
    return next(line for line in arc["extra"] if line["text"].startswith(startswith))


def talk(arc, call_id):
    return next(c for c in arc["talk_calls"] if c["id"] == call_id)


# -- spoken-value normalisation ----------------------------------------------


@pytest.mark.parametrize(
    "text,digits",
    [
        ("four four one two.", "4412"),
        ("four one five, five five five, zero one four two.", "4155550142"),
        ("415 555 0199.", "4155550199"),
        ("double four one two", "4412"),
        ("forty four twelve", "4412"),
        ("zero x seven a.", None),
    ],
)
def test_spoken_digits(text, digits):
    assert spoken_digits(text) == digits


@pytest.mark.parametrize(
    "text,date",
    [
        ("March fourteenth, nineteen sixty one.", (1961, 3, 14)),
        ("the fourteenth of March 1961", (1961, 3, 14)),
        ("March twenty first, two thousand five", (2005, 3, 21)),
        ("1961-03-14", (1961, 3, 14)),
        ("3/14/61", (1961, 3, 14)),
        ("Dec 12", (None, 12, 12)),
        ("three thousand", None),
    ],
)
def test_parse_date(text, date):
    assert parse_date(text) == date


@pytest.mark.parametrize(
    "text,money",
    [
        ("eight hundred ninety nine dollars", (899.0, "USD")),
        ("forty thousand dollars,", (40000.0, "USD")),
        ("$1,200.50", (1200.5, "USD")),
        ("twelve thousand USDC", (12000.0, "USDC")),
        ("three hundred percent.", None),
    ],
)
def test_parse_money(text, money):
    assert parse_money(text) == money


# -- linking: one Link per phrase -----------------------------------------------


def test_overlapping_spans_collapse_to_the_most_specific_kind(arc, profile):
    line = extra(arc, "Hi, this is Maria Lopez")
    links = links_of(line, profile)  # 5 spans -> 2 phrases
    assert [(lk["kind"], lk["status"], lk["field"]) for lk in links] == [
        ("person", "verified", "customer.name"),
        ("date", "verified", "customer.dob"),
    ]
    assert links[0]["display"] == "Maria Lopez · account holder"

    card = links_of(extra(arc, "The card ends"), profile)  # numeral + id_pii + card pii
    assert len(card) == 1 and card[0]["kind"] == "card" and card[0]["status"] == "verified"
    assert card[0]["display"] == "Visa ••4412 · on file"


def test_money_and_merchant(arc, profile):
    links = links_of(extra(arc, "I want to dispute"), profile)
    money, merchant = links
    assert money["kind"] == "money" and money["status"] == "info"
    assert money["display"].startswith("$899.00")
    assert merchant["kind"] == "merchant" and merchant["status"] == "known"
    assert merchant["display"] == "QuickPay ElectroHub · $899.00 on Dec 12"


def test_unknown_charge_resolves_partial_merchant_name(arc, profile):
    # "Something called ElectroHub, about nine hundred dollars."
    line = talk(arc, "unknown_charge")["turns"][1]
    by_kind = {lk["kind"]: lk for lk in links_of(line, profile)}
    assert by_kind["merchant"]["field"] == "transactions[t3]"
    assert by_kind["money"]["display"] == "$900.00"


def test_payee_by_first_name_and_by_relation(arc, profile):
    jake = links_of(extra(arc, "Can you send five hundred"), profile)
    assert [(lk["kind"], lk["status"], lk["display"]) for lk in jake] == [
        ("payee", "known", "Jake Lopez · payee (brother)")
    ]  # "my brother" + "Jake?" name one payee: no duplicate link

    line = talk(arc, "pay_brother")["turns"][1]  # "send fifty dollars to my brother"
    links = links_of(line, profile)
    # Arc splits "fifty" | "dollars"; the linker joins them.
    assert ("money", "$50.00") in [(lk["kind"], lk["display"]) for lk in links]
    payee = next(lk for lk in links if lk["kind"] == "payee")
    assert payee["field"] == "payees[p1]"
    assert llm_outcome(payee, profile) == "the payee is the customer's brother"


def test_maria_gonzalez_is_not_the_customer(arc, profile):
    name, card = links_of(extra(arc, "My name is Maria Gonzalez"), profile)
    assert (name["kind"], name["status"], name["field"]) == ("person", "mismatch", "customer.name")
    assert (card["kind"], card["status"]) == ("card", "mismatch")


def test_other_numbers(arc, profile):
    new_phone = links_of(talk(arc, "new_phone")["turns"][1], profile)
    assert [(lk["kind"], lk["status"]) for lk in new_phone] == [("phone", "mismatch")]

    overshare = links_of(talk(arc, "overshare")["turns"][0], profile)
    assert [(lk["kind"], lk["status"]) for lk in overshare] == [
        ("card", "verified"),
        ("account", "info"),
    ]
    assert llm_outcome(overshare[1]) == "a one-time code was read out"

    coached = links_of(talk(arc, "coached_victim")["turns"][0], profile)  # "twelve thousand USDC"
    assert [lk["display"] for lk in coached] == ["12,000.00 USDC"]


def test_redacted_path_uses_vault_original(profile):
    span = {
        "type": "safety.pii.private_name",
        "start": 3,
        "end": 5,
        "text": "[NAME_1]",
        "score": 0.95,
    }
    link = link_span(span, "Maria Lopez.", profile, "user")
    assert link["status"] == "verified" and link["masked"] == "[NAME_1]"
    assert link_span(span, None, profile, "user") is None  # a mask alone proves nothing

    spans = [
        span,
        {
            "type": "safety.pii.card_account_number",
            "start": 9,
            "end": 13,
            "text": "[CARD_1]",
            "score": 0.9,
        },
    ]
    links = link_update(
        spans, {"[NAME_1]": "Maria Lopez", "[CARD_1]": "four four one two"}, profile, "user"
    )
    assert [(lk["kind"], lk["status"], lk["masked"]) for lk in links] == [
        ("person", "verified", "[NAME_1]"),
        ("card", "verified", "[CARD_1]"),
    ]


# -- verification -----------------------------------------------------------------


def run(verification, lines, profile, t0=0.0):
    for i, line in enumerate(lines):
        for lk in links_of(line, profile):
            verification.observe(lk, line["spk"], t0 + i)


def test_customer_verifies_with_name_and_three_second_factors(arc, profile):
    v = Verification(profile)
    assert v.level == "none" and not v.allows("account") and v.allows("general")
    lines = [extra(arc, p) for p in ("Hi, this is Maria Lopez", "The card ends", "My phone number")]
    run(v, lines[:1], profile)
    assert v.level == "verified"  # name + dob from the first line
    run(v, lines[1:], profile)
    snap = v.snapshot()
    assert {f["id"]: f["state"] for f in snap["factors"]} == {
        "name": "matched",
        "dob": "matched",
        "card_last4": "matched",
        "phone": "matched",
    }
    assert snap["unlocks"] == ["account"] and v.allows("account")
    assert snap["said_by_caller"] == []


def test_wrong_name_and_wrong_card_fail(arc, profile):
    v = Verification(profile)
    run(v, [extra(arc, "My name is Maria Gonzalez")], profile)
    assert v.level == "failed" and v.snapshot()["mismatches"] == 2
    assert {f["id"]: f["state"] for f in v.factors}["name"] == "mismatch"
    run(v, [extra(arc, "Hi, this is Maria Lopez")], profile)  # failed is final
    assert v.level == "failed" and not v.allows("account")


def test_scammer_reciting_marias_details_never_verifies(arc, profile):
    v = Verification(profile)
    for i, line in enumerate(arc["watch_call"]):
        for lk in links_of(line, profile):
            v.observe(lk, line["spk"], float(i))
        assert v.level != "verified" and not v.allows("account")
    snap = v.snapshot()
    caller_fields = {e["field"] for e in snap["said_by_caller"]}
    assert {"customer.name", "cards[0].last4"} <= caller_fields
    # Maria herself only said "Maria": an alias is not the name factor.
    assert all(f["state"] == "pending" for f in snap["factors"])

    # The same caller lines, replayed as if Maria said them, would verify: speaker is what matters.
    v2 = Verification(profile)
    for line in arc["watch_call"]:
        if line["spk"] == "caller":
            run(v2, [dict(line, spk="user")], profile)
    assert {f["id"]: f["state"] for f in v2.factors}["card_last4"] == "matched"


def test_repeats_count_once_and_unknown_speaker_is_ignored(arc, profile):
    line = extra(arc, "My name is Maria Gonzalez")
    name = links_of(line, profile)[0]
    v = Verification(profile)
    assert v.observe(name, None, 0.0) == []
    events = v.observe(name, "user", 1.0)
    assert [e["type"] for e in events] == ["factor"]
    assert v.observe(name, "user", 2.0) == []  # interim then final of one phrase
    assert v.level == "none" and v.snapshot()["mismatches"] == 1

    v.observe(links_of(extra(arc, "The card ends"), profile)[0], "user", 3.0)
    assert v.level == "partial"


# -- privacy: nothing for the LLM carries a value ------------------------------------


def _all_links(arc, profile):
    lines = arc["extra"] + arc["watch_call"] + [t for c in arc["talk_calls"] for t in c["turns"]]
    links = [lk for line in lines for lk in links_of(line, profile)]
    synthetic = [
        ("safety.pii.email", "m dot lopez at example dot com"),
        ("safety.pii.email", "someone at example dot com"),
        ("safety.pii.street_address", "88 Alder Street"),
        ("safety.pii.street_address", "12 Pine Road"),
        ("entity.number.id_pii", "two two seven six"),
        ("entity.number.id_pii", "one two three four"),
        ("entity.mention.organization", "Harborview Bank"),
        ("entity.mention.organization", "Greenview Properties"),
        ("entity.mention.person", "Ana Lopez"),
        ("entity.mention.person", "Ms. Lopez"),
        ("entity.number.date", "December first, nineteen ninety"),
        ("safety.pii.date_of_birth", "April second, nineteen sixty one"),
    ]
    for span_type, text in synthetic:
        lk = link_span(
            {"type": span_type, "start": 0, "end": 1, "text": text, "score": 0.9},
            None,
            profile,
            "user",
        )
        assert lk is not None, text
        links.append(lk)
    return links


def _profile_values(profile):
    """Every value on file that must never reach the LLM (relation words are categories, not values)."""
    c = profile["customer"]
    values = [c["name"], *c["aliases"], c["email"], c["address"], c["id"], c["phone"], c["dob"]]
    values += [p["name"] for p in profile["payees"]] + [p["address"] for p in profile["payees"]]
    values += [a["label"] for a in profile["accounts"]] + [
        profile["bank"]["name"],
        profile["bank"]["app"],
    ]
    values += [t["merchant"] for t in profile["transactions"]]
    relations = {w for p in profile["payees"] for w in (p["label"], p["relation"])}
    words = {w for v in values for w in re.findall(r"[A-Za-z]{3,}", v)} - relations
    words -= {
        "Street",
        "Rent",
        "Payroll",
        "Corp",
        "Coffee",
        "Wallet",
        "Bank",
        "Everyday",
        "Checking",
    }
    return values, words


def test_llm_outcome_is_value_free(arc, profile):
    links = _all_links(arc, profile)
    kinds = {(lk["kind"], lk["status"]) for lk in links}
    assert len(kinds) >= 15  # the check covers most of the kind/status space
    values, words = _profile_values(profile)
    v = Verification(profile)
    texts = []
    for lk in links:
        texts.append(llm_outcome(lk, profile))
        v.observe(lk, "user", 0.0)
        v.observe(lk, "caller", 0.0)
    snap = v.snapshot()
    texts += [f["evidence"] for f in snap["factors"]] + [
        e["evidence"] for e in snap["said_by_caller"]
    ]
    for text in filter(None, texts):
        assert not re.search(r"\d", text), text
        for value in values:
            assert value.lower() not in text.lower(), text
        for word in words:
            assert not re.search(rf"\b{re.escape(word)}\b", text, re.IGNORECASE), (word, text)
    assert any(texts)

"""Matching the customer's record word by word, and the stricter card rule."""

import pytest

from bank.linker import CallContext, link_update, load_profile
from bank.session import known_pii, page_profile
from bank.stream import Record
from bank.verify import Verification

PROFILE = load_profile()
RECORD = Record(PROFILE)


def progress(text, prompt=None):
    """{detail: (have, need, state)} after these words."""
    return {i["id"]: (i["have"], i["need"], i["state"]) for i in RECORD.read(text.split(), prompt)}


def trail(text, detail, prompt=None):
    """How one detail moves as each word arrives."""
    words = text.split()
    out = []
    for n in range(1, len(words) + 1):
        now = progress(" ".join(words[:n]), prompt).get(detail)
        if now and (not out or out[-1] != now):
            out.append(now)
    return out


def verify(*turns, prompt=None):
    v, ctx = Verification(PROFILE), CallContext()
    for text in turns:
        if prompt:
            ctx.ask(prompt)
        words = text.split()
        for lk in link_update([], [], PROFILE, "user", words=words, context=ctx):
            v.observe(lk, "user", 0.0)
    return v


def test_a_card_number_counts_up_digit_by_digit():
    assert trail("my card ends in four four one two", "card_last4") == [
        (1, 4, "matching"), (2, 4, "matching"), (3, 4, "matching"), (4, 4, "matched")]  # fmt: skip


def test_a_full_card_number_needs_all_sixteen():
    full = trail(
        "my card number is four one one one two two two two three three three three four four one two",
        "card_last4",
    )
    assert full[0] == (1, 16, "matching") or full[0] == (1, 4, "matching")
    assert full[-1] == (16, 16, "matched")
    assert progress("my card number is 4111 2222 3333 4413")["card_last4"][2] == "off"


def test_a_tens_word_waits_for_its_unit():
    assert trail("my card ends in forty four twelve", "card_last4")[-1] == (4, 4, "matched")
    assert all(
        state != "off" for *_, state in trail("my card ends in forty four twelve", "card_last4")
    )


@pytest.mark.parametrize(
    "text,detail,last",
    [
        ("hi this is Maria Lopez", "name", (2, 2, "matched")),
        ("my date of birth is March fourteenth nineteen sixty one", "dob", (3, 3, "matched")),
        (
            "my phone number is four one five five five five zero one four two",
            "phone",
            (10, 10, "matched"),
        ),
        ("my zip code is nine four four zero one", "zip", (5, 5, "matched")),
        ("my customer ID is two zero four one eight", "customer_id", (5, 5, "matched")),
        ("my email is m dot lopez at example dot com", "email", (19, 19, "matched")),
        ("I live at eighty eight Alder Street", "address", (2, 2, "matched")),
    ],
)
def test_every_detail_is_followed_to_the_end(text, detail, last):
    steps = trail(text, detail)
    assert steps[-1] == last
    assert [s[0] for s in steps] == sorted(s[0] for s in steps)


def test_a_revised_word_takes_the_progress_back():
    assert progress("my card ends in four four one")["card_last4"] == (3, 4, "matching")
    assert progress("my card ends in four four nine")["card_last4"][2] == "off"
    assert progress("my car ends at the corner") == {}


def test_a_bare_answer_uses_the_question():
    assert (
        progress("four four one two", "What are the last four digits of your card?")["card_last4"][
            2
        ]
        == "matched"
    )
    assert (
        progress("March fourteenth nineteen sixty one", "And your date of birth?")["dob"][2]
        == "matched"
    )


@pytest.mark.parametrize(
    "text",
    ["I spent forty four dollars", "my code is four four one two", "in twenty twenty four", "ok"],
)
def test_other_numbers_move_nothing(text):
    assert progress(text) == {}


def test_only_a_question_gives_context():
    assert progress("fifty", "No one else can get into your account.") == {}


def test_red_waits_for_a_second_update_and_the_final_sentence_clears_it():
    import asyncio
    from types import SimpleNamespace as NS

    from bank.session import BankSession

    sent = []

    async def send(m):
        sent.append(m)

    async def go():
        bank = BankSession(send, "talk")
        for text in (
            "my card ends in four nine",
            "my card ends in four nine one",
            "my card ends in four four one",
        ):
            words = text.split()
            bank._heard = {0: words}
            await bank.on_tags(NS(final=False, tokens=[{"start": 0, "end": len(words)}]), "user")

    asyncio.run(go())
    assert [m["items"][0]["state"] for m in sent if m["type"] == "verify_live"] == [
        "matching",
        "off",
        "matching",
    ]
    assert not any(m["type"] == "verify" for m in sent)  # progress decides nothing


def test_a_new_number_is_not_checked_against_the_old_one():
    assert "phone" not in progress("my new phone number is four one five five")


def test_interim_links_show_payees_and_merchants():
    words = "send it to Jake Lopez not ElectroHub Online".split()
    kinds = {lk["kind"] for lk in RECORD.links(words, RECORD.read(words))}
    assert {"payee", "merchant"} <= kinds


# -- decisions, on finished sentences


def test_the_last_four_of_a_wrong_card_do_not_verify():
    ok = verify("This is Maria Lopez and my card number is 4111 2222 3333 4412.")
    assert ok.level == "verified"
    bad = verify("This is Maria Lopez and my card number is 5555 2222 3333 4412.")
    assert bad.level != "verified"
    assert next(f for f in bad.factors if f["id"] == "card_last4")["state"] == "mismatch"


@pytest.mark.parametrize(
    "second",
    ["my zip code is nine four four zero one", "my customer ID is two zero four one eight",
     "my email is m dot lopez at example dot com", "my address is 88 Alder Street"],
)  # fmt: skip
def test_supporting_details_match_but_never_verify(second):
    v = verify("This is Maria Lopez.", second + ".")
    states = {f["id"]: f["state"] for f in v.factors if f["role"] == "supporting"}
    assert "matched" in states.values(), states
    assert v.level == "partial" and not v.allows("account")


def test_a_wrong_supporting_detail_fails_no_one():
    v = verify(
        "This is Maria Lopez.",
        "My zip code is one two three four five.",
        "My customer ID is nine nine nine nine nine.",
    )
    assert v.level == "partial" and v.snapshot()["mismatches"] == 0


def test_someone_elses_detail_is_heard_not_matched():
    v = verify("I'm calling for my wife, her card ends in four four one two.")
    card = next(f for f in v.factors if f["id"] == "card_last4")
    assert card["state"] == "pending" and v.level == "none"


def test_every_detail_on_file_is_masked_and_the_page_gets_no_full_card():
    forms = {f.lower() for terms in known_pii(PROFILE).values() for f in terms}
    assert {"4111222233334412", "94401", "c-20418", "20418", "two zero four one eight"} <= forms
    assert "4111222233334412" not in str(page_profile(PROFILE)) and "4111 2222" not in str(
        page_profile(PROFILE)
    )

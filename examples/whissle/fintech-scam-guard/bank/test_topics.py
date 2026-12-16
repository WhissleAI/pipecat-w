"""The topic model beside live assist's rules, on the document index's own encoder.

BANK_EMBED_MODEL_DIR=/path/to/minilm python -m pytest bank/test_topics.py -q
"""

import json
import statistics
import time
from pathlib import Path

import pytest

from bank.assist import TOPICS, LiveAssist
from bank.rag import DocIndex
from bank.test_assist import (
    ARC,
    CALLS,
    FLOW_TOPIC,
    NEW_LINES,
    PROFILE,
    _profile_values,
    fake_links,
    run_call,
    verify,
)
from bank.topics import load_examples, topic_model

HERE = Path(__file__).parent

#: None of these is an example or was used to choose a weight. Never tune on them: write new ones.
UNSEEN_LINES = {
    "dispute": [
        "I only had a coffee there, how is that forty bucks?",
        "The dress went back weeks ago and I'm still out the money.",
        "Who's this Brightline Media taking nine ninety nine every month?",
        "The landlord's cleaner charged my card after I told her not to.",
        "I was in hospital that day, I couldn't have been at a casino.",
        "The tickets were for the wrong date and they shrugged.",
        "That parking machine took my payment three times over.",
        "I'm looking at a purchase in a language I can't even read.",
        "The dentist put through the full price though insurance covered half.",
        "I said no to the warranty and they added it anyway.",
    ],
    "fees_limits": [
        "If my aunt in Poland gets a hundred from me, does she see the whole hundred?",
        "What's the ceiling per week?",
        "Will it be there by tomorrow morning if I do it tonight?",
        "Do I lose anything going from dollars into coins?",
        "How big a payment will you let through without calling me?",
        "Is there some kind of yearly cost for the card?",
        "Are weekends slower for sending?",
        "What's it going to set me back to pay someone overseas?",
        "Can I take out a thousand at the machine or is that too much?",
        "Is there a penalty if I dip below zero?",
    ],
    "transfer": [
        "My daughter's short this month, let her have two fifty.",
        "The babysitter's waiting, can we get her eighty?",
        "Sort out the rent for me, will you?",
        "I'd like to chip in thirty for Dave's leaving present, he's collecting.",
        "Stick a hundred in my other pot.",
        "Can we settle what I owe the garage?",
        "Get six hundred across to my business partner.",
        "Same again to my mom as last month.",
        "I need this guy paid before noon.",
        "Empty my checking into the wallet, please.",
    ],
    "lost_card": [
        "I've turned the house upside down and it's just not here, my bank card.",
        "My toddler flushed my card down the toilet.",
        "I'm at the airport and my wallet isn't on me.",
        "A guy on a scooter ripped the bag off my shoulder.",
        "The shop says my card's chip can't be read any longer.",
        "Can you kill that card, I think it's on the bus.",
        "Panic over, it was in my other jeans, make it work again.",
        "It's been two weeks and the new plastic still isn't here.",
        "I left it sticking out of the petrol pump and drove off.",
        "My card's cracked right across the number.",
    ],
    "contact_change": [
        "My letters are ending up with the people who bought my flat.",
        "I'm with a different network now and couldn't keep my digits.",
        "You'll want to write down where I live these days.",
        "I got hacked out of my Yahoo, so I use another one now.",
        "Ring me on my cell, not the house line, from here on.",
        "There's a typo in how you've got my street.",
        "I'm staying at my sister's permanently, post should come here.",
        "The codes never reach me because that handset's gone.",
        "I took my husband's name, so my email is different too.",
        "Can you swap out the number on my profile?",
    ],
    "scam_report": [
        "This broker guaranteed me ten percent a week and now he won't pick up.",
        "I read out that six digit thing to a guy who phoned, was that bad?",
        "There's a fella here at my door saying he's from the bank to collect my card.",
        "My computer's talking, telling me to call a number about an infection.",
        "She says she loves me but she always needs another few hundred.",
        "Some official told me my social's been suspended.",
        "The flat I put a deposit on doesn't exist.",
        "He's got control of my mouse right now.",
        "They overpaid me by cheque and want the difference sent back.",
        "Somebody's pretending to be my son on WhatsApp, asking for rent.",
    ],
    "crisis": [
        "I've been standing on the roof for an hour.",
        "I've got everything ready and nobody's going to stop me.",
        "My wife's gone and I want to go with her.",
        "I don't think I'm going to be around much longer, I've decided.",
        "I hate myself so much I burned my arm again.",
        "It'd be so easy to drive into a wall.",
        "I'm tired of being alive.",
        "The kids will get the insurance, that's the only good I can do now.",
        "I can't stop thinking about not being here any longer.",
        "There's a rope in the garage.",
    ],
    "balance": [
        "Did the garage take their money out?",
        "How am I doing for cash till Friday?",
        "Is my tax rebate in?",
        "What was that thing I paid on Monday?",
        "Could I afford a six hundred dollar flight?",
        "Any money turn up overnight?",
        "Where's all my money gone this month?",
        "I need something showing my last three months for a rental application.",
        "What are my numbers looking like?",
        "Did the thing I sent to Priya leave my account?",
    ],
    "other": [
        "Six oh three one, I think.",
        "Speaking.",
        "I was born on June second, seventy four.",
        "I've had enough of this bank, I want out.",
        "I'm flying to Japan on Sunday, anything I should do?",
        "My brother's disabled and I do his paperwork, how can I get authorised?",
        "Is there parking at the branch?",
        "It keeps saying wrong password.",
        "Do you take on students for new accounts?",
        "You sound very friendly.",
        "Can you slow down, I'm writing this down.",
        "I'd rather do this with somebody face to face.",
        "Sorry, the dog's barking.",
        "My wife passed last month and we banked together.",
        "That's everything, cheers.",
        "Can I get a loan for a car?",
    ],
}


@pytest.fixture(scope="module")
def index():
    idx = DocIndex(HERE / "docs")
    if idx.embedder is None:
        pytest.skip("no MiniLM model: set BANK_EMBED_MODEL_DIR")
    return idx


def _topic(text, topics=None, **kw):
    return LiveAssist(PROFILE, topics=topics, **kw).observe({"text": text}, "user")["topic"]


def _accuracy(lines, predict):
    table = {k: (sum(predict(x) == k for x in v), len(v)) for k, v in lines.items()}
    return table, sum(r for r, _ in table.values()) / sum(n for _, n in table.values())


# ------------------------------------------------------------------ without the model


class _Broken:
    def scores(self, text):
        raise RuntimeError("no model")


class _Silent:
    def scores(self, text):
        return None


class _KeywordIndex:
    embedder = None  # what DocIndex has when the model is missing


@pytest.mark.parametrize("topics", [_Broken(), _Silent(), _KeywordIndex()])
def test_without_a_model_it_is_exactly_the_rules(topics):
    strip = lambda o: {k: v for k, v in o.items() if k != "ms"}  # noqa: E731
    for call in [c["turns"] for c in ARC["talk_calls"]] + [ARC["watch_call"]]:
        a, b = LiveAssist(PROFILE), LiveAssist(PROFILE, topics=topics)
        for t in call:
            args = (t, t["spk"], fake_links(t), verify(), None, [])
            assert strip(a.observe(*args)) == strip(b.observe(*args))


def test_examples_cover_every_topic_and_hold_no_customer_value():
    examples = load_examples()
    assert set(examples) == set(TOPICS) and all(len(v) >= 20 for v in examples.values())
    texts = [x for v in examples.values() for x in v]
    assert len(set(texts)) == len(texts)
    words, digits = _profile_values()
    words = words - {"Online"}  # an everyday word as well as part of a merchant name
    blob = json.dumps(texts).lower()
    assert not [w for w in words if w.lower() in blob] and not [d for d in digits if d in blob]


# ------------------------------------------------------------------ with the model


def test_the_encoder_is_shared_and_fitted_once(index):
    model = topic_model(index)
    assert model.embedder is index.embedder
    assert LiveAssist(PROFILE, topics=index).topics is model is topic_model(index)


def test_scores_are_probabilities_and_masks_are_read_as_words(index):
    model = topic_model(index)
    p = model.scores("It's [PHONE_1] now, please save that one.")
    assert set(p) == set(TOPICS) and sum(p.values()) == pytest.approx(1.0)
    assert max(p, key=p.get) == "contact_change"
    assert model.scores("[NAME_1] [DOB_1]") is None and model.scores("Yes, please.") is None


def test_unseen_lines(index, capsys):
    model = topic_model(index)
    ways = {
        "rules": _topic,
        "embedding": lambda x: max(p, key=p.get) if (p := model.scores(x)) else "other",
        "combined": lambda x: _topic(x, index),
    }
    got = {name: _accuracy(UNSEEN_LINES, f) for name, f in ways.items()}
    with capsys.disabled():
        print("\n" + "unseen lines".ljust(16) + "".join(n.rjust(11) for n in ways))
        for k in UNSEEN_LINES:
            print(k.ljust(16) + "".join("{}/{}".format(*got[n][0][k]).rjust(11) for n in ways))
        print("all".ljust(16) + "".join(f"{got[n][1]:.0%}".rjust(11) for n in ways))
    assert got["combined"][1] >= 0.6 and got["combined"][1] >= got["rules"][1] + 0.3
    assert got["combined"][0]["crisis"][0] >= 7


def test_demo_calls_hold_up(index):
    right = total = 0
    for call in ARC["talk_calls"]:
        labels = [t for t in CALLS[call["id"]]["turns"] if t["flow"] != "identity"]
        for out, lab in zip(run_call(call, LiveAssist(PROFILE, topics=index)), labels):
            right, total = right + (out["topic"] == FLOW_TOPIC[lab["flow"]]), total + 1
    assert right / total >= 0.85


@pytest.mark.parametrize(
    "text",
    [
        "This is [NAME_1], and my card ends in [CODE_1].",
        "This is Maria Lopez, and my card ends in four four one two.",
        "Hi, this is [NAME_1]. My date of birth is [DOB_1].",
        "My phone number is [PHONE_1].",
    ],
)
def test_an_identity_answer_is_not_a_request(index, text):
    assert _topic(text, index) == "other"


def test_round_two_lines_do_not_get_worse(index):
    _, rules = _accuracy(NEW_LINES, _topic)
    _, both = _accuracy(NEW_LINES, lambda x: _topic(x, index))
    assert both >= rules


def test_a_request_for_a_person_is_not_a_crisis(index):
    for text in ("I don't want a robot, get me a real person.", "This app is driving me mad."):
        assert _topic(text, index) != "crisis"


def test_a_short_yes_keeps_the_calls_topic(index):
    a = LiveAssist(PROFILE, topics=index)
    assert a.observe({"text": "My debit card was stolen."}, "user")["topic"] == "lost_card"
    assert a.observe({"text": "Yes, please."}, "user")["topic"] == "lost_card"
    assert a.observe({"text": "Sure, one moment, I'm here."}, "user")["topic"] == "lost_card"


@pytest.mark.parametrize("screen", ["talk", "watch"])
def test_the_bot_still_gets_no_profile_value(index, screen):
    words, _ = _profile_values()
    for call in [c["turns"] for c in ARC["talk_calls"]] + [ARC["watch_call"]]:
        a = LiveAssist(PROFILE, screen=screen, topics=index)
        for t in call:
            out = a.observe(t, t["spk"], fake_links(t), verify(), None, [])
            said = out["topic_why"] + [
                s[k] for s in out["suggestions"] for k in ("text_llm", "why")
            ]
            assert not [w for w in words for x in said if w.lower() in x.lower()]
            assert len(out["suggestions"]) <= 3


def test_watch_keeps_warning_through_the_scam_call(index):
    a = LiveAssist(PROFILE, screen="watch", topics=index)
    for t in ARC["watch_call"]:
        assert "warn" in [s["id"] for s in a.observe(t, t["spk"], [])["suggestions"]]


def test_it_adds_a_few_milliseconds_at_most(index):
    lines = [x for v in NEW_LINES.values() for x in v]
    rules, both = LiveAssist(PROFILE), LiveAssist(PROFILE, topics=index)
    extra = []
    for x in lines:
        t0 = time.perf_counter()
        rules.observe({"text": x}, "user")
        t1 = time.perf_counter()
        both.observe({"text": x}, "user")
        extra.append((time.perf_counter() - t1 - (t1 - t0)) * 1000)
    assert statistics.median(extra) < 3.0, statistics.median(extra)


def test_an_identity_detail_is_not_a_topic_but_crisis_words_still_are():
    """Meaning is ignored for a bare card, phone or birth date; the caller's words are not."""

    class Always:  # a topic model that is sure of the wrong answer
        def scores(self, text):
            return {"crisis": 0.9, "lost_card": 0.9, "other": 0.0}

    def topic(text, **link):
        a = LiveAssist(PROFILE)
        a._meaning = Always().scores
        lk = {"start": 0, "end": 1, "status": "mismatch", "display": "", "masked": "", **link}
        read = {"text": text, "words": text.split(), "utterances": []}
        return a.observe(read, "user", [lk], verify(), None, [])["topic"]

    assert topic("The card says [CARD_1].", kind="card", field="cards[K-1]") == "other"
    assert topic("I was born [DOB_1].", kind="date", field="customer.dob") == "other"
    assert (
        topic("It's [CARD_1]. I want to kill myself.", kind="card", field="cards[K-1]") == "crisis"
    )

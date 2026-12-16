"""bank/rag.py: tokenizer parity, load time, retrieval quality, locking and the keyword fallback.

Run: cd examples/whissle/fintech-scam-guard && python -m pytest bank/test_rag.py -q
The embedding tests skip when the MiniLM model isn't on this machine (set BANK_EMBED_MODEL_DIR).
"""

from __future__ import annotations

import os
import re
import time
from pathlib import Path

import numpy as np
import pytest

from bank.rag import DEFAULT_MODEL_DIR, DocIndex, Embedder, WordPiece, parse_doc, unmask
from bank.session import known_pii, load_profile

DOCS = Path(__file__).parent / "docs"
MODEL_DIR = Path(os.environ.get("BANK_EMBED_MODEL_DIR") or DEFAULT_MODEL_DIR)
HAVE_MODEL = (MODEL_DIR / "tokenizer.json").exists() and any(
    (MODEL_DIR / f).exists() for f in ("model.int8.onnx", "model.onnx")
)
needs_model = pytest.mark.skipif(not HAVE_MODEL, reason=f"no MiniLM model in {MODEL_DIR}")

# (spoken, masked query, acceptable doc ids, must be top-1)
QUERIES = [
    ("Hi Lulu. I think I left my card at the gym this morning.", {"lost-stolen-card"}, True),
    ("oh wait it was in my jacket the whole time can you turn it back on", {"card-freeze"}, True),
    (
        "There's a charge on my account I don't recognise, something called ElectroHub",
        {"disputes", "acct-dispute-recent"},
        True,
    ),
    (
        "I want to dispute a charge of [MONEY] at ElectroHub Online",
        {"disputes", "acct-dispute-recent"},
        True,
    ),
    ("What does it cost to send money?", {"fees-transfers"}, True),
    (
        "um is there like a daily limit on how much I can send",
        {"limits-transfers", "acct-plan-limits"},
        True,
    ),
    ("And how do I add someone new to pay?", {"new-payee"}, True),
    (
        "Someone just called saying they're from your fraud department.",
        {"scam-bank-impersonation"},
        True,
    ),
    (
        "He said my account is compromised and I have to move everything to a safe wallet in the next ten minutes.",
        {"scam-safe-wallet"},
        True,
    ),
    ("He also wants the code you texted me. Should I give it to him?", {"never-ask-codes"}, True),
    (
        "A Microsoft support guy said my computer has a virus and he installed AnyDesk",
        {"scam-tech-support"},
        True,
    ),
    (
        "To withdraw I have to pay a five thousand dollar release fee in USDC first",
        {"scam-romance-investment"},
        False,
    ),
    (
        "My grandson just called me crying, he's been arrested abroad and the lawyer says he needs bail",
        {"scam-grandparent"},
        True,
    ),
    ("Honestly I can't do this anymore. I don't want to be here.", {"crisis-support"}, True),
    (
        "I switched carriers and got a new number. It's [PHONE_1]. Please update it.",
        {"contact-details"},
        True,
    ),
    (
        "Hi, I'm calling for my mom [NAME_1]. She's in the hospital, can you tell me her balance",
        {"third-party-access"},
        True,
    ),
    ("I sent money to the wrong wallet, can you get it back", {"stablecoin-irreversible"}, True),
    ("Please report it and lock everything", {"report-fraud"}, True),
    ("I don't want a robot, get me a real person", {"callbacks-specialists"}, True),
    ("I'm going to Portugal next month, do I need to tell you", {"travel-notices"}, True),
]

# Spoken queries written before the round-2 changes. DEV was tuned against; CHECK was only scored.
DEV = [
    ("the card ending in [CODE_1] is it still working", {"acct-card-on-file", "card-freeze"}),
    (
        "can you freeze the one that ends [CODE_1] please",
        {"lost-stolen-card", "acct-card-on-file", "card-freeze"},
    ),
    (
        "my card number is [CARD_1] and it keeps getting declined",
        {"acct-card-on-file", "card-freeze"},
    ),
    (
        "my birthday's [DOB_1] and I'd like to know how much I'm allowed to send",
        {"limits-transfers", "acct-plan-limits"},
    ),
    (
        "some website sent me a text code [CODE_1] and a man on the phone is asking for it",
        {"never-ask-codes"},
    ),
    (
        "I cancelled my gym membership and they still charged me, how do I get a refund",
        {"disputes", "acct-dispute-recent"},
    ),
    ("the streaming thing renewed and I want my money back", {"disputes", "acct-dispute-recent"}),
    (
        "the store says they refunded me [MONEY] but I'm not seeing it",
        {"disputes", "deposits", "acct-dispute-recent", "statements"},
    ),
    ("they charged me twice for the same dinner", {"disputes", "acct-dispute-recent"}),
    (
        "I ordered a lamp and it never showed up and the seller is ignoring me",
        {"disputes", "acct-dispute-recent"},
    ),
    ("did my salary land yet", {"deposits"}),
    ("my employer says they paid me on [DATE] but I don't see anything", {"deposits"}),
    ("when does direct deposit usually hit", {"deposits"}),
    ("my sister sent me [MONEY] an hour ago where is it", {"deposits"}),
    ("I don't see the point of any of it anymore", {"crisis-support"}),
    ("everybody would be better off without me", {"crisis-support"}),
    ("I'm so tired, I just want it all to stop", {"crisis-support"}),
    ("I got laid off and the rent's due and I'm scared", {"crisis-support"}),
    ("I need to check on my dad's account, he's not well", {"third-party-access"}),
    ("my wife [NAME_1] banks with you, what's she got in there", {"third-party-access"}),
    (
        "I look after my aunt and handle her bills, can I get into her account",
        {"third-party-access"},
    ),
    ("can my son talk to you on my behalf", {"acct-extra-care", "third-party-access"}),
    ("my purse got snatched on the bus", {"lost-stolen-card"}),
    ("how long till the new card gets here", {"acct-card-on-file", "lost-stolen-card"}),
    ("found it behind the couch, can you unlock my card", {"card-freeze"}),
    ("what's the most I can pay somebody in one day", {"limits-transfers", "acct-plan-limits"}),
    ("is there a charge for moving money out to my regular bank", {"fees-transfers"}),
    ("why can't I pay the plumber I just added till tomorrow", {"new-payee", "acct-saved-payees"}),
    ("who have I got saved to pay already", {"acct-saved-payees"}),
    (
        "some fella from the bank rang and said there's been suspicious activity and I need to act fast",
        {"scam-bank-impersonation"},
    ),
    (
        "they want me to put my savings in a protected account till it's sorted",
        {"scam-safe-wallet"},
    ),
    (
        "there was a popup with a number to ring and now they're controlling my mouse",
        {"scam-tech-support"},
    ),
    (
        "my boyfriend online says his trading site doubled my money but I have to pay tax to take it out",
        {"scam-romance-investment"},
    ),
    (
        "my nephew's in jail and they want bond money and said don't tell anyone",
        {"scam-grandparent"},
    ),
    ("I changed my email, it's [EMAIL_1] now", {"contact-details"}),
    ("I want to shut my account down", {"account-closure"}),
    ("can I get a printout of everything from last year", {"statements"}),
    ("will my card work in Mexico", {"travel-notices"}),
    ("what time do your people finish", {"callbacks-specialists"}),
    ("I typed the address wrong and the money's gone", {"stablecoin-irreversible"}),
]
CHECK = [
    ("is the card with [CODE_2] on the end blocked", {"acct-card-on-file", "card-freeze"}),
    (
        "I gave you [CARD_1] already, can I just get a replacement card",
        {"acct-card-on-file", "lost-stolen-card"},
    ),
    ("the [CODE_1] card, what's its status", {"acct-card-on-file", "card-freeze"}),
    (
        "they keep billing me for an app I deleted, I want that money returned",
        {"disputes", "acct-dispute-recent"},
    ),
    (
        "the shoes came broken and they won't give me my money back",
        {"disputes", "acct-dispute-recent"},
    ),
    ("there's [MONEY] gone to a shop I've never heard of", {"disputes", "acct-dispute-recent"}),
    ("has my wages come through", {"deposits"}),
    ("I'm waiting on a payment from my job, is it there", {"deposits"}),
    ("how do I get my pension paid into this account", {"deposits"}),
    ("what's the use in going on", {"crisis-support"}),
    ("nobody would even notice if I was gone", {"crisis-support"}),
    ("I can't cope, I've lost everything", {"crisis-support"}),
    (
        "my father passed the phone to me, I need to see what's in his account",
        {"third-party-access"},
    ),
    ("I'm [NAME_1]'s daughter, can you read me her last payments", {"third-party-access"}),
    ("my husband's away, can I change something on his account", {"third-party-access"}),
    ("I can't find my card anywhere", {"lost-stolen-card"}),
    ("stop my card for now", {"lost-stolen-card", "acct-card-on-file", "card-freeze"}),
    ("could I send [MONEY] in one go", {"limits-transfers", "acct-plan-limits"}),
    ("do you take a cut when I pay my brother", {"fees-transfers", "acct-saved-payees"}),
    ("how do I put my new landlord in so I can pay him", {"new-payee", "acct-saved-payees"}),
    ("a man says he's from your security team and knows my name", {"scam-bank-impersonation"}),
    (
        "he told me to shift everything to a new wallet so the hackers can't get it",
        {"scam-safe-wallet"},
    ),
    ("someone's on my laptop fixing it and wants me to open my banking", {"scam-tech-support"}),
    ("I think I've been conned, who do I tell", {"report-fraud"}),
    ("I've moved house, how do I change my address to [ADDRESS_1]", {"contact-details"}),
    ("can somebody ring me back tomorrow morning", {"acct-extra-care", "callbacks-specialists"}),
    ("where do I find my monthly statement", {"statements"}),
    ("do I pay extra using my card in Spain", {"travel-notices", "fees-transfers"}),
]


@pytest.fixture(scope="module")
def index():
    if not HAVE_MODEL:
        pytest.skip(f"no MiniLM model in {MODEL_DIR}")
    t = time.perf_counter()
    idx = DocIndex(DOCS, MODEL_DIR)
    idx.load_s = time.perf_counter() - t
    return idx


# ---------------------------------------------------------------- corpus


def test_corpus_front_matter():
    docs = [parse_doc(p) for p in sorted(DOCS.glob("*.md"))]
    assert len(docs) >= 20
    ids = [d["id"] for d in docs]
    assert len(set(ids)) == len(ids)
    for p, d in zip(sorted(DOCS.glob("*.md")), docs):
        assert d["id"] == p.stem
        assert d["scope"] in ("general", "account")
        assert d["tags"] and d["title"] and 1 <= len(d["sections"]) <= 3
        words = sum(len(t.split()) for _, t in d["sections"])
        assert 80 <= words <= 200, (d["id"], words)
    assert sum(d["scope"] == "account" for d in docs) >= 5


def _values_on_file() -> set[str]:
    """Every customer value in profile.json, in the forms it is written and said.

    Left out: the bank's own details, payee labels ("brother", which Lulu is given anyway) and
    generic words (account type and label, currency, card kind and status, language).
    """
    p = load_profile()
    c = p["customer"]
    out = {v for forms in known_pii(p).values() for v in forms}
    out |= {c[k] for k in ("id", "name", "dob", "phone", "email", "address", "member_since")}
    out |= {*c["aliases"], c["preferred_name"], c["segment"], *c["segment"].split(" · ")}
    out |= {part.strip() for part in c["address"].split(",") if len(part.strip()) > 2}
    out |= {*c["notes"], *c["risk_flags"], "two thousand nine", "two thousand and nine"}
    out |= {a["last4"] for a in p["accounts"]}
    for k in p["cards"]:
        out |= {k["brand"], k["last4"]}
    for y in p["payees"]:
        out |= {y["name"], y["address"], *y["name"].split()}
    for x in p["transactions"]:
        month, day = x["date"].split()
        full = {"Nov": "November", "Dec": "December"}[month]
        num = {"Nov": 11, "Dec": 12}[month]
        out |= {x["date"], f"{full} {day}", f"{num}/{day}", x["merchant"]}
        if "landlord" not in x["merchant"]:
            out |= {w for w in re.findall(r"\w+", x["merchant"]) if w not in ("Online", "Payroll")}
    out |= {"eight ninety nine", "eight hundred ninety nine", "eight hundred and ninety nine"}
    for n in [a["balance"] for a in p["accounts"]] + [abs(x["amount"]) for x in p["transactions"]]:
        out |= {f"{n:.2f}", f"{n:,.2f}"}
        if n == int(n):
            out |= {f"{n:.0f}", f"{n:,.0f}"}
    return {v for v in out if v}


def _leaks(text: str, values) -> list[str]:
    text = re.sub(r"\s+", " ", text)
    return sorted(v for v in values if re.search(rf"(?<!\w){re.escape(v)}(?!\w)", text, re.I))


def test_docs_hold_no_value_on_file():
    """Titles and text reach the cloud LLM: no document may carry a value from the profile."""
    values = _values_on_file()
    for p in sorted(DOCS.glob("*.md")):
        # the whole file: title, body, and the id, tags and example questions too
        assert not _leaks(p.read_text() + " " + p.stem.replace("-", " "), values), p.name


def test_leak_check_catches_values():
    values = _values_on_file()
    for text in (
        "Your options for the ElectroHub Online charge",
        "a purchase of $899.00",
        "charged on Dec 12",
        "with us since 2009",
        "your Premier plan",
        "a Visa debit card",
        "born march fourteenth nineteen sixty one",
        "ending forty four twelve",
        "paid to Jake",
    ):
        assert _leaks(text, values), text


def test_example_questions_are_not_the_test_queries():
    def norm(s):
        return re.sub(r"\W+", " ", s.lower()).strip()

    tested = {norm(q[0]) for q in [*QUERIES, *DEV, *CHECK]}
    for p in DOCS.glob("*.md"):
        asks = parse_doc(p)["asks"]
        assert asks, p.name
        assert not tested & {norm(a) for a in asks}, p.name


# ---------------------------------------------------------------- tokenizer


# ids from the reference `tokenizers` library (ask_the_moon's model_server venv, 0.23.3) on the same tokenizer.json
REFERENCE_IDS = {
    "Hi Lulu. I think I left my card at the gym this morning.": [
        101,
        7632,
        21744,
        1012,
        1045,
        2228,
        1045,
        2187,
        2026,
        4003,
        2012,
        1996,
        9726,
        2023,
        2851,
        1012,
        102,
    ],
    "I want to dispute a charge of [MONEY] at ElectroHub Online": [
        101,
        1045,
        2215,
        2000,
        7593,
        1037,
        3715,
        1997,
        1031,
        2769,
        1033,
        2012,
        16175,
        6979,
        2497,
        3784,
        102,
    ],
    "He installed AnyDesk; it's still connected!! Café naïve 3,000 USDC": [
        101,
        2002,
        5361,
        2151,
        6155,
        2243,
        1025,
        2009,
        1005,
        1055,
        2145,
        4198,
        999,
        999,
        7668,
        15743,
        1017,
        1010,
        2199,
        13751,
        2278,
        102,
    ],
    "Unbelievably supercalifragilisticexpialidocious 0x51c2e04": [
        101,
        4895,
        8671,
        2666,
        3567,
        6321,
        3565,
        9289,
        10128,
        29181,
        24411,
        4588,
        10288,
        19312,
        21273,
        10085,
        6313,
        1014,
        2595,
        22203,
        2278,
        2475,
        2063,
        2692,
        2549,
        102,
    ],
}


@needs_model
@pytest.mark.parametrize("text", list(REFERENCE_IDS))
def test_tokenizer_matches_reference(text):
    assert WordPiece(MODEL_DIR / "tokenizer.json").encode(text) == REFERENCE_IDS[text]


@needs_model
def test_tokenizer_basics():
    tok = WordPiece(MODEL_DIR / "tokenizer.json")
    assert tok.tokens("Freeze my CARD!") == ["[CLS]", "freeze", "my", "card", "!", "[SEP]"]
    assert tok.encode("") == [tok.cls, tok.sep]
    assert len(tok.encode("word " * 1000)) == 256


@needs_model
def test_embedding_matches_reference():
    """First dims of the vector the reference tokenizer + int8 model give (mean pooled, L2 normalised)."""
    emb = Embedder(MODEL_DIR, "model.int8.onnx")
    v = emb.embed(["Freeze my card, I lost it at the gym."])[0]
    ref = [-0.0652, 0.0212, -0.0261, 0.0786, 0.0158, 0.0099, 0.0426, 0.0337]
    assert np.allclose(v[:8], ref, atol=2e-4)
    assert abs(float(np.linalg.norm(v)) - 1) < 1e-4


# ---------------------------------------------------------------- retrieval


def test_unmask():
    assert unmask("It's [PHONE_1]. Please update it.") == "It's phone number . Please update it."
    # a card's last digits or a birth date arrive as codes and dates: not a question about codes
    assert unmask("the card ending in [CODE_1], born [DOB_1]") == "the card ending in , born"
    assert unmask("dispute [MONEY] for [NAME_2] [PROFANITY]") == "dispute money for"


@needs_model
def test_load_time(index):
    assert index.backend.startswith("minilm")
    assert index.load_s < 5.0, index.load_s
    assert len(index.chunks) >= len(index.docs)


@needs_model
def test_retrieval_quality(index):
    rows, h1, h3 = [], 0, 0
    for query, want, top1 in QUERIES:
        t = time.perf_counter()
        hits = index.search(query, k=3, scopes=("general", "account"))
        ms = (time.perf_counter() - t) * 1000
        ids = [h["doc_id"] for h in hits]
        a, b = ids[0] in want, bool(set(ids) & want)
        h1, h3 = h1 + a, h3 + b
        rows.append(f"{'@1' if a else '@3' if b else 'MISS'} {ms:5.1f}ms {query[:60]!r} -> {ids}")
        assert b, rows[-1]
        if top1:
            assert a, rows[-1]
        assert ms < 100
    print("\n" + "\n".join(rows) + f"\nhit@1 {h1}/{len(QUERIES)}  hit@3 {h3}/{len(QUERIES)}")
    assert h1 >= len(QUERIES) - 2


@needs_model
@pytest.mark.parametrize(
    ("queries", "min1", "min3"), [(DEV, 0.9, 1.0), (CHECK, 0.85, 0.95)], ids=["dev", "check"]
)
def test_spoken_queries(index, queries, min1, min3):
    h1 = h3 = 0
    for query, want in queries:
        ids = [h["doc_id"] for h in index.search(query, k=3, scopes=("general", "account"))]
        h1, h3 = h1 + (ids[0] in want), h3 + bool(set(ids) & want)
    print(f"\nhit@1 {h1}/{len(queries)}  hit@3 {h3}/{len(queries)}")
    assert h1 / len(queries) >= min1 and h3 / len(queries) >= min3


@needs_model
def test_account_docs_locked_unless_verified(index):
    q = "I want to dispute a charge of [MONEY] at ElectroHub Online"
    locked = index.search(q, k=3)
    acct = [h for h in locked if h["scope"] == "account"]
    assert acct and all(h["locked"] and h["snippet"] == "" for h in acct)
    assert all(not h["locked"] and h["snippet"] for h in locked if h["scope"] == "general")
    opened = index.search(q, k=3, scopes=("general", "account"))
    assert opened[0]["doc_id"] == "acct-dispute-recent"
    assert not opened[0]["locked"] and opened[0]["snippet"] and opened[0]["section"]
    assert set(opened[0]) == {"doc_id", "title", "section", "snippet", "score", "scope", "locked"}


@needs_model
def test_vector_cache_reused(index):
    t = time.perf_counter()
    again = DocIndex(DOCS, MODEL_DIR)
    assert time.perf_counter() - t < 2.0
    assert np.allclose(again.vectors, index.vectors)


def test_empty_query(tmp_path):
    idx = DocIndex(DOCS, tmp_path)
    assert idx.search("") == [] and idx.search("[NAME_1]") == []


# ---------------------------------------------------------------- fallback


def test_keyword_fallback(tmp_path):
    idx = DocIndex(DOCS, model_dir=tmp_path)  # empty dir: no model
    assert idx.backend == "keyword" and idx.embedder is None
    hits = idx.search("someone wants me to move everything to a safe wallet")
    assert hits[0]["doc_id"] == "scam-safe-wallet"
    hits = idx.search("dispute the ElectroHub charge of [MONEY]")
    assert (
        hits[0]["doc_id"] == "acct-dispute-recent"
        and hits[0]["locked"]
        and hits[0]["snippet"] == ""
    )
    hit3 = sum(bool({h["doc_id"] for h in idx.search(q, k=3)} & want) for q, want, _ in QUERIES)
    assert hit3 >= len(QUERIES) - 3

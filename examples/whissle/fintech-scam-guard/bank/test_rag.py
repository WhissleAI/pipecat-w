"""bank/rag.py: tokenizer parity, load time, retrieval quality, locking and the keyword fallback.

Run: cd examples/whissle/fintech-scam-guard && python -m pytest bank/test_rag.py -q
The embedding tests skip when the MiniLM model isn't on this machine (set BANK_EMBED_MODEL_DIR).
"""

from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np
import pytest

from bank.rag import DEFAULT_MODEL_DIR, DocIndex, Embedder, WordPiece, parse_doc, unmask

DOCS = Path(__file__).parent / "docs"
MODEL_DIR = Path(os.environ.get("BANK_EMBED_MODEL_DIR") or DEFAULT_MODEL_DIR)
HAVE_MODEL = (MODEL_DIR / "tokenizer.json").exists() and any(
    (MODEL_DIR / f).exists() for f in ("model.int8.onnx", "model.onnx")
)
needs_model = pytest.mark.skipif(not HAVE_MODEL, reason=f"no MiniLM model in {MODEL_DIR}")

# (spoken, masked query, acceptable doc ids, must be top-1)
QUERIES = [
    ("Hi Ava. I think I left my card at the gym this morning.", {"lost-stolen-card"}, True),
    ("oh wait it was in my jacket the whole time can you turn it back on", {"card-freeze"}, True),
    (
        "There's a charge on my account I don't recognise, something called ElectroHub",
        {"disputes", "acct-dispute-electrohub"},
        True,
    ),
    (
        "I want to dispute a charge of [MONEY] at QuickPay ElectroHub",
        {"disputes", "acct-dispute-electrohub"},
        True,
    ),
    ("What does it cost to send money?", {"fees-transfers"}, True),
    (
        "um is there like a daily limit on how much I can send",
        {"limits-transfers", "acct-premier-plan"},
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


def test_account_docs_hold_no_raw_pii():
    """Account docs may reach the cloud LLM once unlocked: no name, digits or contact values."""
    for p in DOCS.glob("acct-*.md"):
        text = p.read_text()
        for value in (
            "Maria",
            "Lopez",
            "4412",
            "9031",
            "2276",
            "555-0142",
            "1961",
            "Alder",
            "C-20418",
            "Jake",
            "Ana ",
        ):
            assert value not in text, (p.name, value)


# ---------------------------------------------------------------- tokenizer


# ids from the reference `tokenizers` library (ask_the_moon's model_server venv, 0.23.3) on the same tokenizer.json
REFERENCE_IDS = {
    "Hi Ava. I think I left my card at the gym this morning.": [
        101,
        7632,
        10927,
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
    "I want to dispute a charge of [MONEY] at QuickPay ElectroHub": [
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
        4248,
        4502,
        2100,
        16175,
        6979,
        2497,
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
def test_account_docs_locked_unless_verified(index):
    q = "I want to dispute a charge of [MONEY] at QuickPay ElectroHub"
    locked = index.search(q, k=3)
    acct = [h for h in locked if h["scope"] == "account"]
    assert acct and all(h["locked"] and h["snippet"] == "" for h in acct)
    assert all(not h["locked"] and h["snippet"] for h in locked if h["scope"] == "general")
    opened = index.search(q, k=3, scopes=("general", "account"))
    assert opened[0]["doc_id"] == "acct-dispute-electrohub"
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
        hits[0]["doc_id"] == "acct-dispute-electrohub"
        and hits[0]["locked"]
        and hits[0]["snippet"] == ""
    )
    hit3 = sum(bool({h["doc_id"] for h in idx.search(q, k=3)} & want) for q, want, _ in QUERIES)
    assert hit3 >= len(QUERIES) - 3

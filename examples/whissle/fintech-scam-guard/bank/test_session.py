"""The bank session on the real redacting Arc path: originals come from the vault,
links and verification work on masked text, and nothing for the LLM carries a value."""

import asyncio
import json
import os
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from bank.session import BankSession  # noqa: E402
from pipecat.frames.frames import TranscriptionFrame  # noqa: E402
from pipecat.services.whissle.arc_tagger import (  # noqa: E402
    ArcTaggerProcessor,
    ArcTagsFrame,
    find_arctag_library,
)
from pipecat.tests.utils import run_test  # noqa: E402


def _model_dir():
    home = os.environ.get("ARCTAG_HOME")
    return Path(home) / "model" if home else None


def _available() -> bool:
    try:
        find_arctag_library()
    except FileNotFoundError:
        return False
    m = _model_dir()
    return bool(m and (m / "arctag_meta.json").is_file())


pytestmark = pytest.mark.skipif(not _available(), reason="Arc Tagger library/model not found (set ARCTAG_HOME)")

PROFILE = json.loads((HERE / "profile.json").read_text())
VALUES = ["Maria Lopez", "Lopez", "4412", "1961", "555-0142", "m.lopez@example.com", "Alder"]


async def _run(lines: list[tuple[str, str]], screen: str):
    """Feed final sentences through the redacting Arc, then the bank session."""
    arc = ArcTaggerProcessor(model_dir=_model_dir(), config=Path(os.environ["ARCTAG_HOME"]) / "configs" / "contact_center.json",
                             redact=True, vault=True, known_pii={"name": ["Maria Lopez"], "card": ["4412"]},
                             mask_codes=True, per_word=True)
    frames = [TranscriptionFrame(text=t, user_id="u", timestamp="t") for _, t in lines]
    down, _ = await run_test(arc, frames_to_send=frames)
    tags = [f for f in down if isinstance(f, ArcTagsFrame) and f.final]
    sent = []

    async def send(m):
        sent.append(m)

    bank = BankSession(send, screen, profile=PROFILE, vault=arc.vault)
    await bank.start()
    for (spk, _), f in zip(lines, tags):
        await bank.on_tags(f, spk)
    return bank, sent, tags


def test_the_customer_verifies_through_the_vault_on_masked_text():
    bank, sent, tags = asyncio.run(_run([("user", "Hi, this is Maria Lopez."),
                                   ("user", "My card ends in four four one two."),
                                   ("user", "I want to dispute a charge of eight hundred ninety nine dollars at QuickPay ElectroHub.")],
                                  "talk"))
    assert "Lopez" not in tags[0].text  # Arc masked it; the link came from the vault
    links = [i for m in sent if m["type"] == "entities" for i in m["items"]]
    kinds = {(lk["kind"], lk["status"]) for lk in links}
    assert ("person", "verified") in kinds
    assert ("card", "verified") in kinds
    assert any(lk["kind"] == "merchant" and lk["status"] == "known" for lk in links)
    assert bank.verify.snapshot()["level"] == "verified"
    rag = [m for m in sent if m["type"] == "rag"]
    assert rag and not any(h["locked"] for h in rag[-1]["hits"])  # verified: account docs open
    assert any(m["type"] == "assist" and m["topic"] == "dispute" for m in sent)


def test_a_caller_reciting_marias_details_verifies_no_one():
    bank, sent, _ = asyncio.run(_run([("caller", "Hi, is this Maria Lopez? I'm calling from your bank's fraud department."),
                                ("caller", "We flagged a login on your card ending in four four one two.")], "watch"))
    assert bank.verify.snapshot()["level"] == "none"
    assert bank.verify.snapshot()["said_by_caller"]


def test_nothing_for_the_llm_carries_a_value():
    bank, sent, _ = asyncio.run(_run([("user", "Hi, this is Maria Lopez."),
                                ("user", "My card ends in four four one two."),
                                ("user", "Can you send five hundred dollars to my brother Jake?")], "talk"))
    note = bank.llm_note()
    for v in VALUES + ["Jake"]:
        assert v not in note, v
    for m in sent:
        if m["type"] == "assist":
            for s in m["suggestions"]:
                for v in VALUES:
                    assert v not in s["text_llm"] and v not in s["why"]
        if m["type"] == "rag":
            assert "Lopez" not in m["query_masked"] and "4412" not in m["query_masked"]

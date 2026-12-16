"""The page's copy stays inside its word budgets (see the product-surface-copy skill).

Card descriptions in calls.json and bank_calls.json: 14 words. Any sentence on the page, including the
verdict lines built in the page script: 20 words.
"""

import json
import re
from pathlib import Path

HERE = Path(__file__).parent
PAGE = (HERE / "static" / "index.html").read_text()


def _sentences(text: str) -> list[str]:
    text = re.sub(r"\$\{[^{}]*(\{[^{}]*\}[^{}]*)*\}", "N", text)  # a template slot is one word
    return [s for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]


def _page_texts() -> list[str]:
    html = re.sub(r"<script>.*?</script>|<style>.*?</style>", "", PAGE, flags=re.S)
    texts = [re.sub(r"\s+", " ", t).strip() for t in re.split(r"<[^>]+>", html)]
    script = re.findall(r"<script>(.*?)</script>", PAGE, re.S)[-1]
    literals = [a or b for a, b in re.findall(r'"([^"\n<>]{20,})"|`([^`\n<>]{20,})`', script)]
    return [t for t in texts + literals if len(t.split()) > 3]


def test_card_descriptions_fit_a_card():
    for call in [
        c
        for f in ("calls.json", "bank_calls.json")
        for c in json.loads((HERE / f).read_text())["calls"]
    ]:
        n = len(call["watch"].split())
        assert n <= 14, f"{call['id']}: {n} words: {call['watch']}"


def test_no_sentence_over_20_words():
    long = [
        (len(s.split()), s) for t in _page_texts() for s in _sentences(t) if len(s.split()) > 20
    ]
    assert not long, long


def test_the_page_speaks_as_the_bank():
    """The console is the bank's own: nothing on it is worded as a customer's scam warning."""
    shown = " ".join(_page_texts()).lower()
    assert [
        w for w in ("claims to be the bank", "your wallet", "on this computer") if w in shown
    ] == []

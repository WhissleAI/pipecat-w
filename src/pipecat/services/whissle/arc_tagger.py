#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Whissle Arc Tagger: streaming spans, events and utterance read-outs for transcripts.

Arc Tagger is a small text-only streaming tagger. It reads the words an STT service
writes, or any plain text, and returns, per word, entity / number / PII / toxicity spans
and events, and per utterance intent, dialogue act, safety (scam, PII request, threat,
crisis, ...) and affect read-outs. It runs on the CPU through its C library
(``libarctag``, https://github.com/WhissleAI/arc-tagger-c), loaded here with
``ctypes``: no Python dependencies and a few milliseconds per word.

:class:`ArcTaggerProcessor` goes after the STT service. Interim transcriptions are
tagged as they grow, final ones close the utterance. Every update is pushed downstream
as an :class:`ArcTagsFrame`, and final transcriptions carry the read-out as their
``perception`` (expressive conversation, alpha), so the LLM and other processors can
read it too.

With ``redact=True`` the processor is also a redaction boundary: every transcription,
interim or final, leaves it with the PII and profanity the redaction policy masks
replaced by ``[CARD]``, ``[NAME]``, ``[PROFANITY]``, ..., and its tag frames carry no
raw text of a masked span either. Masking follows the stream word by word: a card
number is masked from its first digit, and a mask that a later word revises is
redrawn on the next transcription.
"""

import asyncio
import ctypes
import json
import os
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from loguru import logger

from pipecat.expressive.perception import (
    PerceptionCapabilities,
    PerceptionSignal,
    PerceptionTerm,
    merge_perception,
)
from pipecat.frames.frames import (
    EndFrame,
    Frame,
    InterimTranscriptionFrame,
    PerceptionFrame,
    PerceptionMetadataFrame,
    StartFrame,
    SystemFrame,
    TranscriptionFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

FP32, INT8 = 0, 1


@dataclass
class ArcTagsFrame(SystemFrame):
    """One Arc Tagger update, pushed after every transcription it reads.

    A system frame, so an interruption doesn't drop it: tags describe what was
    already said.

    Parameters:
        update: The library's poll result: ``n_words``, ``a0``, ``spans`` (drop
            yours with ``end > a0`` and add these), new ``events``,
            ``utterances`` closed since the last update and ``current``, the
            open utterance's running read-out. When the processor redacts, the
            text of masked spans, of events on masked words and of utterances is
            redacted too.
        text: The transcription that was read (redacted when the processor redacts).
        final: Whether the transcription was final (its utterance is closed).
        speaker: The diarized speaker label, when the STT service gave one.
        user_id: The transcription's user id.
        tokens: The transcription's words as tokens, in order: ``text``, the
            stream word range ``start`` / ``end``, and for words in a PII /
            profanity / toxicity span its ``family``, ``tag`` and ``action``
            (``"mask"``: ``text`` is the mask, one token for the whole span;
            ``"mark"``: flagged, the word itself is kept).
        redacted: Whether the text and tokens are redacted.
        word_readouts: With ``per_word=True``, Arc's running read-out after each word
            this update pushed, in order: ``index`` (the word's place in the stream),
            ``word`` (its token text, redacted when redacting) and ``current`` (the
            read-out without its text). Revised interim words appear again.
    """

    update: dict[str, Any]
    text: str = ""
    final: bool = False
    word_readouts: list[dict[str, Any]] = field(default_factory=list)
    speaker: str | None = None
    user_id: str = ""
    tokens: list[dict[str, Any]] = field(default_factory=list)
    redacted: bool = False


class _Options(ctypes.Structure):
    _fields_ = [
        ("size", ctypes.c_size_t),
        ("precision", ctypes.c_int),
        ("threads", ctypes.c_int),
        ("model_file", ctypes.c_char_p),
    ]


def _default_lib_names() -> list[str]:
    if sys.platform == "darwin":
        return ["libarctag.dylib"]
    if sys.platform == "win32":
        return ["arctag.dll"]
    return ["libarctag.so"]


def find_arctag_library(explicit: str | os.PathLike | None = None) -> Path:
    """Find ``libarctag``: the explicit path, ``$ARCTAG_LIB``, or ``$ARCTAG_HOME/build``.

    Raises:
        FileNotFoundError: If no library is found.
    """
    candidates: list[Path] = []
    for value in (explicit, os.environ.get("ARCTAG_LIB")):
        if value:
            candidates.append(Path(value))
    home = os.environ.get("ARCTAG_HOME")
    if home:
        for d in ("build", "build/Release"):
            candidates += [Path(home) / d / n for n in _default_lib_names()]
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(
        "libarctag not found. Build https://github.com/WhissleAI/arc-tagger-c and pass "
        "lib_path=..., or set ARCTAG_LIB (the shared library) or ARCTAG_HOME (the repo)."
    )


def find_arctag_model(model: str | os.PathLike | None = None) -> Path:
    """Find a model's folder, by name or path.

    A name is a model of the ``$ARCTAG_HOME`` checkout: ``"standard"`` is its ``model/``, any other
    its ``models/<name>/``, e.g. ``"banking"``. Without one, ``$ARCTAG_MODEL`` (a name or path) or
    else the standard model is used.

    Raises:
        FileNotFoundError: If the model isn't there.
    """
    choice = str(model or os.environ.get("ARCTAG_MODEL") or "standard")
    folder, home = Path(choice), os.environ.get("ARCTAG_HOME")
    if home and choice.isidentifier() and not (folder / "arctag_meta.json").is_file():
        folder = Path(home) / ("model" if choice == "standard" else f"models/{choice}")
    if (folder / "arctag_meta.json").is_file():
        return folder
    raise FileNotFoundError(
        f"No Arc Tagger model at {folder}. Fetch one in the arc-tagger-c checkout "
        "(scripts/fetch_model.sh, or scripts/fetch_banking.sh with a key) and set ARCTAG_HOME, "
        "or pass the model's folder."
    )


class ArcTaggerLibrary:
    """A thin ``ctypes`` binding of ``include/arctag.h``."""

    def __init__(self, path: str | os.PathLike):
        """Load the shared library.

        Args:
            path: Path of ``libarctag.so`` / ``.dylib`` / ``arctag.dll``.
        """
        if sys.platform == "win32" and hasattr(os, "add_dll_directory"):
            os.add_dll_directory(str(Path(path).parent))
        lib = ctypes.CDLL(str(path))
        vp, cp, sz = ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t
        lib.arctag_options_init.argtypes = [ctypes.POINTER(_Options)]
        lib.arctag_options_init.restype = None
        lib.arctag_create_ex.argtypes = [cp, ctypes.POINTER(_Options), cp, sz]
        lib.arctag_create_ex.restype = vp
        lib.arctag_apply_config.argtypes = [vp, cp]
        lib.arctag_apply_config.restype = ctypes.c_int
        lib.arctag_set_option.argtypes = [vp, cp, cp]
        lib.arctag_set_option.restype = ctypes.c_int
        lib.arctag_tag_text.argtypes = [vp, cp]
        lib.arctag_tag_text.restype = vp
        lib.arctag_push_words.argtypes = [vp, cp]
        lib.arctag_push_words.restype = ctypes.c_int
        lib.arctag_poll.argtypes = [vp]
        lib.arctag_poll.restype = vp
        lib.arctag_reset.argtypes = [vp]
        lib.arctag_reset.restype = None
        lib.arctag_last_error.argtypes = [vp]
        lib.arctag_last_error.restype = cp
        lib.arctag_free_str.argtypes = [vp]
        lib.arctag_free_str.restype = None
        lib.arctag_destroy.argtypes = [vp]
        lib.arctag_destroy.restype = None
        lib.arctag_version.argtypes = []
        lib.arctag_version.restype = cp
        lib.arctag_info.argtypes = [vp]
        lib.arctag_info.restype = vp
        self._lib = lib

    @property
    def version(self) -> str:
        """The library's version string."""
        return self._lib.arctag_version().decode()

    def take_json(self, pointer: int | None) -> Any:
        """Read and free a JSON string the library returned."""
        if not pointer:
            return None
        try:
            return json.loads(ctypes.string_at(pointer).decode("utf-8", "replace"))
        finally:
            self._lib.arctag_free_str(pointer)


class ArcTagger:
    """One Arc Tagger stream (a library handle). Not thread-safe: use one per stream."""

    def __init__(
        self,
        library: ArcTaggerLibrary,
        model_dir: str | os.PathLike,
        *,
        precision: int = INT8,
        threads: int = 1,
        config: dict[str, Any] | str | os.PathLike | None = None,
        options: dict[str, str] | None = None,
    ):
        """Open a handle.

        Args:
            library: The loaded library.
            model_dir: Directory with ``arctag_meta.json``, ``tokenizer.json`` and the graphs.
            precision: ``INT8`` (default) or ``FP32``.
            threads: Compute threads.
            config: A config (dict, JSON string or path of a ``configs/*.json`` file).
            options: Single options, applied after the config, e.g. ``{"domain": "talk"}``.

        Raises:
            RuntimeError: If the model or config can't be loaded.
        """
        self._lib = library
        raw = library._lib
        opts = _Options()
        raw.arctag_options_init(ctypes.byref(opts))
        opts.precision = precision
        opts.threads = threads
        err = ctypes.create_string_buffer(512)
        handle = raw.arctag_create_ex(str(model_dir).encode(), ctypes.byref(opts), err, len(err))
        if not handle:
            raise RuntimeError(f"Arc Tagger failed to load {model_dir}: {err.value.decode()}")
        self._h = handle
        if config is not None:
            if isinstance(config, dict):
                text = json.dumps(
                    {
                        k: v
                        for k, v in config.items()
                        if k not in ("model_dir", "precision", "threads")
                    }
                )
            elif isinstance(config, (str, os.PathLike)) and Path(config).is_file():
                data = json.loads(Path(config).read_text(encoding="utf-8"))
                text = json.dumps(
                    {
                        k: v
                        for k, v in data.items()
                        if k not in ("model_dir", "precision", "threads")
                    }
                )
            else:
                text = str(config)
            if raw.arctag_apply_config(self._h, text.encode()) != 0:
                raise RuntimeError(f"Arc Tagger config rejected: {self._error()}")
        for key, value in (options or {}).items():
            if raw.arctag_set_option(self._h, key.encode(), str(value).encode()) != 0:
                raise RuntimeError(f"Arc Tagger option {key}={value} rejected: {self._error()}")

    def _error(self) -> str:
        e = self._lib._lib.arctag_last_error(self._h)
        return e.decode() if e else "unknown error"

    def tag_text(self, text: str) -> dict[str, Any]:
        """Tag a whole text (``. ? !`` end utterances)."""
        return self._lib.take_json(self._lib._lib.arctag_tag_text(self._h, text.encode()))

    def push(self, words: list[Any], *, start: int | None = None, endpoint: bool = False) -> None:
        """Append words, or replace the words from index ``start`` on; ``endpoint`` closes the utterance."""
        payload: dict[str, Any] = {"words": words}
        if start is not None:
            payload["from"] = start
        if endpoint:
            payload["endpoint"] = True
        if self._lib._lib.arctag_push_words(self._h, json.dumps(payload).encode()) != 0:
            raise RuntimeError(f"Arc Tagger push failed: {self._error()}")

    def poll(self) -> dict[str, Any]:
        """The update since the last poll."""
        return self._lib.take_json(self._lib._lib.arctag_poll(self._h)) or {}

    def info(self) -> dict[str, Any]:
        """The handle's effective settings (``version``, ``profile``, ``redact``, ``thresholds``, ...)."""
        return self._lib.take_json(self._lib._lib.arctag_info(self._h)) or {}

    def reset(self) -> None:
        """Forget the stream."""
        self._lib._lib.arctag_reset(self._h)

    def close(self) -> None:
        """Free the handle."""
        if self._h:
            self._lib._lib.arctag_destroy(self._h)
            self._h = None


#: Redaction categories: the span tag (or tag prefix) each covers and its mask.
REDACTION_CATEGORIES: dict[str, tuple[str, str]] = {
    "phone": ("safety.pii.phone_number", "[PHONE]"),
    "email": ("safety.pii.email", "[EMAIL]"),
    "address": ("safety.pii.street_address", "[ADDRESS]"),
    "card": ("safety.pii.card_account_number", "[CARD]"),
    "gov_id": ("safety.pii.gov_id", "[GOV_ID]"),
    "dob": ("safety.pii.date_of_birth", "[DOB]"),
    "name": ("safety.pii.private_name", "[NAME]"),
    "handle": ("safety.pii.url_handle", "[HANDLE]"),
    "contact": ("safety.pii.public_contact", "[CONTACT]"),
    "code": ("safety.pii.code", "[CODE]"),  # local rule (mask_codes), not the model
    "profanity": ("safety.profanity.", "[PROFANITY]"),
    "toxicity": ("safety.toxicity.", "[TOXIC]"),
}

#: Span families redaction acts on.
REDACTION_FAMILIES = frozenset({"pii", "profanity", "toxicity"})


def span_action(span: dict[str, Any], policy: dict[str, str]) -> tuple[str, str] | None:
    """What a redaction policy does with a span: ``("mask", mask)``, ``("mark", "")`` or ``None``.

    ``policy`` maps categories to ``"mask"`` / ``"off"``, as ``arctag_info`` reports
    it. A PII span of a type no category names is masked as ``[PII]`` whenever any
    PII is masked: redaction fails closed. Spans of the redaction families that
    aren't masked are marked.
    """
    if span.get("family") not in REDACTION_FAMILIES:
        return None
    tag = span.get("type", "")
    for category, (prefix, mask) in REDACTION_CATEGORIES.items():
        if tag == prefix or (prefix.endswith(".") and tag.startswith(prefix)):
            return ("mask", mask) if policy.get(category) == "mask" else ("mark", "")
    if span.get("family") == "pii" and any(
        policy.get(c) == "mask"
        for c, (prefix, _) in REDACTION_CATEGORIES.items()
        if prefix.startswith("safety.pii.")
    ):
        return ("mask", "[PII]")
    return ("mark", "")


_PUNCT = ".,?!;:"

_HOURS = "one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|noon|midnight"
_CLOCK = re.compile(
    rf"^(?:(?:[01]?\d|2[0-3])(?::[0-5]\d)?|{_HOURS})"
    r"(?: (?:o'clock|oh \w+|fifteen|thirty|forty five|[0-5]\d))?"
    r"(?: ?(?:a\.?m\.?|p\.?m\.?))?$"
)


def is_clock_time(words: list[str]) -> bool:
    """Whether words are exactly a time of day, ``10 am``, ``ten thirty pm``, ``9:15``.

    A phone span over a bare time is a known over-mask: a time is not personal, and
    the agent needs it to book a callback. Only a whole span that is a time counts.
    """
    text = " ".join(w.lower().strip(_PUNCT) for w in words).strip()
    if not text or sum(ch.isdigit() for ch in text) > 4:
        return False
    return bool(_CLOCK.match(text)) and (
        any(ch.isdigit() for ch in text)
        or text.endswith(("am", "pm", "m."))
        or "o'clock" in text
        or text in ("noon", "midnight")
    )


_DIGIT_WORDS = {
    "zero",
    "oh",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
}


_DIGIT_FILLERS = {"to", "too", "for"}  # "two" and "four" as ASR often writes them


def _digitish(word: str) -> bool:
    w = word.strip(_PUNCT).lower()
    return (w.isdigit() and len(w) <= 4) or w in _DIGIT_WORDS


def grow_digit_masks(
    words: list[str], spans: list[dict[str, Any]], policy: dict[str, str]
) -> list[dict[str, Any]]:
    """Spans over digits that run up to a masked PII span: "8 to 9 [PHONE]" is one number.

    ASR splits a spoken code or number, and the model may mask only part of it; the
    digit words beside a mask are the rest of it. "to", "too" and "for" count when they
    sit between digits.
    """
    extra: list[dict[str, Any]] = []
    n = len(words)
    for span in spans:
        if span.get("family") != "pii":
            continue
        act = span_action(span, policy)
        if not act or act[0] != "mask":
            continue
        lo, hi = span["start"], span["end"]
        for step, edge in ((-1, span["start"] - 1), (1, span["end"])):
            i, last = edge, None
            while 0 <= i < n:
                w = words[i].strip(_PUNCT).lower()
                if _digitish(words[i]):
                    last = i
                elif w in _DIGIT_FILLERS and 0 <= i + step < n and _digitish(words[i + step]):
                    pass
                else:
                    break
                if step == 1 and words[i][-1:] in ".?!":  # the sentence ends here
                    break
                i += step
            if last is not None:
                lo, hi = (last, hi) if step < 0 else (lo, last + 1)
        if (lo, hi) != (span["start"], span["end"]):
            extra.append({**span, "start": lo, "end": hi})  # the whole number, one mask
    return extra


def code_spans(words: list[str]) -> list[dict[str, Any]]:
    """Spans over codes and PINs: a 4+ digit number that isn't money, or 4+ spoken digits.

    One-time codes are the thing a scammer wants read out, and the model doesn't
    always tag a bare ``829174``. Money (``$40``, ``10,000``, ``4.50``) is left alone.
    """
    spans: list[dict[str, Any]] = []
    i, n = 0, len(words)
    while i < n:
        w = words[i].strip(_PUNCT)
        if w.isdigit() and len(w) >= 4:
            j = i + 1
            while j < n and words[j].strip(_PUNCT).isdigit():
                j += 1
            spans.append({"start": i, "end": j, "family": "pii", "type": "safety.pii.code"})
            i = j
            continue
        j = i
        while j < n and words[j].strip(_PUNCT).lower() in _DIGIT_WORDS:
            j += 1
        if j - i >= 4:
            spans.append({"start": i, "end": j, "family": "pii", "type": "safety.pii.code"})
            i = j
            continue
        i += 1
    return spans


def _norm(word: str) -> str:
    return "".join(ch for ch in word.lower() if ch.isalnum())


def known_pii_spans(
    words: list[str], known: dict[str, list[list[str]]], open_end: bool = False
) -> list[dict[str, Any]]:
    """Spans over the words that match known PII terms (whole words, case and punctuation ignored).

    ``known`` maps a redaction category to its terms, each a list of normalized words.
    With ``open_end`` (the last words are still being spoken) a term's beginning at the
    very end also matches: "Maria" is masked before "Lopez" is heard.
    """
    spans: list[dict[str, Any]] = []
    norm = [_norm(w) for w in words]
    for category, terms in known.items():
        tag = REDACTION_CATEGORIES[category][0].rstrip(".")
        for term in terms:
            n = len(term)
            for i in range(len(norm) - n + 1):
                if norm[i : i + n] == term:
                    spans.append(
                        {"family": "pii", "type": tag, "start": i, "end": i + n, "src": "known"}
                    )
            if open_end and n > 1:
                for k in range(1, n):  # the term's first k words end the stream
                    if len(norm) >= k and norm[len(norm) - k :] == term[:k]:
                        spans.append(
                            {
                                "family": "pii",
                                "type": tag,
                                "start": len(norm) - k,
                                "end": len(norm),
                                "src": "known",
                            }
                        )
    return spans


_EMAILISH = re.compile(r"@|\b(at|dot|com|org|net|gmail|yahoo|outlook|hotmail|icloud)\b", re.I)


def digit_count(words: list[str]) -> int:
    """Digits in a spoken or written number: "829174" is 6, "eight two nine" is 3."""
    n = 0
    for w in words:
        w = w.strip(_PUNCT).lower()
        n += sum(c.isdigit() for c in w) or (1 if w in _DIGIT_WORDS else 0)
    return n


_MONEY_UNITS = {"dollar", "dollars", "bucks", "cents", "usd", "usdc", "euros", "pounds", "percent"}
_AMOUNT_WORDS = _DIGIT_WORDS | set(
    "ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty thirty "
    "forty fifty sixty seventy eighty ninety hundred thousand million and a".split()
)


def is_amount(words: list[str], after: str = "") -> bool:
    """Whether the words are only an amount: "$50", "fifty dollars", "fifty" before "dollars"."""
    toks = [t for w in words for t in w.strip(_PUNCT).lower().replace("-", " ").split()]
    unit = bool(toks) and (toks[-1] in _MONEY_UNITS or after.strip(_PUNCT).lower() in _MONEY_UNITS)
    if toks and toks[-1] in _MONEY_UNITS:
        toks = toks[:-1]
    if not toks or not (unit or toks[0].startswith("$")):
        return False
    return all(t in _AMOUNT_WORDS or re.fullmatch(r"\$?\d[\d,]*(\.\d+)?", t) for t in toks)


def checked_mask(
    span: dict[str, Any], words: list[str], mask: str, growing: bool = False, after: str = ""
) -> str | None:
    """The mask a span's words can actually carry, or None when they can't be what it says.

    An email span with nothing email-like ("six") is dropped; a phone span with fewer
    than 7 digits ("829174", a one-time code) is a code, and one with fewer than 4 is
    nothing; a time of day is not a phone. A birth date needs more than one bare number
    word ("the six digit code" holds no date), unless it is still being spoken. An amount
    of money ("fifty" before ``after`` = "dollars") is neither a name nor an address, unless
    the span is a known detail.
    """
    kind = span.get("type", "")
    text = " ".join(words)
    if kind.endswith((".private_name", ".street_address")) and span.get("src") != "known":
        if is_amount(words, after):
            return None
    if kind.startswith("safety.pii.email") and not _EMAILISH.search(text):
        return None
    if kind.startswith("safety.pii.phone"):
        if is_clock_time(words):
            return None
        n = digit_count(words)
        if n < 4:
            # "zero x seven a." is too short to be a phone number or a code, but a number
            # still being spoken ("It's eight two…") may grow into one: it stays masked
            return "[CODE]" if growing else None
        if n < 7:
            return "[CODE]"
    if kind.startswith("safety.pii.card_account_number") and digit_count(words) < 4:
        # "zero x7 a" (an address read aloud) can't be a card; "ending in 4…" may still grow
        return mask if growing else None
    if (
        kind.startswith("safety.pii.date_of_birth")
        and len(words) == 1
        and not re.search(r"\d.*[/-]|\d{4}", text)
    ):
        return mask if growing else None
    return mask


def redact_tokens(
    words: list[str],
    spans: list[dict[str, Any]],
    policy: dict[str, str],
    start: int = 0,
    end: int | None = None,
) -> list[dict[str, Any]]:
    """The stream words ``[start, end)`` as tokens, masked spans collapsed into their mask.

    Each token has ``text``, ``start``, ``end``, and for words in a redaction-family
    span ``family``, ``tag`` and ``action`` (``"mask"`` or ``"mark"``). A word in a
    masked span is always masked, whatever other span covers it; a masked span cut by
    ``start`` or ``end`` is masked over the part inside.
    """
    end = len(words) if end is None else min(end, len(words))
    cover: dict[int, tuple[dict[str, Any], str, str]] = {}  # word -> (span, action, mask)
    for span in spans:
        act = span_action(span, policy)
        if not act:
            continue
        mask = act[1]
        if act[0] == "mask" and span["end"] <= len(words):
            last = words[span["end"] - 1] if span["end"] else ""
            growing = span["end"] >= len(words) and not last.endswith((".", "?", "!"))
            after = words[span["end"]] if span["end"] < len(words) else ""
            mask = checked_mask(span, words[span["start"] : span["end"]], mask, growing, after)
            if mask is None:
                continue  # its words can't be what the tag says
        for i in range(max(span["start"], start), min(span["end"], end)):
            if i not in cover or (act[0] == "mask" and cover[i][1] != "mask"):
                cover[i] = (span, act[0], mask)
    tokens: list[dict[str, Any]] = []
    i = start
    while i < end:
        if i not in cover:
            tokens.append({"text": words[i], "start": i, "end": i + 1})
            i += 1
            continue
        span, action, mask = cover[i]
        info = {"family": span["family"], "tag": span["type"], "action": action}
        if action == "mask":
            j = i
            while j < end and j in cover and cover[j][0] is span:
                j += 1
            last = words[j - 1]
            tail = last[len(last.rstrip(_PUNCT)) :]  # keep the sentence punctuation, not the word
            tokens.append({"text": mask + tail, "start": i, "end": j, **info})
            i = j
        else:
            tokens.append({"text": words[i], "start": i, "end": i + 1, **info})
            i += 1
    return tokens


def _readout(index: int, word: str, poll: dict[str, Any]) -> dict[str, Any]:
    """One word's poll without any text: the running read-out, closed utterances, spans."""
    return {
        "index": index,
        "word": word,
        "n_words": poll.get("n_words"),
        "a0": poll.get("a0"),
        "current": {k: v for k, v in (poll.get("current") or {}).items() if k != "text"},
        "utterances": [
            {k: v for k, v in u.items() if k != "text"} for u in poll.get("utterances") or []
        ],
        "spans": [{k: v for k, v in x.items() if k != "text"} for x in poll.get("spans") or []],
        "events": [{k: v for k, v in e.items() if k != "text"} for e in poll.get("events") or []],
    }


def _merge_polls(polls: list[dict[str, Any]]) -> dict[str, Any]:
    """Several polls as one update: spans by the a0 rule, events and utterances in order, the last current."""
    if not polls:
        return {}
    spans: list[dict[str, Any]] = []
    a0 = None
    events: list[Any] = []
    utterances: list[Any] = []
    for u in polls:
        ua0 = int(u.get("a0") or 0)
        spans = [x for x in spans if x["end"] <= ua0] + list(u.get("spans") or [])
        a0 = ua0 if a0 is None else min(a0, ua0)
        events += u.get("events") or []
        utterances += u.get("utterances") or []
    merged = dict(polls[-1])
    merged.update(a0=a0, spans=spans, events=events, utterances=utterances)
    return merged


class PiiVault:
    """The raw values behind numbered masks, kept on this machine.

    With ``vault=True`` the processor numbers the masks of final transcriptions,
    ``[CARD_1]``, ``[NAME_2]``, ..., one number per distinct value, and keeps the words
    here. Text bound for a cloud service carries only the numbered masks; a local tool
    that needs the value (an account change, a payee lookup) calls :meth:`resolve`.
    """

    _TOKEN = re.compile(r"\[([A-Z_]+?)_(\d+)\]")

    def __init__(self):
        """An empty vault."""
        self._by_key: dict[tuple[str, str], str] = {}
        self._values: dict[str, str] = {}
        self._counts: dict[str, int] = {}

    def token(self, mask: str, raw: str) -> str:
        """The numbered mask for a raw value (``mask`` like ``[CARD]``), adding it if new."""
        label = mask.strip("[]")
        key = (label, _norm_value(raw))
        if key not in self._by_key:
            self._counts[label] = self._counts.get(label, 0) + 1
            token = f"[{label}_{self._counts[label]}]"
            self._by_key[key] = token
            self._values[token] = raw
        return self._by_key[key]

    def peek(self, mask: str, raw: str) -> str | None:
        """The numbered token already given to this value, without numbering a new one."""
        label = mask.strip("[]")
        return self._by_key.get((label, _norm_value(raw)))

    def get(self, token: str) -> str | None:
        """The raw value of one numbered mask, e.g. ``vault.get("[PHONE_1]")``."""
        return self._values.get(token.strip().rstrip(_PUNCT))

    def resolve(self, text: str) -> str:
        """Text with every numbered mask it holds replaced by its raw value."""
        return self._TOKEN.sub(lambda m: self._values.get(m.group(0), m.group(0)), text)

    def tokens(self) -> list[str]:
        """The numbered masks held (never the values)."""
        return list(self._values)

    def clear(self):
        """Forget every value."""
        self._by_key.clear()
        self._values.clear()
        self._counts.clear()


def _norm_value(raw: str) -> str:
    return " ".join(_norm(w) for w in raw.split())


def tokens_text(tokens: list[dict[str, Any]]) -> str:
    """The text of tokens."""
    return " ".join(t["text"] for t in tokens)


#: The utterance read-outs turned into perception signals, by the name each signal gets.
DEFAULT_PERCEPTION_SECTIONS: dict[str, str] = {
    "arc_safety": "safety",
    "arc_intent": "intent",
    "arc_act": "act",
    "arc_emotion": "emotion",
}


def utterance_perception(
    utterances: list[dict[str, Any]],
    sections: dict[str, str] | None = None,
    max_labels: int = 4,
) -> list[PerceptionSignal]:
    """Turn closed utterances' read-outs into perception signals.

    Each signal keeps the labels that are on (``p >= thr``), with their highest
    probability over the utterances, likeliest first.
    """
    sections = sections or DEFAULT_PERCEPTION_SECTIONS
    signals: list[PerceptionSignal] = []
    for name, key in sections.items():
        best: dict[str, float] = {}
        for utt in utterances:
            for item in utt.get(key) or []:
                if isinstance(item, dict) and item.get("on"):
                    tag = item["tag"]
                    best[tag] = max(best.get(tag, 0.0), float(item["p"]))
        if best:
            labels = sorted(best.items(), key=lambda kv: -kv[1])[:max_labels]
            signals.append(PerceptionSignal(name=name, labels=labels))
    return signals


class ArcTaggerProcessor(FrameProcessor):
    """Tags transcriptions with Whissle Arc Tagger as they stream.

    Goes after the STT service. Each interim transcription revises the open
    utterance's words; each final one closes it. After every transcription an
    :class:`ArcTagsFrame` goes downstream with the update, then the
    transcription itself, a final one with the closed utterances' read-out
    added to its ``perception``. A :class:`PerceptionFrame` with that reading is
    also broadcast, and the signals are declared at start in a
    :class:`PerceptionMetadataFrame`.

    Event handlers:

    - ``on_tags(processor, frame: ArcTagsFrame)``: after every update.
    - ``on_raw_words(processor, start, words, final)``: the words of every update before
      masking, ahead of its ``ArcTagsFrame``. For lookups on this machine: don't send them on.
    - ``on_context(processor, speaker, readouts)``: after ``add_context`` words, with
      ``per_word``: one text-free read-out per word, as in ``word_readouts``.

    Example::

        arc = ArcTaggerProcessor(
            model_dir="arc-tagger-c/model",
            lib_path="arc-tagger-c/build/libarctag.dylib",
            config="arc-tagger-c/configs/contact_center.json",
        )
        pipeline = Pipeline([transport.input(), stt, arc, user_aggregator, llm, ...])
    """

    def __init__(
        self,
        *,
        model_dir: str | os.PathLike | None = None,
        lib_path: str | os.PathLike | None = None,
        config: dict[str, Any] | str | os.PathLike | None = None,
        options: dict[str, str] | None = None,
        precision: int = INT8,
        threads: int = 1,
        tag_interim: bool = True,
        perception_sections: dict[str, str] | None = None,
        redact: bool = False,
        known_pii: dict[str, list[str]] | None = None,
        vault: bool = False,
        mask_categories: list[str] | None = None,
        mask_codes: bool = False,
        not_pii: list[str] | None = None,
        per_word: bool = False,
        speaker: str | None = None,
        **kwargs,
    ):
        """Initialize the processor.

        Args:
            model_dir: The Arc Tagger model: a folder, or the name of one in ``$ARCTAG_HOME``, such
                as ``"standard"`` or ``"banking"`` (see :func:`find_arctag_model`).
            lib_path: The shared library; by default ``$ARCTAG_LIB`` or ``$ARCTAG_HOME/build``.
            config: A config: dict, JSON string or ``configs/*.json`` path.
            options: Single options applied after the config.
            precision: ``INT8`` (default) or ``FP32``.
            threads: Compute threads.
            tag_interim: Tag interim transcriptions too (live tags before the final).
            perception_sections: Which utterance read-outs become perception
                signals, by signal name; defaults to safety, intent, act and emotion.
            redact: Make this processor a redaction boundary: transcriptions and
                tag frames leave it redacted with the config's ``redact`` policy
                (``"mask"`` when the config sets none). Downstream processors,
                an LLM included, never see the masked words.
            known_pii: PII you already know, masked whatever the model reads, by
                redaction category, e.g. ``{"name": ["Maria Lopez", "Maria"],
                "card": ["4412"]}`` (the customer on file). Terms match whole
                words, case and punctuation ignored. Needs ``redact``.
            mask_categories: Categories to mask whatever the config says, e.g.
                ``["contact"]`` for a wallet, where a "public" number may be a one-time
                code. Needs ``redact``.
            per_word: Push new words to Arc one at a time, so every word gets its own
                running read-out (``ArcTagsFrame.word_readouts``), also when the STT
                service sends several new words in one interim. Only the words that
                changed since the last interim are pushed again.
            speaker: Who speaks on this line, e.g. ``"caller"``, when it carries one person.
                Set it when you also use :meth:`add_context`, so Arc can tell the two sides
                apart. It replaces the STT service's own speaker labels.
            mask_codes: Mask codes and PINs by rule: 4+ digit numbers that aren't
                money, and 4+ spoken digits in a row, as ``[CODE]``. Needs ``redact``.
            not_pii: Words that are nobody's personal details on this line, such as the
                assistant's own name. A span made only of these is never masked.
            vault: Number the masks of final transcriptions (``[PHONE_1]``) and keep
                their raw values in :attr:`vault`, on this machine, so local tools
                can act on what was said without it leaving. Needs ``redact``.
            **kwargs: Passed to :class:`FrameProcessor`.
        """
        super().__init__(**kwargs)
        self._model_dir = model_dir
        self._lib_path = lib_path
        self._config = config
        self._options = options
        self._precision = precision
        self._threads = threads
        self._tag_interim = tag_interim
        self._sections = perception_sections or DEFAULT_PERCEPTION_SECTIONS
        self._tagger: ArcTagger | None = None
        self._lock = asyncio.Lock()
        self._committed = 0  # words closed by final transcriptions
        self._redact = redact
        self._policy: dict[str, str] = {}
        self._words: list[str] = []  # the stream's words, kept only while redacting
        self._spans: list[dict[str, Any]] = []
        self._known: dict[str, list[list[str]]] = {}
        for category, terms in (known_pii or {}).items():
            if category not in REDACTION_CATEGORIES:
                raise ValueError(f"known_pii: unknown redaction category {category!r}")
            self._known[category] = [
                t for t in ([_norm(w) for w in term.split()] for term in terms) if all(t)
            ]
        self._not_pii = {_norm(w) for w in not_pii or []}
        if self._known and not redact:
            raise ValueError("known_pii needs redact=True")
        if vault and not redact:
            raise ValueError("vault needs redact=True")
        self._force_mask = list(mask_categories or []) + (["code"] if mask_codes else [])
        self._mask_codes = mask_codes
        if self._force_mask and not redact:
            raise ValueError("mask_categories needs redact=True")
        unknown = [c for c in self._force_mask if c not in REDACTION_CATEGORIES]
        if unknown:
            raise ValueError(f"unknown redaction categories: {unknown}")
        self._vault = PiiVault() if vault else None
        self._pending_context: list[tuple[str, str]] = []
        self._per_word = per_word
        self._speaker = speaker
        self._inflight: list[str] = []  # the open utterance's words as last pushed
        self.context_words = 0  # words fed by add_context, for diagnostics
        self._tagged, self._tag_s = 0, 0.0  # words read, and the model's time on them
        self._register_event_handler("on_tags")
        self._register_event_handler("on_context")
        # The words as heard, before masking, for code on this machine only (a customer-record
        # lookup while a number is still being read out). Runs before the update's ArcTagsFrame
        # goes out. Handlers get (processor, start, words, final) and must not send words on.
        self._register_event_handler("on_raw_words", sync=True)

    @property
    def tagger(self) -> ArcTagger | None:
        """The open stream, once started."""
        return self._tagger

    @property
    def vault(self) -> PiiVault | None:
        """The raw values behind the numbered masks, with ``vault=True``."""
        return self._vault

    @property
    def redaction_policy(self) -> dict[str, str]:
        """The redaction policy in effect (category -> ``mask`` / ``off``), once started."""
        return dict(self._policy)

    def _open(self) -> ArcTagger:
        library = ArcTaggerLibrary(find_arctag_library(self._lib_path))
        logger.debug(f"{self}: Arc Tagger library {library.version}")
        tagger = ArcTagger(
            library,
            find_arctag_model(self._model_dir),
            precision=self._precision,
            threads=self._threads,
            config=self._config,
            options=self._options,
        )
        if self._redact:
            policy = tagger.info().get("redact")
            if not isinstance(policy, dict):  # the config set none: mask everything
                tagger.close()
                tagger = ArcTagger(
                    library,
                    find_arctag_model(self._model_dir),
                    precision=self._precision,
                    threads=self._threads,
                    config=self._config,
                    options={**(self._options or {}), "redact": "mask"},
                )
                policy = tagger.info().get("redact")
            if not isinstance(policy, dict):
                raise RuntimeError(
                    "Arc Tagger: redaction requested but the library reports no redaction policy"
                )
            # known PII is masked whatever the config's policy says for its category
            forced = [*self._known, *self._force_mask]
            self._policy = {**policy, **{category: "mask" for category in forced}}
        return tagger

    async def add_context(self, text: str, speaker: str = "agent"):
        """Feed the other side of the conversation into the same stream, for context only.

        Arc's state runs on through the whole call; with the agent's words in it, a
        caller's "yes" is read against the question it answers. Pass what the agent
        actually said (the spoken words, cut at an interruption). Nothing is emitted for
        these words: their read-outs are not the caller's and must not count as the
        caller's signs (the agent warning about a "safe wallet" is not a scam cue).
        While the caller is mid-utterance the words wait for the caller's turn to close,
        so the stream stays in order.
        """
        words = text.split()
        if not words:
            return
        async with self._lock:
            if self._tagger is None:
                return
            if len(self._words) > self._committed:  # caller interim in flight
                self._pending_context.append((text, speaker))
                return
            await self._push_context(words, speaker)

    async def _push_context(self, raw: list[str], speaker: str):
        tagger, start, per_word = self._tagger, self._committed, self._per_word
        if tagger is None:
            return
        words = [{"w": w, "spk": speaker} for w in raw]

        def run():
            if not per_word:
                tagger.push(words, start=start, endpoint=True)
                return tagger.poll(), []
            polls = []
            for j, w in enumerate(words):
                tagger.push([w], start=start + j, endpoint=j == len(words) - 1)
                polls.append((start + j, tagger.poll()))
            return _merge_polls([u for _, u in polls]), polls

        try:
            update, polls = await asyncio.to_thread(run)
        except RuntimeError as e:
            logger.warning(f"{self}: context not added: {e}")
            return
        self._committed = start + len(raw)
        self.context_words += len(raw)
        if self._redact:
            self._redact_update(
                update, raw, start, final=False
            )  # keeps words and spans in step; no vault
        if polls:  # read-outs of the context words, without text, for listeners that follow the whole stream
            await self._call_event_handler(
                "on_context", speaker, [_readout(i, "", u) for i, u in polls]
            )

    async def reset(self):
        """Forget the stream, e.g. when a new call starts."""
        async with self._lock:
            if self._tagger:
                await asyncio.to_thread(self._tagger.reset)
            self._committed = 0
            self._words.clear()
            self._spans.clear()
            self._pending_context.clear()
            self._inflight.clear()
            self.context_words = 0
            if self._vault:
                self._vault.clear()

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        """Tag transcriptions and pass every frame on."""
        await super().process_frame(frame, direction)

        if isinstance(frame, StartFrame):
            if self._tagger is None:
                self._tagger = await asyncio.to_thread(self._open)
            await self.push_frame(frame, direction)
            await self.push_frame(
                PerceptionMetadataFrame(
                    service_name=self.name,
                    perception=PerceptionCapabilities(
                        [
                            PerceptionTerm(
                                name, f"Arc Tagger {key} read-out, on labels with their probability"
                            )
                            for name, key in self._sections.items()
                        ]
                    ),
                )
            )
            return

        if isinstance(frame, EndFrame):
            await self.push_frame(frame, direction)
            if self._tagger:
                await asyncio.to_thread(self._tagger.close)
                self._tagger = None
            return

        if direction == FrameDirection.DOWNSTREAM and self._tagger is not None:
            if isinstance(frame, TranscriptionFrame):
                await self._tag(frame, final=True)
            elif isinstance(frame, InterimTranscriptionFrame) and self._tag_interim:
                await self._tag(frame, final=False)

        await self.push_frame(frame, direction)

    async def _tag(self, frame: TranscriptionFrame | InterimTranscriptionFrame, *, final: bool):
        speaker = self._speaker or (frame.speaker.label if frame.speaker else None)
        raw = frame.text.split()
        words: list[Any] = [{"w": w, "spk": speaker} if speaker is not None else w for w in raw]
        if not words:
            return
        async with self._lock:
            tagger = self._tagger
            if tagger is None:  # closed while this waited its turn
                if self._redact:  # never let an untagged transcription through
                    frame.text = "[REDACTED]"
                return
            start = self._committed
            per_word = self._per_word
            if per_word:  # push only what changed since the last interim, one word at a time
                prev = self._inflight
                same = 0
                while same < min(len(prev), len(raw)) and prev[same] == raw[same]:
                    same += 1

            def run():
                t0 = time.perf_counter()
                try:
                    return read()
                finally:
                    self._tag_s += time.perf_counter() - t0
                    self._tagged += len(words) - (same if per_word else 0)

            def read():
                if not per_word:
                    tagger.push(words, start=start, endpoint=final)
                    return tagger.poll(), []
                polls = []
                for j in range(same, len(words)):
                    tagger.push([words[j]], start=start + j, endpoint=final and j == len(words) - 1)
                    polls.append((start + j, tagger.poll()))
                if same == len(words):  # nothing new: shorten, or close the utterance
                    tagger.push([], start=start + len(words), endpoint=final)
                    polls.append((start + len(words) - 1, tagger.poll()))
                return _merge_polls([u for _, u in polls]), polls

            try:
                update, polls = await asyncio.to_thread(run)
            except RuntimeError as e:
                logger.warning(f"{self}: {e}")
                if self._redact:
                    # never let an untagged transcription through
                    frame.text = "[REDACTED]"
                return
            if final:
                self._committed = start + len(words)
            self._inflight = [] if final else list(raw)
            tokens: list[dict[str, Any]] = []
            if self._redact:
                tokens = self._redact_update(update, raw, start, final)
            readouts = []
            for index, poll in polls:
                tok = next((t for t in tokens if t["start"] <= index < t["end"]), None)
                word = (
                    tok["text"]
                    if tok
                    else (
                        ""
                        if self._redact
                        else raw[index - start]
                        if 0 <= index - start < len(raw)
                        else ""
                    )
                )
                readouts.append(_readout(index, word, poll))
            if (
                final and self._pending_context
            ):  # the caller's turn closed: the agent's words follow it
                pending, self._pending_context = self._pending_context, []
                for text, who in pending:
                    await self._push_context(text.split(), who)

        text = frame.text
        if self._redact:
            text = tokens_text(tokens)
            frame.text = text
        tags = ArcTagsFrame(
            update=update,
            text=text,
            final=final,
            speaker=speaker,
            user_id=frame.user_id,
            tokens=tokens,
            redacted=self._redact,
            word_readouts=readouts,
        )
        await self._call_event_handler("on_raw_words", start, list(raw), final)
        await self._call_event_handler("on_tags", tags)
        await self.push_frame(tags)

        if final:
            reading = utterance_perception(update.get("utterances") or [], self._sections)
            if reading:
                frame.perception = merge_perception(frame.perception, reading)
                await self.broadcast_frame(PerceptionFrame, perception=reading)

    @property
    def ms_per_word(self) -> float | None:
        """The model's average time to read one word, in milliseconds, or None before the first."""
        return self._tag_s / self._tagged * 1000 if self._tagged else None

    def _redact_update(
        self, update: dict[str, Any], raw: list[str], start: int, final: bool = False
    ) -> list[dict[str, Any]]:
        """Fold an update into the kept words and spans; scrub its text; return the transcription's tokens."""
        del self._words[start:]
        self._words += raw
        a0 = int(update.get("a0") or 0)
        self._spans = [s for s in self._spans if s["end"] <= a0] + [
            s
            for s in update.get("spans") or []
            if not self._not_pii
            or not all(_norm(w) in self._not_pii for w in self._words[s["start"] : s["end"]])
        ]
        words, policy = self._words, self._policy
        spans = (
            self._spans + known_pii_spans(words, self._known, open_end=not final)
            if self._known
            else list(self._spans)
        )
        # longest first: a known full name stays one mask when Arc read it as two names
        spans.sort(key=lambda x: x["start"] - x["end"])
        if self._mask_codes:
            masked = [
                (x["start"], x["end"])
                for x in spans
                if (span_action(x, policy) or ("",))[0] == "mask"
            ]
            # a code span yields to what the model already masked ("0199" of a phone number)
            spans = spans + [
                c
                for c in code_spans(words)
                if not any(c["start"] < hi and lo < c["end"] for lo, hi in masked)
            ]
            spans = grow_digit_masks(words, spans, policy) + spans  # first: one mask per number
        n = len(words)
        vault = self._vault if final else None  # interim values are half-heard: never kept

        whole: dict[int, tuple[str, str]] = {}  # word -> (mask, value) of the WHOLE masked span
        if vault is not None:
            base = min([start, a0, n] + [x["start"] for x in spans if x["end"] > min(start, a0)])
            for t in redact_tokens(words, spans, policy, max(0, base), n):
                if t.get("action") == "mask":
                    item = (
                        t["text"].rstrip(_PUNCT),
                        " ".join(w.strip(_PUNCT) for w in words[t["start"] : t["end"]]),
                    )
                    for k in range(t["start"], t["end"]):
                        whole[k] = item

        def tok(lo: int, hi: int) -> list[dict[str, Any]]:
            tokens = redact_tokens(words, spans, policy, lo, hi)
            if vault is not None:
                for t in tokens:
                    if t.get("action") == "mask":
                        mask = t["text"].rstrip(_PUNCT)
                        full_mask, value = whole.get(t["start"], (mask, ""))
                        # numbered by the whole span's value (a span cut by lo/hi is not a new value),
                        # and only the caller's new words number one: earlier words (the agent's
                        # context too) reuse an existing number or stay a plain mask
                        numbered = (
                            vault.token(full_mask, value)
                            if t["start"] >= start
                            else vault.peek(full_mask, value) or full_mask
                        )
                        t["text"] = numbered + t["text"][len(mask) :]
            return tokens

        # every span, any family: an entity or number span can overlap masked words
        for span in update.get("spans") or []:
            if "text" in span:
                span["text"] = tokens_text(tok(span["start"], span["end"]))
        for event in update.get("events") or []:
            w = event.get("word")
            if isinstance(w, int) and 0 <= w < n and "text" in event:
                event["text"] = tokens_text(tok(w, w + 1))
        for utt in [*(update.get("utterances") or []), update.get("current") or {}]:
            if isinstance(utt, dict) and "text" in utt:
                lo, hi = utt.get("start"), utt.get("end")
                if isinstance(lo, int) and isinstance(hi, int):
                    utt["text"] = tokens_text(tok(lo, hi))
                else:
                    utt["text"] = ""
        if (
            "redacted_text" in update
        ):  # the library's own: re-render, so local rules apply to it too
            update["redacted_text"] = tokens_text(tok(min(a0, n), n))
        return tok(start, n)

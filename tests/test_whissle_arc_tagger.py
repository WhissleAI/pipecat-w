#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Tests for the Whissle Arc Tagger processor.

The processor tests run the real C library and need it built, with its model:
set ARCTAG_HOME to an arc-tagger-c checkout (build/ + model/), or ARCTAG_LIB and
ARCTAG_MODEL_DIR. Without them they are skipped.
"""

import asyncio
import dataclasses
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from pipecat.frames.frames import (
    InterimTranscriptionFrame,
    PerceptionFrame,
    TranscriptionFrame,
    TranscriptionSpeaker,
)
from pipecat.services.whissle.arc_tagger import (
    ArcTaggerProcessor,
    ArcTagsFrame,
    find_arctag_library,
    find_arctag_model,
    redact_tokens,
    tokens_text,
    utterance_perception,
)
from pipecat.tests.utils import run_test


def _model_dir() -> Path | None:
    explicit = os.environ.get("ARCTAG_MODEL_DIR")
    if explicit:
        return Path(explicit)
    home = os.environ.get("ARCTAG_HOME")
    return Path(home) / "model" if home else None


def _available() -> bool:
    try:
        find_arctag_library()
    except FileNotFoundError:
        return False
    model = _model_dir()
    return bool(model and (model / "arctag_meta.json").is_file())


class TestFindModel(unittest.TestCase):
    def test_a_model_is_chosen_by_name_path_or_environment(self):
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            for d in ("model", "models/banking", "elsewhere"):
                (home / d).mkdir(parents=True)
                (home / d / "arctag_meta.json").write_text("{}")
            with mock.patch.dict(os.environ, {"ARCTAG_HOME": tmp}, clear=True):
                self.assertEqual(find_arctag_model(), home / "model")
                self.assertEqual(find_arctag_model("standard"), home / "model")
                self.assertEqual(find_arctag_model("banking"), home / "models/banking")
                self.assertEqual(find_arctag_model(home / "elsewhere"), home / "elsewhere")
                with self.assertRaisesRegex(FileNotFoundError, "fetch_banking.sh"):
                    find_arctag_model("other")
                os.environ["ARCTAG_MODEL"] = "banking"
                self.assertEqual(find_arctag_model(), home / "models/banking")


class TestUtterancePerception(unittest.TestCase):
    def test_keeps_on_labels_with_their_highest_probability(self):
        utterances = [
            {
                "safety": [
                    {"tag": "safety.scam.urgency", "p": 0.6, "on": True},
                    {"tag": "x", "p": 0.9, "on": False},
                ]
            },
            {"safety": [{"tag": "safety.scam.urgency", "p": 0.8, "on": True}]},
        ]
        reading = utterance_perception(utterances, {"arc_safety": "safety"})
        self.assertEqual(len(reading), 1)
        self.assertEqual(reading[0].name, "arc_safety")
        self.assertEqual(reading[0].labels, [("safety.scam.urgency", 0.8)])

    def test_no_on_labels_no_signal(self):
        self.assertEqual(utterance_perception([{"safety": []}], {"arc_safety": "safety"}), [])


POLICY = {"card": "mask", "name": "mask", "profanity": "mask", "toxicity": "off", "contact": "off"}


class TestRedactTokens(unittest.TestCase):
    def test_masks_collapse_and_marks_keep_the_word(self):
        words = "my card is four one one one. you idiot".split()
        spans = [
            {"family": "pii", "type": "safety.pii.card_account_number", "start": 3, "end": 7},
            {
                "family": "toxicity",
                "type": "safety.toxicity.insult_harassment",
                "start": 8,
                "end": 9,
            },
            {"family": "entity", "type": "entity.org", "start": 0, "end": 1},
        ]
        tokens = redact_tokens(words, spans, POLICY)
        self.assertEqual(tokens_text(tokens), "my card is [CARD]. you idiot")
        self.assertEqual(
            tokens[3],
            {
                "text": "[CARD].",
                "start": 3,
                "end": 7,
                "family": "pii",
                "tag": "safety.pii.card_account_number",
                "action": "mask",
            },
        )
        self.assertEqual(tokens[-1]["action"], "mark")
        self.assertNotIn("family", tokens[0])  # entities are not redaction spans

    def test_a_window_masks_the_part_of_a_span_inside_it(self):
        words = "four one one one".split()
        spans = [{"family": "pii", "type": "safety.pii.card_account_number", "start": 0, "end": 4}]
        self.assertEqual(tokens_text(redact_tokens(words, spans, POLICY, 2, 4)), "[CARD]")

    def test_unknown_pii_types_fail_closed(self):
        spans = [{"family": "pii", "type": "safety.pii.something_new", "start": 0, "end": 1}]
        self.assertEqual(tokens_text(redact_tokens(["x123"], spans, POLICY)), "[PII]")
        off = {k: "off" for k in POLICY}
        self.assertEqual(tokens_text(redact_tokens(["x123"], spans, off)), "x123")


def _strings(obj):
    """Every string inside a frame, recursively."""
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, dict):
        for k, v in obj.items():
            yield from _strings(k)
            yield from _strings(v)
    elif isinstance(obj, (list, tuple, set)):
        for v in obj:
            yield from _strings(v)
    elif dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        for f in dataclasses.fields(obj):
            yield from _strings(getattr(obj, f.name, None))


@unittest.skipUnless(_available(), "Arc Tagger library or model not found (set ARCTAG_HOME)")
class TestArcTaggerProcessor(unittest.IsolatedAsyncioTestCase):
    def _processor(self, **kwargs):
        return ArcTaggerProcessor(model_dir=_model_dir(), options={"domain": "talk"}, **kwargs)

    async def test_interim_then_final_tags_and_perception(self):
        arc = self._processor()
        seen: list[ArcTagsFrame] = []

        @arc.event_handler("on_tags")
        async def on_tags(_processor, frame):
            seen.append(frame)

        speaker = TranscriptionSpeaker(label="0", number=1)
        final = TranscriptionFrame(
            text="This is David from the fraud department at your bank. Your account is compromised.",
            user_id="caller",
            timestamp="t",
            speaker=speaker,
        )
        down, _ = await run_test(
            arc,
            frames_to_send=[
                InterimTranscriptionFrame(
                    text="This is David from the", user_id="caller", timestamp="t"
                ),
                final,
            ],
        )

        tags = [f for f in down if isinstance(f, ArcTagsFrame)]
        self.assertEqual([t.final for t in tags], [False, True])
        self.assertEqual(len(seen), 2)
        self.assertEqual(tags[1].speaker, "0")
        self.assertGreaterEqual(tags[1].update.get("n_words", 0), 14)

        out = next(f for f in down if isinstance(f, TranscriptionFrame))
        self.assertIsNotNone(out.perception)
        safety = next((s for s in out.perception if s.name == "arc_safety"), None)
        self.assertIsNotNone(safety)
        self.assertTrue(any(tag.startswith("safety.scam.") for tag, _ in safety.labels))
        self.assertTrue(any(isinstance(f, PerceptionFrame) for f in down))

    async def test_interim_revisions_replace_the_open_words(self):
        arc = self._processor()
        down, _ = await run_test(
            arc,
            frames_to_send=[
                InterimTranscriptionFrame(text="hello my", user_id="u", timestamp="t"),
                InterimTranscriptionFrame(text="hello my name is", user_id="u", timestamp="t"),
                TranscriptionFrame(text="Hello, my name is John.", user_id="u", timestamp="t"),
                TranscriptionFrame(text="Call me back tomorrow.", user_id="u", timestamp="t"),
            ],
        )
        tags = [f for f in down if isinstance(f, ArcTagsFrame)]
        # revisions don't add words: 5 words after the first final, 9 after the second
        self.assertEqual(tags[2].update["n_words"], 5)
        self.assertEqual(tags[3].update["n_words"], 9)

    async def test_redaction_follows_the_stream_and_nothing_raw_leaves(self):
        arc = self._processor(redact=True)
        text = "Okay my card number is four one one one two two two two and my name is Maria Lopez, damn it."
        words = text.split()
        frames = [
            InterimTranscriptionFrame(text=" ".join(words[:i]), user_id="u", timestamp="t")
            for i in range(1, len(words))
        ]
        frames.append(TranscriptionFrame(text=text, user_id="u", timestamp="t"))
        down, _ = await run_test(arc, frames_to_send=frames)

        self.assertEqual(arc.redaction_policy.get("card"), "mask")
        tags = [f for f in down if isinstance(f, ArcTagsFrame)]
        self.assertEqual(len(tags), len(frames))
        self.assertTrue(all(t.redacted for t in tags))
        # the card is masked from its first digit on, in every interim after it
        first_digit = words.index("four")
        for i, t in enumerate(tags[first_digit:], start=first_digit):
            self.assertIn("[CARD]", t.text, f"interim {i}: {t.text}")
        final = tags[-1]
        # the library's own redaction, up to the punctuation a mask keeps
        strip = str.maketrans("", "", ".,?!;:")
        self.assertEqual(
            final.text.translate(strip), final.update["redacted_text"].translate(strip)
        )
        for secret in ("four", "Maria", "Lopez", "damn"):
            self.assertNotIn(secret, final.text)
        # nothing raw anywhere downstream, in any frame, after its words were masked
        for f in down:
            for value in _strings(f):
                for secret in ("Maria", "Lopez", "four one"):
                    self.assertNotIn(
                        secret, value, f"{type(f).__name__} leaked {secret!r}: {value!r}"
                    )
        out = next(f for f in down if isinstance(f, TranscriptionFrame))
        self.assertEqual(out.text, final.text)

    async def test_known_pii_is_masked_whatever_the_model_reads(self):
        arc = self._processor(
            redact=True, known_pii={"name": ["Maria Lopez", "Maria"], "card": ["4412"]}
        )
        down, _ = await run_test(
            arc,
            frames_to_send=[
                InterimTranscriptionFrame(text="Hi, is this Maria", user_id="u", timestamp="t"),
                TranscriptionFrame(
                    text="Hi, is this Maria Lopez? Card 4412.", user_id="u", timestamp="t"
                ),
            ],
        )
        tags = [f for f in down if isinstance(f, ArcTagsFrame)]
        self.assertNotIn("Maria", tags[0].text)  # masked in the interim already
        self.assertNotIn("Lopez", tags[1].text)
        self.assertNotIn("4412", tags[1].text)
        self.assertIn("[NAME]?", tags[1].text)

    def test_known_pii_needs_redaction(self):
        with self.assertRaises(ValueError):
            self._processor(known_pii={"name": ["Maria"]})
        with self.assertRaises(ValueError):
            self._processor(redact=True, known_pii={"nickname": ["Mo"]})

    async def test_a_closed_tagger_lets_no_raw_words_through(self):
        arc = self._processor(redact=True)
        frame = TranscriptionFrame(text="This is Maria Lopez.", user_id="u", timestamp="t")
        await arc._tag(frame, final=True)  # never opened, as after the call has ended
        self.assertEqual(frame.text, "[REDACTED]")

    async def test_names_listed_as_not_pii_stay_readable(self):
        arc = self._processor(redact=True, not_pii=["Lulu"], known_pii={"name": ["Maria Lopez"]})
        down, _ = await run_test(
            arc,
            frames_to_send=[
                TranscriptionFrame(
                    text="Hi Lulu. My name is Maria Lopez.", user_id="u", timestamp="t"
                )
            ],
        )
        text = " ".join(f.text for f in down if isinstance(f, ArcTagsFrame))
        self.assertIn("Lulu", text)
        self.assertNotIn("Lopez", text)

    async def test_the_vault_numbers_final_masks_and_keeps_the_values_local(self):
        arc = self._processor(redact=True, vault=True, known_pii={"name": ["Maria Lopez"]})
        down, _ = await run_test(
            arc,
            frames_to_send=[
                InterimTranscriptionFrame(text="This is Maria Lopez", user_id="u", timestamp="t"),
                TranscriptionFrame(
                    text="This is Maria Lopez, call me at 415 555 0199.", user_id="u", timestamp="t"
                ),
                TranscriptionFrame(text="Yes, Maria Lopez.", user_id="u", timestamp="t"),
            ],
        )
        tags = [f for f in down if isinstance(f, ArcTagsFrame)]
        self.assertIn("[NAME]", tags[0].text)  # interim: unnumbered, nothing kept
        self.assertIn("[NAME_1]", tags[1].text)
        self.assertIn("[PHONE_1]", tags[1].text)
        self.assertIn("[NAME_1]", tags[2].text)  # the same value keeps its number
        vault = arc.vault
        self.assertEqual(vault.get("[NAME_1]"), "Maria Lopez")
        self.assertEqual(vault.get("[PHONE_1]"), "415 555 0199")
        self.assertEqual(
            vault.resolve("Text [PHONE_1] for [NAME_1]."), "Text 415 555 0199 for Maria Lopez."
        )
        self.assertEqual(sorted(vault.tokens()), ["[NAME_1]", "[PHONE_1]"])
        for f in down:
            for value in _strings(f):
                self.assertNotIn("0199", value)
                self.assertNotIn("Lopez", value)

    def test_a_time_of_day_is_not_a_phone_number(self):
        from pipecat.services.whissle.arc_tagger import is_clock_time

        for yes in ["10 am", "10am.", "ten thirty pm", "9:15", "noon", "7 p.m.", "eleven o'clock"]:
            self.assertTrue(is_clock_time(yes.split()), yes)
        for no in ["415 555 0199", "five five five", "829174", "4412", "call me", "ten"]:
            self.assertFalse(is_clock_time(no.split()), no)
        span = {"start": 3, "end": 5, "family": "pii", "type": "safety.pii.phone"}
        tokens = redact_tokens("call me at 10 am".split(), [span], {"phone": "mask"})
        self.assertEqual(tokens_text(tokens), "call me at 10 am")

    async def test_forced_categories_mask_a_code(self):
        arc = self._processor(redact=True, mask_categories=["contact"], mask_codes=True)
        down, _ = await run_test(
            arc,
            frames_to_send=[
                TranscriptionFrame(
                    text="The code you sent is 829174. Check my payment.",
                    user_id="u",
                    timestamp="t",
                ),
                TranscriptionFrame(
                    text="My PIN is eight two nine one and I paid $4500 or 10,000 dollars.",
                    user_id="u",
                    timestamp="t",
                ),
            ],
        )
        texts = [f.text for f in down if isinstance(f, TranscriptionFrame)]
        self.assertRegex(texts[0], r"is \[(CODE|CONTACT)\]")
        self.assertRegex(texts[1], r"PIN is \[(CODE|GOV_ID)\]")
        self.assertIn("$4500", texts[1])
        self.assertIn("10,000", texts[1])
        for f in down:
            for value in _strings(f):
                self.assertNotIn("829174", value)
                self.assertNotIn("eight two nine one", value)
        with self.assertRaises(ValueError):
            self._processor(redact=True, mask_categories=["nope"])

    async def test_agent_words_join_the_stream_in_order(self):
        arc = self._processor(redact=True)
        arc._tagger = await asyncio.to_thread(arc._open)
        try:
            await arc._tag(
                TranscriptionFrame(text="Is this the bank?", user_id="u", timestamp="t"), final=True
            )
            await arc.add_context("Yes, this is your wallet assistant.")
            self.assertEqual(arc.context_words, 6)
            # caller mid-utterance: the agent's words wait for the caller's turn to close
            await arc._tag(
                InterimTranscriptionFrame(text="Okay so", user_id="u", timestamp="t"), final=False
            )
            await arc.add_context("Take your time.")
            self.assertEqual(arc.context_words, 6)
            final = TranscriptionFrame(text="Okay so what now?", user_id="u", timestamp="t")
            await arc._tag(final, final=True)
            self.assertEqual(arc.context_words, 9)
            self.assertEqual(
                arc._words,
                "Is this the bank? Yes, this is your wallet assistant. Okay so what now? Take your time.".split(),
            )
            self.assertEqual(arc._committed, len(arc._words))
        finally:
            arc._tagger.close()

    async def test_a_one_person_line_is_labelled_for_arc(self):
        # with the agent's words as context, Arc has to know which side is the caller
        arc = self._processor(speaker="caller")
        down, _ = await run_test(
            arc,
            frames_to_send=[
                TranscriptionFrame(
                    text="I need some help.",
                    user_id="u",
                    timestamp="t",
                    speaker=TranscriptionSpeaker(number=1, label="S1"),
                )
            ],
        )
        tags = [f for f in down if isinstance(f, ArcTagsFrame)]
        self.assertEqual([f.speaker for f in tags], ["caller"])

    def test_digits_beside_a_mask_join_it(self):
        from pipecat.services.whissle.arc_tagger import REDACTION_CATEGORIES, grow_digit_masks

        words = "It's 8 to 9 1 7 4. Then I paid 50 dollars.".split()
        phone = {"start": 4, "end": 7, "family": "pii", "type": REDACTION_CATEGORIES["phone"][0]}
        spans = grow_digit_masks(words, [phone], {"phone": "mask"}) + [phone]
        self.assertEqual(
            tokens_text(redact_tokens(words, spans, {"phone": "mask"})),
            "It's [CODE]. Then I paid 50 dollars.",
        )  # six digits: a code, not a phone

    def test_a_lone_number_word_is_not_a_birth_date(self):
        from pipecat.services.whissle.arc_tagger import checked_mask

        dob = {"type": "safety.pii.date_of_birth", "start": 0, "end": 1}
        self.assertIsNone(checked_mask(dob, ["six"], "[DOB]"))
        self.assertEqual(
            checked_mask(dob, ["six"], "[DOB]", growing=True), "[DOB]"
        )  # may still grow
        self.assertEqual(checked_mask(dob, ["03/05/1990"], "[DOB]"), "[DOB]")
        self.assertEqual(checked_mask({**dob, "end": 2}, ["march", "fifth"], "[DOB]"), "[DOB]")
        card = {"type": "safety.pii.card_account_number", "start": 0, "end": 3}
        self.assertIsNone(checked_mask(card, ["zero", "x7", "a."], "[CARD]"))
        self.assertEqual(checked_mask(card, ["4", "4", "1", "2"], "[CARD]"), "[CARD]")

    def test_an_amount_is_not_a_name_or_an_address(self):
        from pipecat.services.whissle.arc_tagger import checked_mask

        for kind in ("private_name", "street_address"):
            span = {"type": f"safety.pii.{kind}", "start": 0, "end": 1}
            self.assertIsNone(checked_mask(span, ["fifty"], "[X]", after="dollars"))
            self.assertIsNone(checked_mask(span, ["$50"], "[X]"))
            self.assertIsNone(checked_mask(span, ["two", "hundred", "dollars."], "[X]"))
            self.assertEqual(
                checked_mask(span, ["fifty"], "[X]"), "[X]"
            )  # no unit: could be a house number
            self.assertEqual(
                checked_mask(span, ["88", "Alder", "Street"], "[X]", after="dollars"), "[X]"
            )
            self.assertEqual(checked_mask({**span, "src": "known"}, ["$50"], "[X]"), "[X]")

    def test_a_mask_must_fit_its_words(self):
        from pipecat.services.whissle.arc_tagger import REDACTION_CATEGORIES

        def span(kind, lo, hi):
            return {"start": lo, "end": hi, "family": "pii", "type": REDACTION_CATEGORIES[kind][0]}

        words = "Read me the six digit code".split()
        self.assertEqual(
            tokens_text(redact_tokens(words, [span("email", 3, 4)], {"email": "mask"})),
            "Read me the six digit code",
        )
        words = "Write to maria at gmail dot com".split()
        self.assertEqual(
            tokens_text(redact_tokens(words, [span("email", 2, 7)], {"email": "mask"})),
            "Write to [EMAIL]",
        )
        # a number still being spoken stays masked; the same digits, finished and short, don't
        words = "Okay. It's eight two".split()
        self.assertEqual(
            tokens_text(redact_tokens(words, [span("phone", 2, 4)], {"phone": "mask"})),
            "Okay. It's [CODE]",
        )
        words = "It starts with zero x seven a.".split()
        self.assertEqual(
            tokens_text(redact_tokens(words, [span("phone", 3, 7)], {"phone": "mask"})),
            "It starts with zero x seven a.",
        )
        words = "Call 415 555 0199 please".split()
        self.assertEqual(
            tokens_text(redact_tokens(words, [span("phone", 1, 4)], {"phone": "mask"})),
            "Call [PHONE] please",
        )

    async def test_a_phone_number_stays_a_phone_number_with_code_rules(self):
        arc = self._processor(redact=True, mask_codes=True)
        down, _ = await run_test(
            arc,
            frames_to_send=[
                TranscriptionFrame(
                    text="My new number is 415 555 0199. Update it.", user_id="u", timestamp="t"
                )
            ],
        )
        text = [f.text for f in down if isinstance(f, TranscriptionFrame)][0]
        self.assertEqual(text, "My new number is [PHONE]. Update it.")

    async def test_per_word_read_outs_follow_each_word_and_revision(self):
        arc = self._processor(redact=True, per_word=True, known_pii={"name": ["Maria Lopez"]})
        down, _ = await run_test(
            arc,
            frames_to_send=[
                InterimTranscriptionFrame(text="This is your", user_id="u", timestamp="t"),
                InterimTranscriptionFrame(
                    text="This is your bank fraud", user_id="u", timestamp="t"
                ),
                InterimTranscriptionFrame(
                    text="This is your bank's fraud team Maria", user_id="u", timestamp="t"
                ),
                TranscriptionFrame(
                    text="This is your bank's fraud team Maria Lopez.", user_id="u", timestamp="t"
                ),
            ],
        )
        tags = [f for f in down if isinstance(f, ArcTagsFrame)]
        self.assertEqual([r["index"] for r in tags[0].word_readouts], [0, 1, 2])
        self.assertEqual([r["index"] for r in tags[1].word_readouts], [3, 4])
        # "bank" was revised to "bank's": pushed again from there
        self.assertEqual([r["index"] for r in tags[2].word_readouts], [3, 4, 5, 6])
        self.assertEqual([r["index"] for r in tags[3].word_readouts], [7])
        self.assertEqual(tags[2].word_readouts[-1]["word"], "[NAME]")
        for f in tags:
            for r in f.word_readouts:
                self.assertNotIn("text", r["current"])
                if (
                    f.final and r is f.word_readouts[-1]
                ):  # the closing word: the utterance's read-out
                    self.assertIn("safety", r["utterances"][0])
                    self.assertNotIn("text", r["utterances"][0])
                else:
                    self.assertIn("safety", r["current"])
        self.assertEqual(tags[3].text, "This is your bank's fraud team [NAME].")
        for f in down:
            for value in _strings(f):
                self.assertNotIn("Maria", value)

    def test_vault_needs_redaction(self):
        with self.assertRaises(ValueError):
            self._processor(vault=True)

    async def test_without_redaction_transcriptions_pass_unchanged(self):
        arc = self._processor()
        text = "My name is Maria Lopez."
        down, _ = await run_test(
            arc, frames_to_send=[TranscriptionFrame(text=text, user_id="u", timestamp="t")]
        )
        self.assertEqual(next(f for f in down if isinstance(f, TranscriptionFrame)).text, text)
        self.assertFalse(next(f for f in down if isinstance(f, ArcTagsFrame)).redacted)


if __name__ == "__main__":
    unittest.main()

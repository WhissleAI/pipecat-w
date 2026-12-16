"""Lulu's tone: picked from the call's state, sent to Flux as settings, never as words."""

import asyncio
import time
from types import SimpleNamespace

import pytest
from voice import CLEAR, GENTLE, HARD_NEWS, NORMAL, LuluVoice, choose, speed_for


def agent(
    route="normal", locked=False, level="verified", hard_news=False, valence=None, scam_story=False
):
    bank = SimpleNamespace(
        verify=SimpleNamespace(snapshot=lambda: {"level": level}),
        last_assist={"now": {"valence": valence}},
    )
    return SimpleNamespace(
        guard={"route": route},
        bank=SimpleNamespace(transfers_locked_until=time.time() + 60 * locked),
        bank_session=bank,
        hard_news=hard_news,
        scam_story=scam_story,
    )


NEG = {"tag": "affect.valence.neg", "p": 0.56}


@pytest.mark.parametrize("state, tone", [
    ({}, NORMAL),
    ({"route": "restrict"}, CLEAR),
    ({"route": "protect"}, CLEAR),
    ({"locked": True}, CLEAR),
    ({"level": "failed"}, CLEAR),
    ({"scam_story": True}, CLEAR),
    ({"hard_news": True}, GENTLE),
    ({"valence": NEG}, GENTLE),
    ({"valence": {**NEG, "p": 0.43}}, NORMAL),
    ({"valence": {"tag": "affect.valence.pos", "p": 0.9}}, NORMAL),
    ({"route": "care", "locked": True}, GENTLE),  # a person in crisis comes before the scam
    ({"route": "protect", "valence": NEG}, CLEAR),  # an upset victim still needs the warning clear
])  # fmt: skip
def test_the_call_decides_the_tone(state, tone):
    assert choose(agent(**state))[0] == tone


def test_before_the_first_turn_the_tone_is_normal():
    fresh = SimpleNamespace(
        guard=None,
        bank=SimpleNamespace(transfers_locked_until=0.0),
        bank_session=None,
        hard_news=False,
        scam_story=False,
    )
    assert choose(fresh) == (NORMAL, "")


def test_hard_news_words():
    assert all(
        map(
            HARD_NEWS.search, ("She's in the hospital.", "I just lost my job", "my dad passed away")
        )
    )
    assert not any(
        map(HARD_NEWS.search, ("I lost my card", "It ends in [CARD_1].", "I can't find the app"))
    )


def test_figures_are_slower_and_every_speed_is_one_flux_accepts():
    assert speed_for(NORMAL, "Your balance is $40,250.") < speed_for(NORMAL, "All done.")
    for tone in (NORMAL, CLEAR, GENTLE):
        for text in ("All done.", "It was $899."):
            speed = speed_for(tone, text)
            assert 0.5 <= speed <= 1.5 and round(speed * 100) % 5 == 0


def test_each_sentence_is_asked_for_in_its_own_tone_with_its_text_untouched():
    asked, tones = [], [NORMAL, GENTLE]

    class Content:
        async def iter_chunked(self, _n):
            yield b"\0\0" * 160

    class Response:
        status, content = 200, Content()

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_):
            pass

    class Session:
        def post(self, _url, *, params, json, headers):
            asked.append((json["text"], dict(params)["speed"], dict(params)["expressivity"]))
            return Response()

    async def say():
        voice = LuluVoice(
            api_key="test", aiohttp_session=Session(), sample_rate=16000, pick=lambda: tones.pop(0)
        )
        for text in ("All done.", "I'm so sorry."):
            async for _ in voice.run_tts(text, "c"):
                pass

    asyncio.run(say())
    assert asked == [("All done.", "1.0", "0"), ("I'm so sorry.", "0.95", "-1")]

"""Lulu's voice: Deepgram Flux, with Arc choosing the tone.

Flux has no emotion tags, and reads one aloud if it gets it. It has two dials instead:
``speed`` and ``expressivity`` (calm to animated). ``choose`` sets them from what this
computer already knows about the call: the guard's route, the account's state, and how the
caller's last words read. The language model has no say in it, and the reply's text is untouched.

Each sentence is its own request, so a tone can change between two sentences without
reopening a connection, and the page marks only words that were really spoken.
"""

import os
import re
import time
from dataclasses import dataclass

from pipecat.services.deepgram.flux.tts import DeepgramFluxHttpTTSService
from pipecat.services.speechmatics.tts import SpeechmaticsTTSService

VOICE = "flux-heather-en"
FIGURES_SLOWER = 0.1  # amounts, dates and numbers the caller may write down

#: Hard news, matched on this computer. Arc reads words, not the voice, and "She's in the
#: hospital" alone can read as positive, so these don't wait for its emotion head.
HARD_NEWS = re.compile(
    r"\b(?:hospital|hospice|funeral|passed away|died|dying|death|cancer|stroke|heart attack|accident|surgery|"
    r"lost (?:my|his|her|our) (?:job|home|house|husband|wife|mom|mum|mother|dad|father|son|daughter)|"
    r"can(?:'|’)?t (?:pay|afford)|scared|terrified|desperate|crying)\b",
    re.I,
)
NEGATIVE = 0.45  # Arc's valence.neg, when it is also the top reading


@dataclass(frozen=True)
class Tone:
    name: str
    speed: float = 1.0
    expressivity: int = 0  # -2 calm .. 2 animated; Deepgram validates only 0 for production


NORMAL = Tone("normal")
CLEAR = Tone("clear", speed=0.9)
GENTLE = Tone("gentle", speed=0.95, expressivity=-1)


def choose(agent) -> tuple[Tone, str]:
    """The tone for Lulu's next words, and why, from the call's state (``AgentSession``)."""
    guard = agent.guard or {}
    if guard.get("route") == "care":
        return GENTLE, "The caller may be in crisis"
    if agent.bank.transfers_locked_until > time.time():
        return CLEAR, "A scam was reported on this call"
    if guard.get("route") in ("restrict", "protect"):
        return CLEAR, "Warning signs on this call"
    if agent.scam_story:  # often a turn before the guard has enough signs to act
        return CLEAR, "The caller is describing a scam"
    bank = agent.bank_session
    if bank and bank.verify.snapshot()["level"] == "failed":
        return CLEAR, "The identity check failed"
    if agent.hard_news:
        return GENTLE, "The caller shared hard news"
    now = ((bank and bank.last_assist) or {}).get("now") or {}
    valence = now.get("valence") or {}
    if valence.get("tag") == "affect.valence.neg" and valence["p"] >= NEGATIVE:
        return GENTLE, "The caller sounds unhappy in Arc's reading"
    return NORMAL, ""


def speed_for(tone: Tone, text: str) -> float:
    """The tone's speed, slower when the sentence holds figures. Flux takes steps of 0.05."""
    return round(tone.speed - (FIGURES_SLOWER if re.search(r"\d", text) else 0), 2)


class LuluVoice(DeepgramFluxHttpTTSService):
    """Flux, asking ``pick`` for the tone as each sentence is about to be spoken."""

    def __init__(self, *, pick=lambda: NORMAL, **kwargs):
        super().__init__(**kwargs)
        self._pick = pick

    async def run_tts(self, text: str, context_id: str):
        tone = self._pick()
        self._settings.speed = speed_for(tone, text)
        self._settings.expressivity = tone.expressivity
        async for frame in super().run_tts(text, context_id):
            yield frame


def has_tones() -> bool:
    return bool(os.environ.get("DEEPGRAM_API_KEY"))


def lulu_voice(agent, session, sample_rate: int):
    """Lulu's voice for a live call. Without a Deepgram key: one Speechmatics voice, no tones."""
    voice = os.environ.get("AGENT_VOICE", "")
    if has_tones():
        return LuluVoice(
            api_key=os.environ["DEEPGRAM_API_KEY"],
            aiohttp_session=session,
            sample_rate=sample_rate,
            pick=lambda: choose(agent)[0],
            settings=LuluVoice.Settings(voice=voice if voice.startswith("flux-") else VOICE),
        )
    return SpeechmaticsTTSService(
        api_key=os.environ["SPEECHMATICS_API_KEY"],
        aiohttp_session=session,
        sample_rate=sample_rate,
        settings=SpeechmaticsTTSService.Settings(
            voice=voice if voice and not voice.startswith("flux-") else "sarah"
        ),
    )

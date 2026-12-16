"""A live call with the bank's guarded voice agent, from the browser's microphone.

    mic ──▶ websocket transport ──▶ [Speechmatics STT] ──▶ ArcTaggerProcessor (redact) ──▶ PageSink
        ──▶ user aggregator ──▶ [Qwen LLM] ──▶ [Deepgram Flux TTS] ──▶ websocket transport ──▶ speaker

Arc Tagger stands between the words and the agent: the LLM's context is built from the
redacted transcriptions only, and each user turn carries Arc's read-out of it (intent, act,
emotion) as perception, so the agent can act on it.
"""

import array
import asyncio
import json
import math
import os
import time
from collections.abc import Awaitable, Callable
from typing import Any

import aiohttp
from agent import AGENT_PROMPT, CLAIMS, POLICIES, AgentSession, MockBank
from bank.linker import load_profile
from bank.reply_check import ReplyCheck, agent_facts, correction
from fastapi import WebSocket
from loguru import logger
from outcome import outcome
from turn_guard import TurnGuard, load_arc_guard
from voice import choose, has_tones, lulu_voice

from pipecat.frames.frames import (
    ErrorFrame,
    Frame,
    InputAudioRawFrame,
    InterimTranscriptionFrame,
    InterruptionFrame,
    LLMFullResponseEndFrame,
    LLMMessagesAppendFrame,
    LLMRunFrame,
    OutputAudioRawFrame,
    TranscriptionFrame,
    TTSStoppedFrame,
    TTSTextFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import LLMContextAggregatorPair
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.serializers.base_serializer import FrameSerializer
from pipecat.services.speechmatics.stt import SpeechmaticsSTTService, TurnDetectionMode
from pipecat.services.whissle.arc_tagger import (
    ArcTagger,
    ArcTaggerLibrary,
    ArcTaggerProcessor,
    find_arctag_library,
)
from pipecat.transports.websocket.fastapi import FastAPIWebsocketParams, FastAPIWebsocketTransport
from pipecat.workers.runner import WorkerRunner

Send = Callable[[dict], Awaitable[None]]
RATE = 16000

#: Qwen on Alibaba Cloud Model Studio: a fast model, no reasoning pass (the answer is spoken).
QWEN_MODEL = "qwen3.8-flash"


class PcmSerializer(FrameSerializer):
    """The page's wire format: binary messages are 16 kHz mono PCM16, both ways.

    An interruption is sent as the text ``{"type": "interrupt"}``, so the page drops
    the agent audio it has queued.
    """

    def __init__(self):
        super().__init__(
            FrameSerializer.InputParams(audio_in_sample_rate=RATE, audio_out_sample_rate=RATE)
        )

    async def serialize(self, frame: Frame) -> list[str | bytes]:
        if isinstance(frame, OutputAudioRawFrame):
            return [await self._resample_audio_out(frame)]
        if isinstance(frame, InterruptionFrame):
            return [json.dumps({"type": "interrupt"})]
        return []

    async def deserialize(self, data: str | bytes) -> list[Frame]:
        if isinstance(data, bytes) and data:
            audio = await self._resample_audio_in(data)
            return [InputAudioRawFrame(audio=audio, sample_rate=self._sample_rate, num_channels=1)]
        return []


class CallStats:
    """Counts and levels for one call, logged and shown on the page; never any text."""

    def __init__(self, send: Send):
        self._send = send
        self.audio_s = 0.0
        self.peak_db = -120.0
        self.interim = self.final = self.replies = self.errors = 0
        self.arc_words = lambda: 0
        self._last = time.monotonic()
        self._window_peak = -120.0

    def audio(self, pcm: bytes, rate: int):
        self.audio_s += len(pcm) / 2 / rate
        samples = array.array("h", pcm[: len(pcm) // 2 * 2])
        if samples:
            rms = math.sqrt(sum(x * x for x in samples) / len(samples)) / 32768
            db = 20 * math.log10(rms) if rms > 0 else -120.0
            self._window_peak = max(self._window_peak, db)

    async def tick(self, force: bool = False):
        now = time.monotonic()
        if not force and now - self._last < 3:
            return
        self._last = now
        self.peak_db, self._window_peak = self._window_peak, -120.0
        line = (
            f"live: mic {self.audio_s:.1f}s in, loudest {self.peak_db:.0f} dBFS (3 s); "
            f"STT {self.interim} interim / {self.final} final; agent replies {self.replies}; "
            f"Arc stream {self.arc_words()} agent words in context; errors {self.errors}"
        )
        logger.info(line)
        await self._send(
            {
                "type": "live_stats",
                "audio_s": round(self.audio_s, 1),
                "peak_db": round(self.peak_db),
                "interim": self.interim,
                "final": self.final,
                "replies": self.replies,
                "errors": self.errors,
            }
        )


class Probe(FrameProcessor):
    """Feeds the call's stats from one point of the pipeline."""

    def __init__(self, stats: CallStats, where: str, **kwargs):
        super().__init__(**kwargs)
        self._stats = stats
        self._where = where

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        st = self._stats
        if self._where == "mic" and isinstance(frame, InputAudioRawFrame):
            st.audio(frame.audio, frame.sample_rate)
            await st.tick()
        elif self._where == "stt":
            if isinstance(frame, InterimTranscriptionFrame):
                st.interim += 1
            elif isinstance(frame, TranscriptionFrame):
                st.final += 1
        elif self._where == "llm" and isinstance(frame, LLMFullResponseEndFrame):
            st.replies += 1
        if isinstance(frame, ErrorFrame):
            st.errors += 1
            logger.warning(f"live: {self._where}: {str(frame.error)[:160]}")
        await self.push_frame(frame, direction)


class AgentWords(FrameProcessor):
    """Shows the agent's words on the page as they are spoken, and feeds them to Arc.

    What the caller heard goes into the caller's Arc stream as context (``add_context``)
    when the agent stops or is cut off, so Arc's state runs through the whole dialogue.
    """

    def __init__(
        self,
        send: Send,
        arc: ArcTaggerProcessor | None = None,
        agent: AgentSession | None = None,
        correct: Callable[[str], Awaitable[None]] | None = None,
        checker: ReplyCheck | None = None,
        tones: bool = False,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self._send = send
        self._arc = arc
        self._agent = agent
        self._correct = correct
        self._spoken: list[str] = []
        self._checker = checker
        self._tones = tones and agent is not None  # show the tone Arc picked for each reply
        self._toned = False  # this reply's tone is on the page
        self._sentence: list[str] = []  # spoken words not checked yet
        self._words = 0  # words shown this call: where a sentence sits on the page
        self._checks: list = []

    def _check(self, text: str = "", end: bool = False):
        """Check each sentence as it starts to be spoken; the speech doesn't wait for it."""
        if not self._checker or not self._agent:
            return
        words = text.split()
        for i, w in enumerate(words):
            self._words += 1
            self._sentence.append(w)
            if w.rstrip("\"'”)").endswith((".", "?", "!")):
                self._close_sentence()
        if end and self._sentence:
            self._close_sentence()

    def _close_sentence(self):
        sentence, self._sentence = self._sentence, []
        at = self._words - len(sentence)
        facts = agent_facts(
            self._agent, self._checker.profile, POLICIES
        )  # what was true when it was said
        self._checks.append(self.create_task(self._verify(sentence, at, facts)))

    async def _verify(self, sentence: list[str], at: int, facts):
        try:
            items = await self._checker.check(" ".join(sentence), facts)
            if any(i["state"] == "stop" and i["kind"] == "action" for i in items):
                await asyncio.sleep(
                    1.5
                )  # "I'm freezing your card now": the tool call comes with the words
                facts = agent_facts(self._agent, self._checker.profile, POLICIES)
                items = await self._checker.check(" ".join(sentence), facts)
        except Exception as e:  # a failed check leaves the sentence uncoloured
            logger.warning(f"reply check failed: {e}")
            return []
        if items:
            await self._send(
                {
                    "type": "reply_check",
                    "target": "lulu",
                    "items": [{**i, "start": i["start"] + at, "end": i["end"] + at} for i in items],
                }
            )
        return items

    async def _flush(self):
        self._toned = False
        if not self._spoken:
            return
        text, self._spoken = " ".join(self._spoken), []
        if self._arc:
            await self._arc.add_context(text, speaker="agent")
        bank = getattr(self._agent, "bank_session", None)
        if bank:  # "the last four of your card?" tells the linker what the next digits are
            bank.on_agent(text)
        # action integrity: a claimed action must have its tool call behind it
        fix = await self._agent.check_reply(text) if self._agent else None
        self._check(end=True)
        checks, self._checks = self._checks, []
        found = [i for items in await asyncio.gather(*checks) for i in items]
        fix = fix or correction(found)
        if fix and self._correct:
            await self._correct(fix)

    async def _show_tone(self):
        if self._tones and not self._toned:
            self._toned = True
            tone, why = choose(self._agent)
            await self._send({"type": "voice_tone", "tone": tone.name, "why": why})

    async def on_words(self, text: str):
        self._spoken.append(text)
        await self._send({"type": "live_agent_text", "text": text})
        self._check(text)

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, TTSTextFrame):
            await self._show_tone()
            await self.on_words(frame.text)
        elif isinstance(frame, TTSStoppedFrame):
            await self._flush()
        elif isinstance(frame, InterruptionFrame):
            await self._flush()  # only what was spoken before the cut
            await self._send({"type": "live_agent_interrupted"})
        await self.push_frame(frame, direction)


async def run_live_call(
    socket: WebSocket,
    *,
    send: Send,
    make_sink: Callable[[], Any],
    arc_kwargs: dict[str, Any],
    bank: MockBank,
    on_agent: Callable[[AgentSession], None] = lambda _a: None,
):
    """Run one live call on ``socket`` until the page hangs up."""
    transport = FastAPIWebsocketTransport(
        websocket=socket,
        params=FastAPIWebsocketParams(
            audio_in_enabled=True,
            audio_out_enabled=True,
            audio_in_sample_rate=RATE,
            audio_out_sample_rate=RATE,
            serializer=PcmSerializer(),
        ),
    )
    async with aiohttp.ClientSession() as session:
        stt = speech_to_text()
        arc = ArcTaggerProcessor(**arc_kwargs)
        agent = AgentSession(bank, arc.vault, send)
        on_agent(agent)
        sink = await make_sink(arc)
        # Lulu's replies are read by an Arc handle of their own: the caller's stream stays the caller's
        reader = await asyncio.to_thread(
            ArcTagger,
            ArcTaggerLibrary(find_arctag_library(arc_kwargs.get("lib_path"))),
            arc_kwargs["model_dir"],
            options={"domain": "talk"},
        )
        known = {
            c: [t.lower().split() for t in terms]
            for c, terms in (arc_kwargs.get("known_pii") or {}).items()
        }
        checker = ReplyCheck(load_profile(), reader, known, CLAIMS)
        agent.bank_session = getattr(
            sink, "bank", None
        )  # search_help opens account articles once verified
        llm = _llm(AGENT_PROMPT)
        tts = lulu_voice(agent, session, RATE)
        context = LLMContext(tools=agent.tools())
        user_aggregator, assistant_aggregator = LLMContextAggregatorPair(context)
        guard = TurnGuard(
            agent, arc, send, adapter=load_arc_guard(), bank=getattr(sink, "bank", None)
        )

        async def correct(fix: str):
            await worker.queue_frame(
                LLMMessagesAppendFrame(messages=[{"role": "user", "content": fix}], run_llm=True)
            )

        stats = CallStats(send)
        stats.arc_words = lambda: arc.context_words
        pipeline = Pipeline(
            [
                transport.input(),
                Probe(stats, "mic"),
                stt,
                Probe(stats, "stt"),
                arc,  # the redaction boundary: everything after it is redacted
                sink,
                guard,  # the guard graph: which tools Lulu sees this turn, and why
                user_aggregator,
                llm,
                Probe(stats, "llm"),
                tts,
                AgentWords(send, arc, agent, correct, checker, tones=has_tones()),
                transport.output(),
                assistant_aggregator,
            ]
        )
        worker = PipelineWorker(
            pipeline,
            params=PipelineParams(
                audio_in_sample_rate=RATE,
                audio_out_sample_rate=RATE,
                enable_expressive_conversation=True,
            ),
            idle_timeout_secs=None,
        )
        runner = WorkerRunner(handle_sigint=False)

        @transport.event_handler("on_client_connected")
        async def on_connected(_transport, _client):
            await send({"type": "call_started", "mode": "live"})
            context.add_message(
                {
                    "role": "user",
                    "content": "(The call just connected. Greet me in one short sentence.)",
                }
            )
            await worker.queue_frames([LLMRunFrame()])

        @transport.event_handler("on_client_disconnected")
        async def on_disconnected(_transport, _client):
            await runner.cancel()

        await runner.add_workers(worker)
        logger.info("Live call started")
        try:
            await runner.run()
        finally:
            reader.close()
        await stats.tick(force=True)
        await send(outcome(agent))
        logger.info("Live call ended")


def speech_to_text(own_turns: bool = True) -> SpeechmaticsSTTService:
    """One speaker's words as they are spoken. The service hears where each turn ends, or
    (``own_turns=False``) a voice detector in the pipeline tells it."""
    vocab = [
        SpeechmaticsSTTService.AdditionalVocabEntry(content=w)
        for w in ("Lulu", "Harborview", "ElectroHub")
    ]
    return SpeechmaticsSTTService(
        api_key=os.environ["SPEECHMATICS_API_KEY"],
        sample_rate=RATE,
        settings=SpeechmaticsSTTService.Settings(
            model=SpeechmaticsSTTService.Model.LINDEN_1,
            turn_detection_mode=TurnDetectionMode.VAD if own_turns else TurnDetectionMode.EXTERNAL,
            enable_partials=True,
            additional_vocab=vocab,
        ),
    )


def llm_provider() -> str | None:
    """``qwen`` (DASHSCOPE_API_KEY), ``gemini`` (GOOGLE_API_KEY) or None: no key, no calls."""
    if os.environ.get("DASHSCOPE_API_KEY"):
        return "qwen"
    return (
        "gemini" if os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY") else None
    )


def _llm(prompt: str, temperature: float | None = None):
    model = os.environ.get("AGENT_MODEL")
    if os.environ.get("DASHSCOPE_API_KEY"):
        from pipecat.services.qwen.llm import QwenLLMService

        return QwenLLMService(
            api_key=os.environ["DASHSCOPE_API_KEY"],
            base_url=os.environ.get("DASHSCOPE_BASE_URL")
            or "https://dashscope-intl.aliyuncs.com/compatible-mode/v1",
            settings=QwenLLMService.Settings(
                model=model or QWEN_MODEL,
                system_instruction=prompt,
                max_tokens=200,
                **({} if temperature is None else {"temperature": temperature}),
                extra={"extra_body": {"enable_thinking": False}},
            ),
        )
    from pipecat.services.google.llm import GoogleLLMService

    key = os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")
    if not key:
        raise RuntimeError("A live call needs an LLM: set DASHSCOPE_API_KEY (or GOOGLE_API_KEY)")
    return GoogleLLMService(
        api_key=key,
        settings=GoogleLLMService.Settings(
            system_instruction=prompt, **({"model": model} if model else {})
        ),
    )

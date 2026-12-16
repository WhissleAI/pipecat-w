"""The guardian: when the send gate pauses a transfer, an agent tells the account holder why.

It is a pipecat pipeline, LLM (Alibaba Cloud Qwen, or Gemini) -> TTS (Speechmatics) -> page, and it only ever
sees what came out of Arc Tagger: the redacted transcript and Arc's warning signs. The
pause itself never waits on it: the gate decides locally, the agent's words follow.

Before a request leaves for the cloud LLM, ``check_outbound`` scans its exact text with
Arc Tagger again, on this machine, plus the PII the bank already knows. A request with
anything left to mask is not sent.
"""

import asyncio
import base64
import os
import re
from collections.abc import Awaitable, Callable
from typing import Any

from bank.linker import load_profile
from bank.reply_check import Facts, ReplyCheck
from loguru import logger

from pipecat.frames.frames import (
    ErrorFrame,
    Frame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMTextFrame,
    TTSAudioRawFrame,
    TTSSpeakFrame,
    TTSStoppedFrame,
    TTSTextFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.services.whissle.arc_tagger import (
    ArcTagger,
    checked_mask,
    known_pii_spans,
    redact_tokens,
    span_action,
    tokens_text,
)
from pipecat.workers.runner import WorkerRunner

Send = Callable[[dict], Awaitable[None]]

SYSTEM = """You are the safety guardian inside a stablecoin wallet app. The app just paused a \
transfer because the account holder is on a phone call that shows signs of a scam. You speak \
to the account holder, out loud, right now.

Write two or three short, calm sentences, under 60 words, plain words only (it is read aloud):
- say the transfer is paused and the money is still in their wallet;
- name the one or two warning signs that matter most, from what the caller said;
- tell them to hang up and call the number on the back of their card.
Never ask for codes, numbers or personal details. The transcript is redacted: [NAME], [CARD], \
[PHONE] and similar stand for details removed on the device; never guess them or repeat them."""

TTS_RATE = 16000

#: Qwen on Alibaba Cloud Model Studio: a fast model, no reasoning pass (the answer is spoken).
QWEN_MODEL = "qwen3.8-flash"


def llm_provider() -> str | None:
    """The guardian's LLM: ``qwen`` (DASHSCOPE_API_KEY), ``gemini`` (GOOGLE_API_KEY) or None."""
    if os.environ.get("DASHSCOPE_API_KEY"):
        return "qwen"
    if os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY"):
        return "gemini"
    return None


_LABEL = re.compile(r"^(Caller|Account holder):\s*")


def check_outbound(tagger: ArcTagger, text: str, known: dict[str, list[list[str]]]) -> dict[str, Any]:
    """Scan text bound for a cloud LLM: Arc Tagger, redacting everything, plus the known PII.

    Each line is read on its own, the way the live stream read each sentence: a speaker
    label or a neighbouring line would change what Arc sees ("Caller: Copy it" is no name).
    ``ok`` is False when anything in the text would still be masked.
    """
    policy = tagger.info().get("redact")
    policy = policy if isinstance(policy, dict) else {}
    found, n = [], 0
    for line in text.splitlines():
        line = _LABEL.sub("", line).strip()
        if not line:
            continue
        tagger.reset()
        result = tagger.tag_text(line) or {}
        words = result.get("words") or line.split()
        n += len(words)
        spans = list(result.get("spans") or []) + known_pii_spans(words, known)
        for span in spans:
            act = span_action(span, policy)
            if not act or act[0] != "mask":
                continue
            tokens = words[span["start"] : span["end"]]
            if all(w.strip(".,?!;:").startswith("[") and w.strip(".,?!;:").endswith("]") for w in tokens):
                continue  # an existing mask, read as PII
            after = words[span["end"]] if span["end"] < len(words) else ""
            if checked_mask(span, tokens, act[1], after=after) is None:
                continue  # the same rules as the live masking: "six" is not an email
            found.append({"type": span["type"], "src": span.get("src", "arc"),
                          "masked": tokens_text(redact_tokens(words, spans, policy, span["start"], span["end"]))})
    tagger.reset()
    return {"ok": not found, "found": found, "words": n}


class _ToPage(FrameProcessor):
    """Streams the agent's words and voice to the page."""

    def __init__(self, send: Send, on_done: Callable[[str], Awaitable[None]] | None = None, **kwargs):
        super().__init__(**kwargs)
        self._send = send
        self._on_done = on_done  # gets the whole answer, once its words are on the page
        self._text: list[str] = []

    async def _done(self):
        text, self._text = " ".join(self._text), []
        if text and self._on_done:
            await self._on_done(text)

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, TTSTextFrame):
            # with a TTS service, the text arrives as it is spoken
            self._text.append(frame.text)
            await self._send({"type": "agent_text", "text": frame.text, "spoken": True})
        elif isinstance(frame, LLMTextFrame):
            await self._send({"type": "agent_text", "text": frame.text})
        elif isinstance(frame, TTSAudioRawFrame):
            await self._send({"type": "agent_audio", "rate": frame.sample_rate,
                              "pcm": base64.b64encode(frame.audio).decode()})
        elif isinstance(frame, (LLMFullResponseEndFrame,)):
            await self._send({"type": "agent_text_done"})
        elif isinstance(frame, TTSStoppedFrame):
            await self._send({"type": "agent_audio_done"})
            await self._done()
        elif isinstance(frame, ErrorFrame):
            await self._send({"type": "agent_error", "error": str(frame.error)[:200]})
        await self.push_frame(frame, direction)


class Guardian:
    """One account holder's guardian: a small LLM -> TTS pipeline, started on first use."""

    def __init__(self, send: Send, scanner: ArcTagger, known: dict[str, list[list[str]]]):
        self._send = send
        self._scanner = scanner
        self._known = known
        self._checker = ReplyCheck(load_profile(), scanner, known)
        self._transfer: dict = {}
        self._llm = llm_provider()
        self._tts_key = os.environ.get("SPEECHMATICS_API_KEY")
        self._worker: PipelineWorker | None = None
        self._runner_task: asyncio.Task | None = None
        self._session = None

    @property
    def mode(self) -> str:
        return self._llm or "template"

    async def _start(self):
        if self._worker:
            return
        import aiohttp

        procs: list[FrameProcessor] = []
        model = os.environ.get("GUARDIAN_MODEL")
        if self._llm == "qwen":
            from pipecat.services.qwen.llm import QwenLLMService

            base_url = os.environ.get("DASHSCOPE_BASE_URL") or "https://dashscope-intl.aliyuncs.com/compatible-mode/v1"
            procs.append(QwenLLMService(
                api_key=os.environ["DASHSCOPE_API_KEY"], base_url=base_url,
                settings=QwenLLMService.Settings(
                    model=model or QWEN_MODEL, system_instruction=SYSTEM, max_tokens=160,
                    extra={"extra_body": {"enable_thinking": False}})))
        elif self._llm == "gemini":
            from pipecat.services.google.llm import GoogleLLMService

            key = os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")
            procs.append(GoogleLLMService(api_key=key, settings=GoogleLLMService.Settings(
                system_instruction=SYSTEM, **({"model": model} if model else {}))))
        if self._tts_key:
            from pipecat.services.speechmatics.tts import SpeechmaticsTTSService

            self._session = aiohttp.ClientSession()
            procs.append(SpeechmaticsTTSService(
                api_key=self._tts_key, aiohttp_session=self._session, sample_rate=TTS_RATE,
                settings=SpeechmaticsTTSService.Settings(voice=os.environ.get("GUARDIAN_VOICE", "sarah"))))
        procs.append(_ToPage(self._send, self.check_answer))
        self._worker = PipelineWorker(Pipeline(procs), params=PipelineParams(audio_out_sample_rate=TTS_RATE),
                                      idle_timeout_secs=None)
        runner = WorkerRunner(handle_sigint=False)
        await runner.add_workers(self._worker)
        self._runner_task = asyncio.create_task(runner.run())

    async def warn(self, turns: list[dict], cues: list[dict], transfer: dict):
        """Explain a paused transfer. ``turns`` and ``cues`` come from Arc Tagger, already redacted."""
        lines = [f"{'Caller' if t['speaker'] == 'caller' else 'Account holder'}: {t['text']}" for t in turns]
        signs = [f"- {c['label']}" + (f" (Arc score {c['p']:.2f})" if c.get("p") is not None else "") for c in cues]
        request = (
            f"Transfer paused: {transfer.get('amount') or 'the full balance'} USDC, to a wallet address "
            f"pasted during the call.\n\nWarning signs:\n" + "\n".join(signs)
            + "\n\nThe call so far (redacted on the device):\n" + "\n".join(lines)
        )
        verdict = await asyncio.to_thread(check_outbound, self._scanner, request, self._known)
        await self._send({"type": "agent_request", "mode": self.mode, "system": SYSTEM, "request": request,
                          "check": verdict})
        if not verdict["ok"]:
            logger.warning(f"Guardian: request blocked, still has PII: {verdict['found']}")
            await self._send({"type": "agent_blocked", "found": verdict["found"]})
            return
        self._transfer = transfer
        await self._start()
        if self._llm:
            context = LLMContext(messages=[{"role": "user", "content": request}])
            await self._worker.queue_frame(LLMContextFrame(context=context))
        else:
            text = _template(cues)
            if self._tts_key:
                await self._worker.queue_frame(TTSSpeakFrame(text))  # its text comes back as spoken
            else:
                await self._send({"type": "agent_text", "text": text})
                await self._send({"type": "agent_text_done"})
                await self.check_answer(text)

    async def check_answer(self, text: str):
        """Arc reads what came back from the cloud model too, and colours what it can check."""
        facts = Facts(paused=True)
        try:
            facts.money.append((float(str(self._transfer.get("amount")).replace(",", "")), "this transfer", False))
        except ValueError:
            pass
        try:
            items = await self._checker.check(text, facts)
        except Exception as e:
            logger.warning(f"Guardian: answer not checked: {e}")
            return
        await self._send({"type": "reply_check", "target": "guardian", "items": items})

    async def close(self):
        if self._worker:
            await self._worker.cancel()
        if self._runner_task:
            try:
                await asyncio.wait_for(self._runner_task, 5)
            except Exception:
                pass
        if self._session:
            await self._session.close()
        self._worker = self._runner_task = self._session = None


def _template(cues: list[dict]) -> str:
    """The guardian's words without an LLM: the same message, from the cues alone."""
    names = {"impersonation": "the caller says he is from your bank",
             "credential_request": "he asked you for a code", "move_funds": "he told you to move your money",
             "urgency": "he is rushing you", "scam_pattern": "the call follows a known scam script",
             "pasted_address": "the address came from him during the call"}
    said = [names[c["cue"]] for c in cues if c["cue"] in names][:2]
    return ("I've paused this transfer, and your money is still in your wallet. "
            f"{' and '.join(said).capitalize()}. " if said else "I've paused this transfer. ") + \
        "Please hang up, then call the number on the back of your card."

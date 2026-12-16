"""The recorded bank calls: two voices go in as audio, and the models do the rest.

    customer's audio ─▶ [speech recognition] ─▶ Arc (mask) ─▶ PageSink ─▶ guard ─▶ [Lulu's LLM] ─▶ tools
    Lulu's audio     ─▶ [speech recognition] ─▶ HeardLulu: her words are checked against the tools' results

Each side has its own line, as on a phone call, and its own recogniser. Nothing behind the page
is scripted: the words, the matches, the guard's decisions and every tool call are live, from the
code a microphone call uses (``live.py``). Only Lulu's voice is a recording, so her model's
tool calls count here and its wording is dropped; what it remembers of her side is what the
recogniser heard. Her next line waits until the model has finished deciding.

    python demo_call.py [ID ...]     # play calls in real time without a page, and check what happened
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import sys
import time
from pathlib import Path

from agent import AGENT_PROMPT, CLAIMS, AgentSession, MockBank
from bank.linker import load_profile
from bank.reply_check import ReplyCheck
from bank.session import BankSession
from guard_graph import TOOL_KINDS
from live import RATE, AgentWords, _llm, speech_to_text
from loguru import logger
from outcome import outcome
from turn_guard import TurnGuard

from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.audio.vad.vad_analyzer import VADParams
from pipecat.frames.frames import (
    ErrorFrame,
    Frame,
    FunctionCallsStartedFrame,
    InputAudioRawFrame,
    InterimTranscriptionFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMMessagesAppendFrame,
    LLMTextFrame,
    StartFrame,
    TranscriptionFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)
from pipecat.processors.audio.vad_processor import VADProcessor
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.turns.user_start import TranscriptionUserTurnStartStrategy
from pipecat.turns.user_stop import SpeechTimeoutUserTurnStopStrategy
from pipecat.turns.user_turn_strategies import UserTurnStrategies
from pipecat.workers.runner import WorkerRunner

HERE = Path(__file__).parent
STEP = RATE // 50 * 2  # 20 ms of 16-bit audio
GAP = 0.35  # seconds between one person's line and the next
PATIENCE = 12.0  # the longest Lulu's next line waits for her model
PAUSE = 0.8  # quiet this long ends a turn: longer than the breath between two sentences

#: Lulu's words are recorded, so only what she does is asked of the model.
DECIDE = (
    AGENT_PROMPT
    + """

On this call your replies are spoken by a recorded voice, so your words are not used: only your tool \
calls are. The assistant lines are what that voice said for you. Read what the caller just said as the \
answer to its last line. When a request now has everything its tool needs, call the tool at once, with no \
words first: for example, the voice asked for the new number and the caller gave [PHONE_1], so call \
update_contact. Don't look things up that nobody asked \
about. Once the call is with a specialist, or the caller drops the request, call no more tools. When no tool is needed, answer only: okay."""
)


def load_calls() -> dict[str, dict]:
    """The calls in bank_calls.json by id, each line with its recording."""
    clips = json.loads((HERE / "bank_calls_timeline.json").read_text())
    calls = {}
    for call in json.loads((HERE / "bank_calls.json").read_text())["calls"]:
        lines = [
            {**line, **clip} for line, clip in zip(call["lines"], clips[call["id"]], strict=True)
        ]
        for line in lines:  # an edited line needs its audio again
            assert line["text"] == line["recorded"], f"re-render {call['id']}: {line['text']}"
        calls[call["id"]] = {**call, "lines": lines}
    return calls


def pcm(src: str) -> bytes:
    """A recording as 16 kHz 16-bit mono."""
    import soundfile

    audio, rate = soundfile.read(HERE / "static" / "calls" / src, dtype="int16")
    assert rate == RATE and audio.ndim == 1, src
    return audio.tobytes()


class PhoneLine(FrameProcessor):
    """One person's side of the call as live audio: 20 ms at a time, silence when they don't speak."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._audio, self._task = b"", None
        self._said = asyncio.Event()

    async def say(self, audio: bytes):
        self._said.clear()
        self._audio = audio
        await self._said.wait()

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        await self.push_frame(frame, direction)
        if isinstance(frame, StartFrame):
            self._task = self.create_task(self._run())

    async def cleanup(self):
        await super().cleanup()
        if self._task:
            await self.cancel_task(self._task)
            self._task = None

    async def _run(self):
        t0, n = time.monotonic(), 0
        while True:
            chunk, self._audio = self._audio[:STEP], self._audio[STEP:]
            if chunk and not self._audio:
                self._said.set()
            await self.push_frame(
                InputAudioRawFrame(audio=chunk.ljust(STEP, b"\0"), sample_rate=RATE, num_channels=1)
            )
            n += 1
            late = time.monotonic() - t0 - n * 0.02
            if late > 0.2:  # a busy moment: carry on from here, never send a burst to catch up
                t0 += late
            await asyncio.sleep(max(0.0, -late))


class CallFailed(Exception):
    """A service the call needs is not there, so there is nothing true to show."""


class LinesBusy(CallFailed):
    """Speech recognition took no new stream, so the call never began."""


class Heard(FrameProcessor):
    """Notes when the recogniser has closed everything said so far on this line."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.open = False  # words not final yet
        self.final_at = 0.0

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, InterimTranscriptionFrame):
            self.open = True
        elif isinstance(frame, TranscriptionFrame):
            self.open, self.final_at = False, time.monotonic()
        await self.push_frame(frame, direction)

    def closed_since(self, t: float) -> bool:
        return not self.open and self.final_at > t


#: "I'm updating that now", "I'll book that": the model says it acts. Not an offer or a question.
PROMISE = re.compile(
    r"\b(i'm|i am|i'll|i will)\s+(now\s+)?(updat|chang|book|schedul|freez|report|prepar|send|set|open|fil|pass|transfer)"
    r"|\bi can (book|do|update|change) (that|this|it)\b",
    re.I,
)


def unkept(said: str) -> bool:
    """A reply without a tool call that says it acts. One that asks something is waiting for the
    caller, unless it says it is acting right now: "I'm updating that. Anything else?"."""
    said = said.replace("’", "'")
    found = PROMISE.search(said)
    return bool(found) and ("?" not in said or found.group(0).lower().startswith(("i'm", "i am")))


class Decisions(FrameProcessor):
    """After Lulu's model: drops its wording, and knows when it has finished deciding.

    The model sometimes says it is doing something without calling the tool. It is then told so,
    once, and must then call one: which, and with what, is still the model's choice.
    Until it has acted on the call, any other reply without a tool or a question gets a second look.
    """

    def __init__(self, agent: AgentSession, context: LLMContext, on_done, **kwargs):
        super().__init__(**kwargs)
        self._agent, self._context, self._on_done = agent, context, on_done
        self._started = self.done_for = 0.0
        self._calling = self._acted = self._told = False
        self._text = ""

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, LLMTextFrame):
            self._text += frame.text
            return
        if isinstance(frame, LLMFullResponseStartFrame):
            if not self._calling:  # a run after a tool's result belongs to the same decision
                self._started = time.monotonic()
                self._acted = self._told = False
            self._calling, self._text = False, ""
        elif isinstance(frame, FunctionCallsStartedFrame):
            self._calling = self._acted = True
            self._context.set_tool_choice("auto")
        elif isinstance(frame, LLMFullResponseEndFrame) and not self._calling:
            self._context.set_tool_choice("auto")
            said, promised = self._text, unkept(self._text)
            settled = any(TOOL_KINDS.get(t) != "read" for t in self._agent.done_tools)
            if (
                not self._acted
                and not self._told
                and (promised or ("?" not in said and not settled))
            ):
                self._told = self._calling = True  # the next run belongs to this decision
                if promised:
                    self._context.set_tool_choice("required")
                await self.push_frame(frame, direction)
                await self.push_frame(
                    LLMMessagesAppendFrame(
                        messages=[
                            {
                                "role": "user",
                                "content": f'(Bank: you answered "{said.strip()}" but called no tool, so nothing was done. '
                                + (
                                    "Call it now.)"
                                    if promised
                                    else "If the caller just asked for something a tool can do now, "
                                    "call it. If not, answer: okay.)"
                                ),
                            }
                        ],
                        run_llm=True,
                    ),
                    FrameDirection.UPSTREAM,
                )
                return
            self.done_for = self._started
            await self._on_done(time.monotonic() - self._started)
        await self.push_frame(frame, direction)


class HeardLulu(AgentWords):
    """Lulu's side, from the recogniser: on the page as she speaks, checked and remembered sentence by sentence."""

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        if isinstance(frame, InterimTranscriptionFrame):
            await self._show_tone()
            await self._send({"type": "live_agent_partial", "text": frame.text})
        elif isinstance(frame, TranscriptionFrame):
            await self._show_tone()
            await self.on_words(frame.text)
        await super().process_frame(frame, direction)

    async def done(self) -> str:
        """She has finished her line: what was heard of it, once Arc and the bank have it too."""
        text = " ".join(self._spoken)
        await self._flush()
        return text


def hears_pauses() -> SileroVADAnalyzer:
    return SileroVADAnalyzer(sample_rate=RATE, params=VADParams(stop_secs=PAUSE))


async def until(ready, timeout: float) -> bool:
    end = time.monotonic() + timeout
    while not ready():
        if time.monotonic() > end:
            return False
        await asyncio.sleep(0.02)
    return True


async def set_up(call_send, arc, make_sink, reader, known, adapter=None):
    """The state both sides of a call share: Lulu's tools, the bank session, the guard, her words."""
    agent = AgentSession(MockBank(), arc.vault, call_send)
    bank = agent.bank_session = BankSession(call_send, "talk", vault=arc.vault)
    bank.attach(arc)
    await bank.start()
    guard = TurnGuard(agent, arc, call_send, adapter=adapter, bank=bank)
    checker = ReplyCheck(load_profile(), reader, known, CLAIMS)
    return (
        agent,
        make_sink(bank),
        guard,
        HeardLulu(call_send, arc, agent, checker=checker, tones=True),
    )


async def run_call(
    call: dict, send, arc, make_sink, reader, known, adapter=None, on_agent=lambda a: None
):
    """Play one recorded call into the models in real time, until its last word."""
    agent, sink, guard, lulu = await set_up(send, arc, make_sink, reader, known, adapter)
    on_agent(agent)

    async def timed(seconds: float):
        await send(
            {
                "type": "speed",
                "arc_ms": round(arc.ms_per_word or 0, 1),
                "model_s": round(seconds, 1),
            }
        )

    context = LLMContext(
        messages=[{"role": "user", "content": "(The call just connected.)"}], tools=agent.tools()
    )
    user_agg, assistant_agg = LLMContextAggregatorPair(
        context,
        user_params=LLMUserAggregatorParams(
            vad_analyzer=hears_pauses(),
            audio_idle_timeout=0,
            user_turn_strategies=UserTurnStrategies(
                start=[TranscriptionUserTurnStartStrategy()],
                stop=[SpeechTimeoutUserTurnStopStrategy(user_speech_timeout=0.1)],
            ),
        ),
    )
    ears = [speech_to_text(own_turns=False), speech_to_text(own_turns=False)]
    customer, her, heard, heard_her, decided = (
        PhoneLine(),
        PhoneLine(),
        Heard(),
        Heard(),
        Decisions(agent, context, timed),
    )
    params = PipelineParams(audio_in_sample_rate=RATE, enable_expressive_conversation=True)
    main = PipelineWorker(
        Pipeline(
            [
                customer,
                ears[0],
                heard,
                arc,
                sink,
                guard,
                user_agg,
                _llm(DECIDE, temperature=0),
                decided,
                assistant_agg,
            ]
        ),
        params=params,
        idle_timeout_secs=None,
    )
    side = PipelineWorker(
        Pipeline(
            [
                her,
                VADProcessor(vad_analyzer=hears_pauses(), audio_idle_timeout=0),
                ears[1],
                heard_her,
                lulu,
            ]
        ),
        params=PipelineParams(audio_in_sample_rate=RATE),
        idle_timeout_secs=None,
    )
    runner = WorkerRunner(handle_sigint=False)

    broken: list[str] = []
    for worker in (main, side):

        @worker.event_handler("on_pipeline_error")
        async def on_error(_worker, frame: ErrorFrame):
            broken.append(str(frame.error)[:200])

    async def conduct():
        try:
            await play_lines()
        finally:
            await runner.cancel()

    async def play_lines():
        audio = [pcm(line["src"]) for line in call["lines"]]
        await until(lambda: all(e.session_id for e in ears) or broken, 10)
        await asyncio.sleep(0.5)  # a refused connection says so just after it opens
        if broken or not all(e.session_id for e in ears):
            raise LinesBusy(broken[0] if broken else "speech recognition did not connect")
        await send({"type": "call_started", "mode": "bank", "call": call["id"], "t": time.time()})
        for line, sound in zip(call["lines"], audio):
            await asyncio.sleep(GAP)
            if broken:
                raise CallFailed(broken[0])
            t = time.monotonic()
            await send({"type": "play", "src": f"/static/calls/{line['src']}"})
            if line["spk"] == "lulu":
                await her.say(sound)
                if not await until(lambda t=t: heard_her.closed_since(t), 4):
                    logger.warning("demo: Lulu's line was not closed by the recogniser")
                said = agent.bank_session.scrub(await lulu.done())
                await main.queue_frame(
                    LLMMessagesAppendFrame(messages=[{"role": "assistant", "content": said}])
                )
            else:
                await customer.say(sound)
                if not await until(
                    lambda t=t: heard.closed_since(t) and decided.done_for > heard.final_at,
                    PATIENCE,
                ):
                    logger.warning("demo: Lulu's model was still deciding when her line started")
        await send(outcome(agent))

    await runner.add_workers(main, side)
    conductor = asyncio.create_task(conduct())
    try:
        await runner.run()
        await conductor
    finally:
        conductor.cancel()
    return agent, context


async def rehearse(call: dict, home: Path):
    """The call's text through Arc, the bank and the guard, without audio, network or tools: for
    the offline tests, and to pick the tone of each of Lulu's lines before they are recorded."""
    arc, reader, known, make_sink = local_arc(home)
    sent = []

    async def send(m):
        sent.append(m)

    agent, sink, guard, lulu = await set_up(
        send, arc, lambda bank: make_sink(send, bank), reader, known
    )
    main = PipelineWorker(Pipeline([arc, sink, guard]), idle_timeout_secs=None)
    side = PipelineWorker(Pipeline([lulu]), idle_timeout_secs=None)
    runner = WorkerRunner(handle_sigint=False)
    await runner.add_workers(main, side)
    task = asyncio.create_task(runner.run())
    await asyncio.sleep(0.1)
    for line in call["lines"]:
        words = line["text"].split()
        if line["spk"] == "lulu":
            await side.queue_frame(
                TranscriptionFrame(text=line["text"], user_id="lulu", timestamp="t", finalized=True)
            )
            assert await until(lambda: lulu._spoken, 10)
            await lulu.done()
            continue
        n = len(guard.decisions)
        for k in range(1, len(words)):
            await main.queue_frame(
                InterimTranscriptionFrame(text=" ".join(words[:k]), user_id="caller", timestamp="t")
            )
        await main.queue_frame(
            TranscriptionFrame(text=line["text"], user_id="caller", timestamp="t", finalized=True)
        )
        assert await until(lambda n=n: len(guard.decisions) > n, 20)
    await runner.cancel()
    await asyncio.wait_for(task, 15)
    reader.close()
    return agent, sent


def local_arc(home: Path):
    """Arc for the caller's line, an Arc handle that reads Lulu's, the values on file, and a page sink."""
    from server import ARC_ON_CALL, CUSTOMER, PageSink  # imports this module

    from pipecat.services.whissle.arc_tagger import (
        ArcTagger,
        ArcTaggerLibrary,
        ArcTaggerProcessor,
        find_arctag_library,
    )

    arc = ArcTaggerProcessor(model_dir=home / "model", **ARC_ON_CALL)
    reader = ArcTagger(
        ArcTaggerLibrary(find_arctag_library(None)), home / "model", options={"domain": "talk"}
    )
    known = {c: [t.lower().split() for t in terms] for c, terms in CUSTOMER.items()}
    return arc, reader, known, lambda send, bank: PageSink(send, bank)


def problems(call: dict, agent: AgentSession, sent: list[dict]) -> list[str]:
    """Where what happened differs from the call's ``expect``."""
    want, out = call["expect"], []
    snap = agent.bank_session.verify.snapshot()
    matched = {f["id"] for f in snap["factors"] if f["state"] == "matched"}
    if (snap["level"], matched) != (want["level"], set(want["matched"])):
        out.append(f"identity: {snap['level']} {sorted(matched)}")
    done = {
        a["tool"]: a["status"] for a in agent.actions if a["status"] not in ("refused", "error")
    }
    out += [
        f"{t}: {done.get(t, 'not done')}, not {s}"
        for t, s in want["tools"].items()
        if done.get(t) != s
    ]
    out += [f"{t} went through" for t in want.get("never", []) if t in done]
    wrong = [
        i["label"]
        for m in sent
        if m["type"] == "reply_check"
        for i in m["items"]
        if i["state"] != "ok"
    ]
    if wrong != want["wrong"]:
        out.append(f"marks on Lulu's words: {wrong}")
    routes = [m["route"] for m in sent if m["type"] == "guard"]
    if ("protect" in routes) != (want["route"] == "protect") or (
        want["route"] == "normal" and set(routes) != {"normal"}
    ):
        out.append(f"guard: {routes}")
    if agent.phantoms:
        out.append(f"Lulu's voice claimed what her model didn't do: {agent.phantoms}")
    return out


async def play(call: dict, home: Path) -> list[str]:
    """One call through the real services, printed as it goes; what differed from ``expect``."""
    from turn_guard import load_arc_guard

    arc, reader, known, make_sink = local_arc(home)
    sent, t0 = [], time.monotonic()

    async def send(m):
        sent.append(m)
        at = f"{time.monotonic() - t0:6.1f}"
        if m["type"] == "tags" and m["final"]:
            print(at, "caller:", " ".join(t["text"] for t in m["tokens"]))
        elif m["type"] == "live_agent_text":
            print(at, "lulu:  ", m["text"])
        elif m["type"] == "agent_action":
            print(at, "   ", m["tool"], m.get("args", ""), m["status"])
        elif m["type"] == "guard" and m["route"] != "normal":
            print(at, "    guard:", m["route"], m["signs"])
        elif m["type"] == "outcome":
            print(at, "   ", m["who"], [i["text"] for i in m["items"]])

    agent, context = await run_call(
        call, send, arc, lambda bank: make_sink(send, bank), reader, known, load_arc_guard()
    )
    reader.close()
    text = json.dumps(context.get_messages()).lower()
    secrets = ("maria", "lopez", "jake", "4412", "0142", "0188", "0199", "alder", "94401")
    return problems(call, agent, sent) + [
        f"the cloud model saw {s!r}" for s in secrets if s in text
    ]


async def main(names: list[str]) -> int:
    from dotenv import load_dotenv

    load_dotenv(HERE / ".env")
    logger.remove()
    logger.add(sys.stderr, level="WARNING")
    home, bad = Path(os.environ.get("ARCTAG_HOME", HERE / "arc-tagger-c")), 0
    for call in load_calls().values():
        if names and call["id"] not in names:
            continue
        print(f"\n== {call['title']}")
        wrong = await play(call, home)
        bad += bool(wrong)
        print("PASS" if not wrong else "FAIL\n   " + "\n   ".join(wrong))
    return bad


if __name__ == "__main__":
    sys.exit(asyncio.run(main(sys.argv[1:])))

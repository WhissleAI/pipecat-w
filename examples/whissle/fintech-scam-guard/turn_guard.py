"""TurnGuard: the guard graph and the Arc Guard adapters, in the pipeline.

Sits after the redacting Arc Tagger and before the user aggregator:

- on every word (``ArcTagsFrame.word_readouts``, and Lulu's words via Arc's
  ``on_context``) it steps the Arc Guard adapters, when loaded, and sends their running
  outputs to the page; interim words that the STT revises are re-run from the state
  saved at the last good word;
- on every final caller turn it runs the guard graph (``guard_graph.decide``), shows
  the LLM only the tools the decision allows (``LLMSetToolsFrame``), puts the guidance
  in front of the caller's words, and tells the page why.

Everything it reads is redacted: Arc's scores, tags and masked tokens.
"""

import os
import sys
import time
from pathlib import Path
from typing import Any

from agent import AgentSession
from bank.assist import RX
from guard_graph import decide
from loguru import logger
from voice import HARD_NEWS

from pipecat.frames.frames import Frame, LLMSetToolsFrame, TranscriptionFrame
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.services.whissle.arc_tagger import ArcTaggerProcessor, ArcTagsFrame

#: shadow: the adapters run and are shown, and the log records what the guard
#: would have done with them, but only the caller's story decides. enforce: the adapters decide
#: too (default), and only when the artifact says it was released after evaluation.
MODE = os.environ.get("ARC_GUARD_MODE", "enforce")


def _rounded(out: dict | None) -> dict | None:
    """The adapter's output for the page and the graph: labels and 2-decimal scores only."""
    if not out:
        return out
    return {k: round(v, 2) if isinstance(v, float) else v for k, v in out.items()}


class AdapterStepper:
    """Steps an Arc Guard adapter over Arc's per-word read-outs, the same way on every call.

    A revised interim is re-run from the saved state after the word before it, so the
    adapter's running memory always matches the words Arc now holds.
    """

    def __init__(self, adapter):
        self.adapter = adapter
        self.out: dict | None = None
        self._snapshots: dict[int, object] = {}

    def step(self, readouts: list[dict], speaker: str, final: bool) -> list[dict]:
        first = readouts[0]["index"]
        prev = self._snapshots.get(first - 1)
        if first == 0:
            self.adapter.reset()
        elif prev is not None:
            self.adapter.restore(prev)
        for k in [i for i in self._snapshots if i >= first or i < first - 400]:
            del self._snapshots[k]  # revised words, and states too old to roll back to
        steps = []
        for j, r in enumerate(readouts):
            out = self.adapter.step(r, r["index"], speaker, final and j == len(readouts) - 1)
            self._snapshots[r["index"]] = self.adapter.snapshot()
            steps.append(
                {
                    "word": r.get("word", ""),
                    "scam": round(float(out.get("scam") or 0), 2),
                    "scam_on": bool(out.get("scam_on")),
                }
            )
            keep = (
                out
                if (out.get("flow") or out.get("distress"))
                else {"scam": out.get("scam"), "scam_on": out.get("scam_on")}
            )
            self.out = {**(self.out or {}), **keep}
        return steps


def adapter_released(guard) -> bool:
    meta = getattr(guard, "meta", None) or {}
    return bool(meta.get("released"))


def load_arc_guard():
    """The learned scam model, or None (the graph then goes by the caller's story alone).

    It is Arc Tagger's ``variants/bank-calls`` (needs onnxruntime), or an unpackaged training
    folder when ``ARC_GUARD_DIR`` names one.
    """
    home = Path(os.environ.get("ARCTAG_HOME", Path(__file__).parent / "arc-tagger-c"))
    variant = home / "variants" / "bank-calls"
    trained = os.environ.get("ARC_GUARD_DIR")
    code, model = (
        (Path(trained) / "runtime", Path(trained) / "artifacts")
        if trained
        else (variant, variant / "model")
    )
    if not code.exists() or not model.exists():
        return None
    if str(code) not in sys.path:
        sys.path.insert(0, str(code))
    try:
        if trained:
            from arc_guard import ArcGuard

            guard = ArcGuard.load(model)
        else:
            from arctag_bank_calls import BankCalls

            guard = BankCalls(model)
        logger.info(f"Learned scam model loaded from {model}")
        return guard
    except Exception as e:  # a broken model must not take the call down
        logger.warning(f"Learned scam model not loaded: {e}")
        return None


class TurnGuard(FrameProcessor):
    def __init__(
        self,
        agent: AgentSession,
        arc: ArcTaggerProcessor,
        send,
        adapter=None,
        mode: str | None = None,
        bank=None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self._agent = agent
        self._bank = (
            bank  # the call's BankSession: hears the route, gives Lulu value-free bank state
        )
        self._send = send
        self._adapter = adapter  # the learned scam model, or None
        mode = mode or MODE
        self.enforce = bool(adapter) and mode == "enforce" and adapter_released(adapter)
        if adapter and mode == "enforce" and not self.enforce:
            logger.warning(
                "Arc Guard adapters: enforce asked, but the artifact is not marked released: shadow only"
            )
        self._stepper = AdapterStepper(adapter) if adapter else None
        self._last_out: dict | None = None
        self._allowed: list[str] | None = None
        self.decisions: list[dict] = []
        self._agent.guard = None

        @arc.event_handler("on_context")
        async def _on_context(_arc, speaker, readouts):
            await self._step_words(readouts, speaker, final=True)

    # ---------- adapters, every word
    async def _step_words(self, readouts: list[dict], speaker: str | None, final: bool):
        if not self._adapter or not readouts:
            return
        steps = self._stepper.step(readouts, "agent" if speaker == "agent" else "caller", final)
        self._last_out = self._stepper.out
        if speaker != "agent":
            await self._send(
                {"type": "adapter", "steps": steps[-12:], "out": _rounded(self._last_out)}
            )

    # ---------- the graph, every caller turn
    async def _decide(self, frame: TranscriptionFrame) -> TranscriptionFrame:
        agent = self._agent
        agent.new_turn()
        locked = agent.bank.transfers_locked_until > time.time()
        told = self._bank.assist if self._bank else None
        signs, story = (told.scam_signs, told.scam_story) if told else ([], False)
        crisis = bool(RX["crisis"].search(frame.text or ""))
        agent.scam_story = story
        agent.hard_news = agent.hard_news or bool(HARD_NEWS.search(frame.text or ""))
        decision = decide(signs, self._last_out if self.enforce else None, locked, crisis, story)
        shadow = (
            decide(signs, self._last_out, locked, crisis, story)["route"]
            if self._last_out and not self.enforce
            else None
        )
        decision["shadow_route"] = shadow
        agent.guard = decision
        self.decisions.append(decision)
        if decision["allowed"] != self._allowed:
            self._allowed = decision["allowed"]
            tools = [t for t in agent.tools() if t.name in self._allowed]
            await self.push_frame(LLMSetToolsFrame(tools=tools))
        if self._bank:  # names Arc left unmasked are masked here, before anything reaches the model
            frame.text = self._bank.scrub(frame.text)
        if decision["guidance"]:
            frame.text = f"(Guard: {decision['guidance']}) {frame.text}"
        if self._bank:
            self._bank.on_guard(decision)
        note = (
            self._bank.llm_note() if self._bank else None
        )  # verification, links, next step: no values
        if note:
            frame.text = f"(Bank: {note}) {frame.text}"
        off = sorted(set(agent.tool_names()) - set(decision["allowed"]))
        logger.info(
            f"guard: {decision['route']} ({decision['level']}), {len(off)} tools off"
            + (f"; adapters (shadow) would: {shadow}" if shadow else "")
        )
        await self._send(
            {
                "type": "guard",
                "route": decision["route"],
                "level": decision["level"],
                "reasons": decision["reasons"],
                "signs": list(signs),
                "off": off,
                "flow": decision["flow"],
                "adapter": _rounded(self._last_out),
                "shadow_route": shadow,
                "adapter_mode": "enforce"
                if self.enforce
                else ("shadow" if self._adapter else "off"),
            }
        )
        return frame

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if direction == FrameDirection.DOWNSTREAM:
            if isinstance(frame, ArcTagsFrame):
                await self._step_words(frame.word_readouts, frame.speaker, frame.final)
            elif isinstance(frame, TranscriptionFrame):
                frame = await self._decide(frame)
        await self.push_frame(frame, direction)

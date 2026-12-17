"""TurnGuard: the guard graph, fed by Arc Tagger, in the pipeline.

Sits after the redacting Arc Tagger and before the user aggregator:

- on every word (``ArcTagsFrame.word_readouts``, and Lulu's words via Arc's ``on_context``) it
  reads Arc's running scam score for the call, and the cues behind it, and sends them to the page;
- on every final caller turn it runs the guard graph (``guard_graph.decide``), shows the LLM only
  the tools the decision allows (``LLMSetToolsFrame``), puts the guidance in front of the caller's
  words, saves why (``decision_log.py``) and tells the page.

One model does it all: the score is a tag of the same Arc Tagger that masks the words
(``safety.scam_call`` and ``safety.scam_cue``, from Arc Tagger 0.7). With an older model there
is no score, and the rules go by what the caller described. Everything read here is redacted.
"""

import os
import time
from collections import deque
from pathlib import Path

from agent import AgentSession
from bank.assist import RX
from guard_graph import decide
from loguru import logger
from voice import HARD_NEWS

from pipecat.frames.frames import Frame, LLMSetToolsFrame, TranscriptionFrame
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.services.whissle.arc_tagger import (
    ArcTaggerProcessor,
    ArcTagsFrame,
    find_arctag_model,
)

SCORE, CUE = "safety.scam_call", "safety.scam_cue"


def scam_score(readout: dict) -> dict | None:
    """Arc's scam score after one word: the score, its threshold, and the cues it is sure of."""
    ended = readout.get("utterances") or [{}]
    state = (readout.get("current") or ended[-1]).get("state") or {}
    tag = next(iter(state.get(SCORE) or []), None)
    if not tag:
        return None
    return {
        "scam": round(float(tag["p"]), 3),
        "threshold": round(float(tag["thr"]), 3),
        "on": bool(tag["on"]),
        "cues": [c["tag"].rsplit(".", 1)[-1] for c in state.get(CUE) or [] if c["on"]],
        "word": readout["index"],
    }


def demo_model(home: Path, choice: str | None = None) -> Path:
    """Arc's model for this demo: the one asked for (or ``$ARCTAG_MODEL``), else the banking model
    when the checkout has it, else the standard one, which has no scam score."""
    os.environ.setdefault("ARCTAG_HOME", str(home))
    if not (choice or os.environ.get("ARCTAG_MODEL")):
        choice = "banking" if (home / "models/banking/arctag_meta.json").is_file() else "standard"
    return find_arctag_model(choice)


class TurnGuard(FrameProcessor):
    def __init__(self, agent: AgentSession, arc: ArcTaggerProcessor, send, bank=None, **kwargs):
        super().__init__(**kwargs)
        self._agent = agent
        self._bank = (
            bank  # the call's BankSession: hears the route, gives Lulu value-free bank state
        )
        self._send = send
        self.score: dict | None = None  # Arc's latest
        self._recent: deque[dict] = deque(maxlen=2)  # its score at the caller's last two turns
        self._allowed: list[str] | None = None
        self.decisions: list[dict] = []
        self._agent.guard = None

        @arc.event_handler("on_context")
        async def _on_context(_arc, speaker, readouts):
            await self._read(readouts, speaker)

    # ---------- every word
    async def _read(self, readouts: list[dict], speaker: str | None):
        scores = [s for s in map(scam_score, readouts) if s]
        if not scores:
            return
        self.score = scores[-1]
        if speaker != "agent":
            await self._send({"type": "scam_score", **self.score})

    def _held(self) -> dict | None:
        """The higher of this turn's score and the last one's. A caller giving their name and card in
        the middle of a scam dips the score for that one turn, just before a payment; a false alarm
        clears a turn later. (What the caller described never expires: ``bank/assist.py``.)"""
        return max(self._recent, key=lambda s: s["scam"], default=None)

    # ---------- the graph, every caller turn
    async def _decide(self, frame: TranscriptionFrame) -> TranscriptionFrame:
        agent = self._agent
        agent.new_turn()
        if self.score:
            self._recent.append(self.score)
        locked = agent.bank.transfers_locked_until > time.time()
        told = self._bank.assist if self._bank else None
        signs, story = (told.scam_signs, told.scam_story) if told else ([], False)
        crisis = bool(RX["crisis"].search(frame.text or ""))
        agent.hard_news = agent.hard_news or bool(HARD_NEWS.search(frame.text or ""))
        decision = decide(signs, self._held(), locked, crisis, story)
        decision["arc"], decision["story"] = self._held(), story
        agent.guard = decision
        agent.scam_story = decision["route"] in ("restrict", "protect")  # for Lulu's tone of voice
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
        agent.record_turn(decision, off, len(self.decisions))
        logger.info(
            f"guard: {decision['route']} ({decision['level']}, {decision['rule']}), {len(off)} tools off"
        )
        await self._send(
            {
                "type": "guard",
                "route": decision["route"],
                "level": decision["level"],
                "rule": decision["rule"],
                "reasons": decision["reasons"],
                "signs": list(signs),
                "off": off,
                "arc": decision["arc"],
            }
        )
        return frame

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if direction == FrameDirection.DOWNSTREAM:
            if isinstance(frame, ArcTagsFrame):
                await self._read(frame.word_readouts, frame.speaker)
            elif isinstance(frame, TranscriptionFrame):
                frame = await self._decide(frame)
        await self.push_frame(frame, direction)

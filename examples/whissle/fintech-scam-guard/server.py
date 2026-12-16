"""Fintech scam guard demo: a pipecat pipeline with Whissle Arc Tagger in front of a wallet's Send.

    source ──▶ [Speechmatics STT] ──▶ ArcTaggerProcessor (redact) ──▶ PageSink ──▶ websocket ──▶ page
                                                                        │
                                       SendGate (call cues + screen) ◀──┘
                                           │ pause
                                           ▼
                        Guardian: Arc re-scan ──▶ [Qwen LLM]   ──▶ [Speechmatics TTS] ──▶ page

Arc Tagger is the redaction boundary: every transcription, interim or final, leaves it
with PII and profanity masked as the words stream in, and nothing after it (the page,
the gate, the guardian's cloud LLM) sees the raw words. The STT service, before it,
does hear the call audio.

Two sources:

- scripted (default, no keys): the call script's words, paced to the audio's word
  times, go in as interim and final transcriptions, as an STT service would send them;
- speechmatics (SPEECHMATICS_API_KEY set, live ASR on the page): the call audio goes in
  as 16 kHz PCM at real time and Speechmatics transcribes it, with diarization.

Keys are read from the environment or from a .env file next to this script.

Run:
    ARCTAG_HOME=/path/to/arc-tagger-c python server.py        # http://localhost:7860
"""

import argparse
import asyncio
import json
import os
import sys
import time
import uuid
import wave
from pathlib import Path

import uvicorn
from bank.linker import load_profile
from bank.session import BankSession, known_pii, page_profile
from dotenv import load_dotenv
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from gate import SendGate
from guardian import Guardian, llm_provider
from loguru import logger
from turn_guard import AdapterStepper, load_arc_guard

from pipecat.frames.frames import (
    Frame,
    InputAudioRawFrame,
    InterimTranscriptionFrame,
    StartFrame,
    TranscriptionFrame,
    TranscriptionSpeaker,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.services.whissle.arc_tagger import (
    ArcTagger,
    ArcTaggerLibrary,
    ArcTaggerProcessor,
    ArcTagsFrame,
    find_arctag_library,
)
from pipecat.workers.runner import WorkerRunner

HERE = Path(__file__).parent
load_dotenv(HERE / ".env")
ARCTAG_HOME = Path(os.environ.get("ARCTAG_HOME", HERE / "arc-tagger-c"))
TIMELINE = json.loads((HERE / "call_timeline.json").read_text())
#: What the bank already knows about the account holder: masked on sight.
CUSTOMER = known_pii(load_profile())  # every value on file, in the ways people say it
HIGHLIGHT_FAMILIES = {"entity", "number"}
#: Open pages, by session id: a live call's audio socket joins its page's session.
SESSIONS: dict[str, dict] = {}
SPEAKER_NUMBER = {"caller": 1, "user": 2}


class ScriptedCallSource(FrameProcessor):
    """Sends the call script as transcriptions, paced to the audio, like a streaming STT service."""

    def __init__(self, on_started, **kwargs):
        super().__init__(**kwargs)
        self._on_started = on_started
        self._task = None

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        await self.push_frame(frame, direction)
        if isinstance(frame, StartFrame):
            self._task = self.create_task(self._play())

    async def cleanup(self):
        await super().cleanup()
        if self._task:
            await self.cancel_task(self._task)
            self._task = None

    async def _play(self):
        t0 = time.monotonic()
        await self._on_started()
        for line in TIMELINE["lines"]:
            spk = TranscriptionSpeaker(label=line["spk"], number=SPEAKER_NUMBER[line["spk"]])
            said = []
            for word in line["words"]:
                await asyncio.sleep(max(0.0, t0 + word["t1"] - time.monotonic()))
                said.append(word["w"])
                await self.push_frame(InterimTranscriptionFrame(
                    text=" ".join(said), user_id="call", timestamp=str(word["t1"]), speaker=spk))
            await asyncio.sleep(max(0.0, t0 + line["end"] + 0.12 - time.monotonic()))
            await self.push_frame(TranscriptionFrame(
                text=line["text"], user_id="call", timestamp=str(line["end"]), speaker=spk, finalized=True))


class WavCallSource(FrameProcessor):
    """Sends the call audio as 20 ms input audio frames at real time, for a real STT service."""

    def __init__(self, path: Path, on_started, **kwargs):
        super().__init__(**kwargs)
        self._path = path
        self._on_started = on_started
        self._task = None

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        await self.push_frame(frame, direction)
        if isinstance(frame, StartFrame):
            self._task = self.create_task(self._play())

    async def cleanup(self):
        await super().cleanup()
        if self._task:
            await self.cancel_task(self._task)
            self._task = None

    async def _play(self):
        with wave.open(str(self._path)) as w:
            rate, chunk = w.getframerate(), w.getframerate() // 50
            pcm = w.readframes(w.getnframes())
        step = chunk * 2
        t0 = time.monotonic()
        await self._on_started()
        for i in range(0, len(pcm), step):
            await asyncio.sleep(max(0.0, t0 + (i // step) * 0.02 - time.monotonic()))
            await self.push_frame(InputAudioRawFrame(audio=pcm[i:i + step], sample_rate=rate, num_channels=1))
        # trailing silence so the last words finalize
        for _ in range(100):
            await asyncio.sleep(0.02)
            await self.push_frame(InputAudioRawFrame(audio=b"\x00" * step, sample_rate=rate, num_channels=1))


class PageSink(FrameProcessor):
    """Sends Arc's redacted token stream, its read-outs and the gate's meter to the page.

    It sits after the redacting Arc Tagger, so all it has is redacted. Final turns are
    kept, redacted, for the guardian.
    """

    def __init__(self, send, gate: SendGate, default_role: str | None = None, only_role: str | None = None,
                 adapter=None, bank=None, **kwargs):
        super().__init__(**kwargs)
        self._send = send
        self._bank = bank  # the call's BankSession: links, verification, assist, documents
        self.bank = bank
        self._gate = gate
        self._default_role = default_role  # the speaker when the STT service gives none
        self._only_role = only_role  # one person on this side of the call: every label is them
        self._labels: dict[str, str] = {}  # diarized label -> caller / user
        self._spans: list[dict] = []  # entity / number spans, for highlights
        self.turns: list[dict] = []
        self.counts = {"masked": 0, "marked": 0}
        self._word_at: dict[int, str] = {}  # stream position -> redacted word, for the cue quotes
        # the replayed call: the learned Arc Guard adapter reads the same words (scammer / victim)
        self._stepper = AdapterStepper(adapter) if adapter else None

    def role(self, label: str | None) -> str | None:
        if self._only_role:
            return self._only_role
        if label is None:
            return self._default_role
        if label in ("caller", "user"):
            return label
        if label not in self._labels:  # the first voice on the call is the caller
            self._labels[label] = "caller" if not self._labels else "user"
        return self._labels[label]

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, ArcTagsFrame):
            await self._on_tags(frame)
        await self.push_frame(frame, direction)

    async def _on_tags(self, frame: ArcTagsFrame):
        upd = frame.update
        speaker = self.role(frame.speaker)
        a0 = int(upd.get("a0") or 0)
        self._spans = [s for s in self._spans if s["end"] <= a0] + [
            s for s in upd.get("spans") or [] if s.get("family") in HIGHLIGHT_FAMILIES]
        tokens = []
        for t in frame.tokens:
            tok = {"text": t["text"], "action": t.get("action"), "family": t.get("family"),
                   "tag": (t.get("tag") or "").rsplit(".", 1)[-1] or None,
                   "start": t.get("start"), "end": t.get("end")}  # Arc stream positions, for entity links
            if not tok["action"]:
                hl = next((s["family"] for s in self._spans if s["start"] <= t["start"] < s["end"]), None)
                tok["hl"] = hl
            tokens.append(tok)
        # the gate reads Arc's running read-out on every word (per_word), then each closed utterance
        steps = []  # per word: the word and the cue values after it, for the page's bars
        seen = [t["text"] for t in tokens]
        utt_start = frame.tokens[0]["start"] if frame.tokens else 0
        for r in frame.word_readouts:
            self._word_at[r["index"]] = r["word"]  # by position: a revised word replaces itself
            i = r["index"]
            quote = _quote([self._word_at.get(k) for k in range(max(utt_start, i - 7), i + 1)])
            safety = (r["current"] or {}).get("safety")
            for u in r.get("utterances") or []:
                safety = u.get("safety") or safety
            if safety is not None:
                self._gate.read(safety, speaker, quote, index=i)
                steps.append({"word": r["word"], "meter": self._gate.meter()})
        if self._stepper and frame.word_readouts:
            ad_steps = self._stepper.step(frame.word_readouts, "scammer" if speaker == "caller" else "victim", frame.final)
            out = self._stepper.out or {}
            await self._send({"type": "adapter", "steps": ad_steps[-12:],
                              "out": {"scam": round(float(out.get("scam") or 0), 2), "scam_on": bool(out.get("scam_on"))}})
        if not frame.word_readouts:  # one read-out for the whole update
            quote = " ".join(seen[-8:])
            current = upd.get("current") or {}
            if current.get("safety") is not None:
                self._gate.read(current.get("safety"), speaker, quote)
            for utt in upd.get("utterances") or []:
                self._gate.read(utt.get("safety"), speaker, utt.get("text", "") or quote)
        utterances = []
        for utt in upd.get("utterances") or []:
            utterances.append({
                "text": utt.get("text", ""),
                "safety": _top(utt.get("safety"), 0.3, 5),
                "intent": _top(utt.get("intent"), 0.0, 1),
                "emotion": _top(utt.get("emotion"), 0.0, 1),
            })
        if frame.final:
            # the sentence is complete: quote each cue from the sentence where it was strongest
            # (it fires on the first words that cross its line; Arc is surest a little later)
            utt_end = frame.tokens[-1]["end"] if frame.tokens else utt_start
            for st in self._gate.cues_state.values():
                at = st.peak_word if st.peak_word is not None else st.fired_word
                if at is not None and utt_start <= at < utt_end:
                    st.quote = _sentence(self._word_at, utt_start, utt_end, at)
            self._gate.quiet()
            self.turns.append({"speaker": speaker, "text": frame.text})
            for t in frame.tokens:
                if t.get("action") == "mask":
                    self.counts["masked"] += 1
                elif t.get("action") == "mark":
                    self.counts["marked"] += 1
        await self._send({
            "type": "tags", "final": frame.final, "speaker": speaker, "tokens": tokens,
            "utterances": utterances, "current": _top((upd.get("current") or {}).get("safety"), 0.3, 5),
            "meter": self._gate.meter(), "counts": self.counts, "steps": steps[-12:],
        })
        if self._bank:
            await self._bank.on_tags(frame, speaker)
        if frame.final:
            proved = bool(self._bank) and self._bank.identity_answer(frame.text, speaker)
            self._gate.close_sentence(disregard=proved)
            if proved:
                await self._send({"type": "meter", "meter": self._gate.meter()})


def _quote(words: list[str | None]) -> str:
    """Words for a cue quote; one mask for a masked span that covers several words."""
    out: list[str] = []
    for w in words:
        if w and not (out and w.startswith("[") and w.rstrip(".,?!;:") == out[-1].rstrip(".,?!;:")):
            out.append(w)
    return " ".join(out)


def _sentence(word_at: dict[int, str], lo: int, hi: int, at: int, cap: int = 16) -> str:
    """The sentence (within ``[lo, hi)``) holding word ``at``, at most ``cap`` words around it."""
    def ends(k):
        w = word_at.get(k) or ""
        return w.endswith((".", "?", "!"))
    a = at
    while a > lo and not ends(a - 1):
        a -= 1
    b = at
    while b < hi - 1 and not ends(b):
        b += 1
    a, b = max(a, at - cap // 2), min(b + 1, at + cap // 2 + 1)
    return _quote([word_at.get(k) for k in range(a, b)])


def _split_at_turn(segment, lines: list[dict]):
    """Two segments, if ``segment`` crosses a change of speaker and has a sentence break; else None."""
    import dataclasses

    a, b = segment.start_time, segment.end_time
    over = [ln for ln in lines if min(b, ln["end"]) > max(a, ln["start"])]
    turn = next((x["end"] for x, y in zip(over, over[1:]) if x["spk"] != y["spk"]), None)
    words = segment.transcript.split()
    breaks = [k + 1 for k, w in enumerate(words[:-1]) if w.endswith((".", "?", "!"))]
    if turn is None or not breaks or b <= a:
        return None
    want = len(words) * (turn - a) / (b - a)
    k = min(breaks, key=lambda i: abs(i - want))
    t = a + (b - a) * k / len(words)
    return [dataclasses.replace(segment, transcript=" ".join(words[:k]), end_time=t),
            dataclasses.replace(segment, transcript=" ".join(words[k:]), start_time=t)]


def _side_by_time(base):
    """``base`` (Speechmatics STT), labelling each segment with the side whose line it overlaps most."""

    class SideByTime(base):
        def __init__(self, lines: list[dict], **kwargs):
            super().__init__(**kwargs)
            self._lines = lines

        def _segment_to_frame(self, segment, *, finalized: bool):
            frame = super()._segment_to_frame(segment, finalized=finalized)
            a, b = segment.start_time, max(segment.end_time, segment.start_time)
            best = max(self._lines, key=lambda ln: (min(b, ln["end"]) - max(a, ln["start"]),
                                                    -abs((a + b) / 2 - (ln["start"] + ln["end"]) / 2)))
            frame.speaker = self._speaker("caller" if best["spk"] == "caller" else "user")
            return frame

        async def _send_frame(self, segment, *, finalized: bool) -> None:
            # A final segment can run across a change of speaker ("…drain it. Wait, shouldn't I…"):
            # split it at the sentence break nearest the change, by share of words.
            if finalized:
                parts = _split_at_turn(segment, self._lines)
                if parts:
                    for part in parts:
                        await super()._send_frame(part, finalized=True)
                    return
            await super()._send_frame(segment, finalized=finalized)

    return SideByTime


def _top(items, floor: float, k: int) -> list[dict]:
    items = [x for x in items or [] if isinstance(x, dict) and x.get("p", 0) >= floor]
    items.sort(key=lambda x: -x["p"])
    return [{"tag": x["tag"], "p": round(x["p"], 2), "on": bool(x.get("on"))} for x in items[:k]]


def build_app(args) -> FastAPI:
    app = FastAPI()
    app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")
    asr_key = os.environ.get("SPEECHMATICS_API_KEY")
    library = ArcTaggerLibrary(find_arctag_library(args.lib))
    known = {c: [[w.lower() for w in t.split()] for t in terms] for c, terms in CUSTOMER.items()}

    @app.get("/")
    async def index():
        return FileResponse(HERE / "static" / "index.html", headers={"Cache-Control": "no-store"})

    @app.get("/calls")
    async def calls():
        # the scripts to read aloud on a live call (fictional lines; your own words still go through Arc)
        data = json.loads((HERE / "calls.json").read_text())
        return {"calls": [{"id": c["id"], "title": c["title"], "kind": c["kind"], "watch": c.get("watch", ""),
                           "lines": [t["say"] for t in c["turns"]]} for c in data["calls"]]}

    @app.get("/profile")
    async def profile():
        """The customer on file, for the agent's screen before a call starts (local page only)."""
        return page_profile(load_profile())

    @app.get("/timeline")
    async def timeline():
        # timing and screen cues only: the page gets the words from Arc, redacted
        lines = [{k: line[k] for k in ("spk", "start", "end", "ui") if k in line} for line in TIMELINE["lines"]]
        return JSONResponse({"duration": TIMELINE["duration"], "lines": lines, "transfer": TIMELINE["transfer"],
                             "asr_available": bool(asr_key),
                             "agent": llm_provider() or "template", "tts": bool(asr_key)})

    @app.websocket("/ws")
    async def ws(socket: WebSocket):
        await socket.accept()
        gate = SendGate()
        state = {"task": None, "runner": None, "sink": None}
        lock = asyncio.Lock()

        async def send(msg: dict):
            try:
                await socket.send_text(json.dumps(msg))
            except Exception:
                pass

        # the guardian's outbound check: a second, fully redacting Arc handle on this machine
        scanner = await asyncio.to_thread(
            ArcTagger, library, args.model, options={"domain": "talk", "redact": "mask"})
        guardian = Guardian(send, scanner, known)
        sid = uuid.uuid4().hex
        from agent import MockBank

        SESSIONS[sid] = {"send": send, "gate": gate, "state": state, "lock": lock, "bank": MockBank(), "agent": None}
        await send({"type": "hello", "sid": sid, "live": bool(asr_key and llm_provider())})

        async def stop_call():
            task, runner = state["task"], state["runner"]
            state["task"] = state["runner"] = None
            if task:
                await task.cancel()
            if runner:
                try:
                    await asyncio.wait_for(runner, 5)
                except Exception:
                    pass

        async def start_call(mode: str):
            await stop_call()
            gate.reset()
            gate.other_party = "caller"  # the scripted call: the caller's words count
            gate.call_active = True

            async def on_started():
                await send({"type": "call_started", "mode": mode, "t": time.time()})

            if mode == "asr":
                from pipecat.services.speechmatics.stt import (
                    SpeechmaticsSTTService,
                    TurnDetectionMode,
                )

                source = WavCallSource(HERE / "static" / "call.wav", on_started)
                # No VAD in this pipeline, so Speechmatics closes the turns itself.
                # A phone line carries each side on its own leg; this recording is one mixed track,
                # so the call's timeline stands in for the legs (diarization on a mix lags a few
                # words at each turn change). A segment closes at every sentence end, inside one line.
                stt = _side_by_time(SpeechmaticsSTTService)(
                    TIMELINE["lines"], api_key=asr_key, sample_rate=16000, settings=SpeechmaticsSTTService.Settings(
                        model=SpeechmaticsSTTService.Model.LINDEN_1, turn_detection_mode=TurnDetectionMode.VAD,
                        enable_partials=True, emit_sentences=True))
                head = [source, stt]
            else:
                head = [ScriptedCallSource(on_started)]
            arc = ArcTaggerProcessor(
                model_dir=args.model,
                lib_path=args.lib,
                config=ARCTAG_HOME / "configs" / "contact_center.json",
                redact=True, vault=True,  # the vault: originals for linking, kept on this machine
                known_pii=CUSTOMER, mask_codes=True, per_word=True,
            )
            bank = BankSession(send, "watch", vault=arc.vault)
            bank.attach(arc)
            await bank.start()
            sink = PageSink(send, gate, adapter=state.setdefault("arc_guard", load_arc_guard()), bank=bank)
            state["sink"] = sink
            worker = PipelineWorker(Pipeline([*head, arc, sink]),
                                    params=PipelineParams(audio_in_sample_rate=16000), idle_timeout_secs=None)
            runner = WorkerRunner(handle_sigint=False)
            await runner.add_workers(worker)
            state["task"] = worker
            state["runner"] = asyncio.create_task(runner.run())

        try:
            while True:
                msg = json.loads(await socket.receive_text())
                kind = msg.get("type")
                async with lock:
                    if kind == "start_call":
                        mode = "asr" if msg.get("mode") == "asr" and asr_key else "scripted"
                        await start_call(mode)
                    elif kind == "end_call":
                        await stop_call()
                        gate.call_active = False
                        await send({"type": "call_ended"})
                    elif kind == "reset":
                        await stop_call()
                        state["sink"] = None
                        gate.reset()
                        await send({"type": "reset_done", "meter": gate.meter()})
                    elif kind == "screen":
                        gate.screen_event(msg.get("event", ""))
                        await send({"type": "meter", "meter": gate.meter()})
                    elif kind == "approval":
                        agent = SESSIONS[sid].get("agent")
                        result = await agent.decide_approval(str(msg.get("id")), bool(msg.get("approve"))) if agent \
                            else {"status": "unknown"}
                        await send({"type": "approval_result", "id": msg.get("id"), **result})
                    elif kind == "send":
                        decision = gate.decide()
                        await send({"type": "decision", **decision, "transfer": msg.get("transfer")})
                        if decision["action"] == "pause" and state["sink"]:
                            # the pause is already on screen; the guardian's words follow
                            asyncio.create_task(guardian.warn(
                                list(state["sink"].turns), decision["cues"], msg.get("transfer") or {}))
        except WebSocketDisconnect:
            pass
        finally:
            SESSIONS.pop(sid, None)
            await stop_call()
            await guardian.close()
            scanner.close()

    @app.websocket("/live/{sid}")
    async def live(socket: WebSocket, sid: str):
        """A live call from the page's microphone, joined to the page's session."""
        from live import run_live_call

        session = SESSIONS.get(sid)
        await socket.accept()
        if not session or not (asr_key and llm_provider()):
            await socket.close(code=4004)
            return
        state, gate = session["state"], session["gate"]
        async with session["lock"]:
            if state["task"]:
                await state["task"].cancel()
                state["task"] = state["runner"] = None
            gate.reset()
            gate.other_party = None  # your own words count: you are the one on the call

        async def make_sink(arc):
            bank = BankSession(session["send"], "talk", vault=arc.vault)
            bank.attach(arc)
            await bank.start()
            state["bank"] = bank
            sink = PageSink(session["send"], gate, only_role="user", bank=bank)
            state["sink"] = sink
            return sink

        try:
            await run_live_call(socket, send=session["send"], gate=gate, make_sink=make_sink, arc_kwargs={
                "model_dir": args.model, "lib_path": args.lib,
                "config": ARCTAG_HOME / "configs" / "contact_center.json", "known_pii": CUSTOMER, "mask_codes": True},
                bank=session["bank"], on_agent=lambda a: session.__setitem__("agent", a))
        finally:
            gate.call_active = False
            await session["send"]({"type": "call_ended"})

    return app


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=7860)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--model", default=str(ARCTAG_HOME / "model"))
    p.add_argument("--lib", default=None, help="libarctag path (default: $ARCTAG_LIB or $ARCTAG_HOME/build)")
    p.add_argument("--debug", action="store_true",
                   help="debug logs: these include the STT service's raw transcripts, unredacted")
    args = p.parse_args()
    # Debug logs carry the raw words (the STT service logs every transcript), so they
    # stay off unless asked for: the log would otherwise keep what Arc redacts.
    logger.remove()
    logger.add(sys.stderr, level="DEBUG" if args.debug else "INFO")
    if args.debug:
        logger.warning("--debug: the log will hold raw, unredacted transcripts")
    if not args.lib:
        os.environ.setdefault("ARCTAG_HOME", str(ARCTAG_HOME))
    logger.info(f"Arc Tagger from {ARCTAG_HOME}; Speechmatics ASR {'on' if os.environ.get('SPEECHMATICS_API_KEY') else 'off'}")
    uvicorn.run(build_app(args), host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()

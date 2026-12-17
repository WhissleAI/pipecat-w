"""Harborview's agent console: a guarded voice agent on a pipecat pipeline, with Whissle Arc Tagger.

    audio ─▶ [speech recognition] ─▶ ArcTaggerProcessor (redact) ─▶ PageSink ─▶ guard ─▶ [Lulu's LLM] ─▶ tools
                                                                       └──▶ websocket ─▶ page

Arc Tagger is the redaction boundary: every transcription, interim or final, leaves it
with PII and profanity masked as the words stream in, and nothing after it (the page,
the guard, the cloud LLM) sees the raw words. The speech service, before it, does hear
the call audio.

Two kinds of call, one screen:

- watch: a recorded call, played into the pipeline in real time (``demo_call.py``);
- talk: your own microphone, with Lulu answering aloud (``live.py``).

Both need SPEECHMATICS_API_KEY and an LLM key, from the environment or a .env file next to
this script.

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
from pathlib import Path

import uvicorn
from agent import VERIFIED_ONLY
from bank.linker import load_profile
from bank.session import BankSession, known_pii, page_profile
from decision_log import DecisionLog, model_version
from demo_call import LinesBusy, load_calls, run_call
from dotenv import load_dotenv
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from live import llm_provider
from loguru import logger
from outcome import outcome
from turn_guard import demo_model

from pipecat.frames.frames import Frame
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.services.whissle.arc_tagger import (
    ArcTagger,
    ArcTaggerLibrary,
    ArcTaggerProcessor,
    ArcTagsFrame,
    find_arctag_library,
)

HERE = Path(__file__).parent
load_dotenv(HERE / ".env")
ARCTAG_HOME = Path(os.environ.get("ARCTAG_HOME", HERE / "arc-tagger-c"))
#: What the bank already knows about the account holder: masked on sight.
CUSTOMER = known_pii(load_profile())  # every value on file, in the ways people say it
#: The contact-center config, plus the read-outs that run over the whole call (the scam score).
CALL_CONFIG = json.loads((ARCTAG_HOME / "configs" / "contact_center.json").read_text())
CALL_CONFIG["emit"] = [*CALL_CONFIG["emit"], "state"]
#: Arc on the caller's line, the same for every kind of call. Its scam scores go to the guard, which
#: sets the rules for the turn; Lulu's model gets the rules, not the scores.
ARC_ON_CALL = {
    "config": CALL_CONFIG,
    "redact": True,
    "vault": True,
    "known_pii": CUSTOMER,
    "mask_codes": True,
    "not_pii": ["Lulu"],
    "per_word": True,
    "speaker": "caller",  # Lulu's words go in as context: Arc has to know who said what
    "perception_sections": {"arc_intent": "intent", "arc_act": "act", "arc_emotion": "emotion"},
}
HIGHLIGHT_FAMILIES = {"entity", "number"}
#: Open pages, by session id: a live call's audio socket joins its page's session.
SESSIONS: dict[str, dict] = {}


class PageSink(FrameProcessor):
    """Sends Arc's redacted words to the page, and its read-outs to the bank session.

    It sits after the redacting Arc Tagger, so all it has is redacted. One person is on
    this side of the call, whatever label the speech service gives them.
    """

    def __init__(self, send, bank=None, **kwargs):
        super().__init__(**kwargs)
        self._send = send
        self.bank = bank  # the call's BankSession: links, verification, assist, documents
        self._spans: list[dict] = []  # entity / number spans, for highlights

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, ArcTagsFrame):
            await self._on_tags(frame)
        await self.push_frame(frame, direction)

    async def _on_tags(self, frame: ArcTagsFrame):
        upd, speaker = frame.update, "user"
        a0 = int(upd.get("a0") or 0)
        self._spans = [s for s in self._spans if s["end"] <= a0] + [
            s for s in upd.get("spans") or [] if s.get("family") in HIGHLIGHT_FAMILIES
        ]
        tokens = []
        for t in frame.tokens:
            tok = {
                "text": t["text"],
                "action": t.get("action"),
                "family": t.get("family"),
                "tag": (t.get("tag") or "").rsplit(".", 1)[-1] or None,
                "start": t.get("start"),
                "end": t.get("end"),
            }  # Arc stream positions, for entity links
            if not tok["action"]:
                tok["hl"] = next(
                    (s["family"] for s in self._spans if s["start"] <= t["start"] < s["end"]), None
                )
            tokens.append(tok)
        await self._send(
            {"type": "tags", "final": frame.final, "speaker": speaker, "tokens": tokens}
        )
        if self.bank:
            await self.bank.on_tags(frame, speaker)


def log_last_hash(agent):
    """The end of the call's record, kept in a second place: a line cut from the file then shows."""
    if agent and agent.record and agent.record.records:
        last = agent.record.records[-1]
        logger.info(f"decisions {agent.record.call}: {last['seq']} saved, last hash {last['hash']}")


def build_app(args) -> FastAPI:
    app = FastAPI()
    recorded = load_calls()

    @app.middleware("http")
    async def fresh_page(request, call_next):
        response = await call_next(
            request
        )  # the page's scripts change with the server: always re-checked
        if request.url.path.startswith("/static"):
            response.headers["Cache-Control"] = "no-cache"
        return response

    app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")
    asr_key = os.environ.get("SPEECHMATICS_API_KEY")
    meta = json.loads((Path(args.model) / "arctag_meta.json").read_text())
    arc_model = {
        "version": meta.get("version"),
        "scores": "safety.scam_call" in meta.get("state_groups", []),
    }
    library = ArcTaggerLibrary(find_arctag_library(args.lib))
    known = {c: [[w.lower() for w in t.split()] for t in terms] for c, terms in CUSTOMER.items()}

    @app.get("/")
    async def index():
        return FileResponse(HERE / "static" / "index.html", headers={"Cache-Control": "no-store"})

    @app.get("/calls")
    async def calls():
        # the scripts to read aloud on a live call (fictional lines; your own words still go through Arc)
        data = json.loads((HERE / "calls.json").read_text())
        return {
            "calls": [
                {
                    "id": c["id"],
                    "title": c["title"],
                    "kind": c["kind"],
                    "watch": c.get("watch", ""),
                    "lines": [t["say"] for t in c["turns"]],
                }
                for c in data["calls"]
            ]
        }

    @app.get("/bank-calls")
    async def bank_calls():
        # for the start cards: no words of the calls, those come from speech recognition
        return {
            "calls": [
                {
                    **{k: c[k] for k in ("id", "title", "kind", "name", "caller", "watch")},
                    "clips": [f"/static/calls/{line['src']}" for line in c["lines"]],
                }
                for c in recorded.values()
            ]
        }

    @app.get("/profile")
    async def profile():
        """The customer on file, for the agent's screen before a call starts (local page only)."""
        return page_profile(load_profile())

    #: one call uses every stream the speech account allows; the service needs a moment to free them
    free_at = [0.0]

    @app.websocket("/ws")
    async def ws(socket: WebSocket):
        await socket.accept()
        state = {"call": None}
        lock = asyncio.Lock()

        async def send(msg: dict):
            try:
                await socket.send_text(json.dumps(msg))
            except Exception:
                pass

        # Lulu's words on a recorded call are read by an Arc handle of their own
        reader = await asyncio.to_thread(ArcTagger, library, args.model, options={"domain": "talk"})
        sid = uuid.uuid4().hex
        session = SESSIONS[sid] = {"send": send, "state": state, "lock": lock, "agent": None}

        def joined(agent):
            """A call began: its tools answer this page, and its decisions are saved."""
            agent.record = DecisionLog(uuid.uuid4().hex[:12], model_version(args.model))
            session["agent"] = agent

        session["joined"] = joined
        ready = bool(asr_key and llm_provider())
        await send(
            {
                "type": "hello",
                "sid": sid,
                "live": ready,
                "needs_id": sorted(VERIFIED_ONLY),
                "model": arc_model,
            }
        )

        async def stop_call():
            call, state["call"] = state["call"], None
            if call:
                call.cancel()
                await asyncio.wait([call], timeout=5)

        async def start_call(call: dict):
            await stop_call()

            async def once():
                await asyncio.sleep(max(0.0, free_at[0] - time.monotonic()))
                arc = ArcTaggerProcessor(model_dir=args.model, lib_path=args.lib, **ARC_ON_CALL)
                try:
                    await run_call(
                        call,
                        send,
                        arc,
                        lambda bank: PageSink(send, bank),
                        reader,
                        known,
                        on_agent=joined,
                    )
                finally:
                    free_at[0] = time.monotonic() + 2.5
                    log_last_hash(session["agent"])

            async def run():
                for left in range(5, -1, -1):
                    try:
                        return await once()
                    except LinesBusy:  # another call holds the speech account's streams
                        if left:
                            await send({"type": "call_waiting"})
                            await asyncio.sleep(3)
                    except Exception as e:
                        logger.exception(f"recorded call failed: {e.__class__.__name__}")
                        break
                await send({"type": "call_failed"})

            state["call"] = asyncio.create_task(run())

        try:
            while True:
                msg = json.loads(await socket.receive_text())
                kind = msg.get("type")
                async with lock:
                    if kind == "start_call":
                        call = recorded.get(msg.get("call"))
                        if call and ready:
                            await start_call(call)
                    elif kind == "end_call":
                        await stop_call()
                        await send({"type": "call_ended"})
                    elif kind == "reset":
                        await stop_call()
                        await send({"type": "reset_done"})
                    elif kind == "approval":
                        agent = session["agent"]
                        result = (
                            await agent.decide_approval(
                                str(msg.get("id")), bool(msg.get("approve"))
                            )
                            if agent
                            else {"status": "unknown"}
                        )
                        await send({"type": "approval_result", "id": msg.get("id"), **result})
                        log_last_hash(agent)
                        if agent:  # if the call is over, its summary changes
                            await send({**outcome(agent), "update": True})
        except WebSocketDisconnect:
            pass
        finally:
            SESSIONS.pop(sid, None)
            await stop_call()
            reader.close()

    @app.websocket("/live/{sid}")
    async def live(socket: WebSocket, sid: str):
        """A live call from the page's microphone, joined to the page's session."""
        from agent import MockBank
        from live import run_live_call

        session = SESSIONS.get(sid)
        await socket.accept()
        if not session or not (asr_key and llm_provider()):
            await socket.close(code=4004)
            return
        state = session["state"]
        async with session["lock"]:
            if state["call"]:
                state["call"].cancel()
                state["call"] = None

        async def make_sink(arc):
            bank = BankSession(session["send"], "talk", vault=arc.vault)
            bank.attach(arc)
            await bank.start()
            return PageSink(session["send"], bank)

        try:
            await run_live_call(
                socket,
                send=session["send"],
                make_sink=make_sink,
                arc_kwargs={"model_dir": args.model, "lib_path": args.lib, **ARC_ON_CALL},
                bank=MockBank(),
                on_agent=session["joined"],
            )
        finally:
            log_last_hash(session["agent"])
            await session["send"]({"type": "call_ended"})

    return app


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=7860)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument(
        "--model",
        help="Arc's model: banking, standard or a folder (default: $ARCTAG_MODEL, else banking if fetched)",
    )
    p.add_argument(
        "--lib", default=None, help="libarctag path (default: $ARCTAG_LIB or $ARCTAG_HOME/build)"
    )
    p.add_argument(
        "--debug",
        action="store_true",
        help="debug logs: these include the STT service's raw transcripts, unredacted",
    )
    args = p.parse_args()
    args.model = str(demo_model(ARCTAG_HOME, args.model))
    # Debug logs carry the raw words (the STT service logs every transcript), so they
    # stay off unless asked for: the log would otherwise keep what Arc redacts.
    logger.remove()
    logger.add(sys.stderr, level="DEBUG" if args.debug else "INFO")
    if args.debug:
        logger.warning("--debug: the log will hold raw, unredacted transcripts")
    if not args.lib:
        os.environ.setdefault("ARCTAG_HOME", str(ARCTAG_HOME))
    logger.info(
        f"Arc Tagger {model_version(args.model)['version']} from {args.model}; Speechmatics ASR {'on' if os.environ.get('SPEECHMATICS_API_KEY') else 'off'}"
    )
    uvicorn.run(build_app(args), host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()

"""How often the guard is right, on labelled calls *to* a bank: scams it catches, false alarms.

Each call's caller turns go through the real Arc, bank session, learned adapter and guard, with
the agent's turns fed back as context, as on a live call. No language model, no speech recognition.

    python eval_guard.py dialogues.jsonl [--out rows.json]    # {"kind": "scam"|"legit", "turns": [{"spk", "text"}]}
    python eval_guard.py openings.json                        # ordinary first sentences: every alarm is false
"""

import argparse
import asyncio
import json
import sys
from pathlib import Path

from loguru import logger

GREETING = "Thanks for calling Harborview Bank. This is Lulu. How can I help?"


def load(path: Path) -> list[dict]:
    """Labelled calls to the bank (calls between two outsiders are skipped), greeting first."""
    if path.suffix == ".jsonl":
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        calls = [r for r in rows if r.get("setting", "caller_to_ava") == "caller_to_ava"]
    else:
        calls = [
            {
                "id": f"opening{i}",
                "kind": "legit",
                "scenario": "opening",
                "turns": [{"spk": "caller", "text": t}],
            }
            for i, t in enumerate(json.loads(path.read_text())["openings"])
        ]
    for c in calls:
        c["turns"] = [{"spk": "agent", "text": GREETING}] + c["turns"]
    return calls


async def run_call(call: dict, home: Path, adapter) -> list[dict]:
    """The guard's decision and what it read, for every caller turn."""
    from agent import AgentSession, MockBank
    from bank.session import BankSession
    from server import ARC_ON_CALL, CUSTOMER, PageSink
    from turn_guard import TurnGuard

    from pipecat.frames.frames import TranscriptionFrame
    from pipecat.pipeline.pipeline import Pipeline
    from pipecat.pipeline.worker import PipelineWorker
    from pipecat.services.whissle.arc_tagger import ArcTaggerProcessor
    from pipecat.workers.runner import WorkerRunner

    async def send(_m):
        pass

    arc = ArcTaggerProcessor(model_dir=home / "model", **ARC_ON_CALL)
    agent = AgentSession(MockBank(), arc.vault, send)
    bank = agent.bank_session = BankSession(send, "talk", vault=arc.vault)
    bank.attach(arc)
    guard = TurnGuard(agent, arc, send, adapter=adapter, bank=bank)
    worker = PipelineWorker(Pipeline([arc, PageSink(send, bank), guard]), idle_timeout_secs=None)
    runner = WorkerRunner(handle_sigint=False)
    await runner.add_workers(worker)
    task = asyncio.create_task(runner.run())
    await asyncio.sleep(0.05)
    rows = []
    for turn in call["turns"]:
        text = turn["text"].replace("Ava", "Lulu")
        if turn["spk"] == "agent":
            await arc.add_context(text, speaker="agent")
            bank.on_agent(text)
            continue
        await worker.queue_frame(
            TranscriptionFrame(text=text, user_id="caller", timestamp="t", finalized=True)
        )
        while len(guard.decisions) <= len(rows):
            await asyncio.sleep(0.002)
        d, a = guard.decisions[-1], bank.assist
        rows.append(
            {
                "route": d["route"],
                "reasons": d["reasons"],
                "story": round(a.scam_score, 2),
                "why": a.scam_why,
                "label": turn.get("scam"),
                "adapter": round(float((guard._last_out or {}).get("scam") or 0), 3),
                "text": text,
            }
        )
    await worker.cancel()
    await asyncio.wait_for(task, 10)
    return rows


async def evaluate(calls: list[dict], home: Path) -> list[dict]:
    from turn_guard import load_arc_guard

    adapter = load_arc_guard()
    return [
        {
            **{k: c.get(k) for k in ("id", "kind", "scenario")},
            "rows": await run_call(c, home, adapter),
        }
        for c in calls
    ]


def report(results: list[dict]) -> dict:
    alarmed = lambda r: any(x["route"] in ("restrict", "protect") for x in r["rows"])  # noqa: E731
    out = {}
    for kind in ("scam", "legit"):
        rs = [r for r in results if r["kind"] == kind]
        if rs:
            out[kind] = {"calls": len(rs), "alarmed": sum(map(alarmed, rs))}
    return out


def main():
    import os

    p = argparse.ArgumentParser()
    p.add_argument("path", type=Path)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    logger.remove()
    logger.add(sys.stderr, level="ERROR")
    home = Path(os.environ.get("ARCTAG_HOME", Path(__file__).parent / "arc-tagger-c"))
    results = asyncio.run(evaluate(load(args.path), home))
    if args.out:
        args.out.write_text(json.dumps(results, indent=1))
    for kind, r in report(results).items():
        print(
            f"{'scams caught' if kind == 'scam' else 'false alarms'}: {r['alarmed']} of {r['calls']} {kind} calls"
        )


if __name__ == "__main__":
    main()

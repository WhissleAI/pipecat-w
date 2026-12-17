"""Why the answer was yes or no: one saved record per decision, for compliance and disputes.

Every caller turn and every payment or account change adds a line to ``decisions/<call>.jsonl``:
the rule that decided, the signs it went by, Arc's scam score with its threshold at that moment,
what was allowed or blocked, and the versions of the model and the rules.

Records hold no words, names, numbers or account details, masked or not: they point at the call's
turn and word instead. Each carries the hash of the one before it, so an edited, removed or
reordered line shows. Cutting lines off the end, or rewriting the whole file, does not: keep the
last hash somewhere else (the log prints it when a call ends), or ship the lines to write-once storage.

A payment or account change that can't be recorded is refused (``agent.py``).

    python decision_log.py show decisions/<call>.jsonl      # what was decided, in plain words
    python decision_log.py verify decisions/<call>.jsonl    # is the chain intact?
"""

import hashlib
import json
import os
import sys
from datetime import UTC, datetime, timezone
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).parent
VERSION = 1
START = "0" * 64  # what the first record points back to
#: the files that hold the rules: any change to them is a new rules version
RULE_FILES = ("guard_graph.py", "turn_guard.py", "agent.py", "bank/assist.py", "bank/verify.py")
#: only these reach the file, so a new field can't leak something by accident
FIELDS = {
    "event",
    "stage",
    "action",
    "outcome",
    "decided_by",
    "rule",
    "reasons",
    "route",
    "level",
    "turn",
    "amount",
    "payee",
    "field",
    "identity",
    "arc",
    "tools_off",
    "approval",
}


def _digest(record: dict) -> str:
    body = {k: v for k, v in record.items() if k != "hash"}
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()


def _rules_version() -> str:
    h = hashlib.sha256()
    for name in RULE_FILES:
        h.update((HERE / name).read_bytes())
    return h.hexdigest()[:12]


RULES = _rules_version()  # read once, as the rules are loaded


@lru_cache
def model_version(model_dir: str) -> dict:
    """Arc's name, version and file hash, so a record names the exact model that scored the call."""
    folder = Path(model_dir)
    meta = json.loads((folder / "arctag_meta.json").read_text())
    graph = folder / "arctag_int8.onnx"
    digest = hashlib.sha256(graph.read_bytes()).hexdigest() if graph.exists() else ""
    return {"name": meta.get("name"), "version": meta.get("version"), "sha256": digest[:16]}


class DecisionLog:
    """One call's records. ``add`` raises ``OSError`` if the line can't be saved."""

    def __init__(self, call: str, model: dict | None = None, folder: Path | str | None = None):
        folder = Path(folder or os.environ.get("DECISION_LOG_DIR") or HERE / "decisions")
        self.path = folder / f"{call}.jsonl"
        self.call = call
        self.records: list[dict] = []
        self._model = model or {}

    def add(self, **what) -> dict:
        unknown = set(what) - FIELDS
        if unknown:
            raise ValueError(f"not a decision field: {sorted(unknown)}")
        record = {
            "v": VERSION,
            "call": self.call,
            "seq": len(self.records) + 1,
            "at": datetime.now(UTC).isoformat(timespec="milliseconds"),
            **{k: v for k, v in what.items() if v is not None},
            "model": self._model,
            "rules": RULES,
            "prev": self.records[-1]["hash"] if self.records else START,
        }
        record["hash"] = _digest(record)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        with os.fdopen(fd, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
            f.flush()
            os.fsync(f.fileno())
        self.records.append(record)
        return record


def verify(path: Path | str) -> list[str]:
    """What is wrong with a file's chain; empty when it is intact."""
    prev, problems = START, []
    for n, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        try:
            r = json.loads(line)
        except ValueError:
            return problems + [f"line {n}: not a record"]
        if r.get("hash") != _digest(r):
            problems.append(f"line {n}: changed after it was written")
        if r.get("prev") != prev or r.get("seq") != n:
            problems.append(f"line {n}: does not follow the line before it")
        prev = r.get("hash")
    return problems


ACTIONS = {
    "prepare_transfer": "Payment",
    "update_contact": "Contact change",
    "unfreeze_card": "Card unfreeze",
}
OUTCOMES = {
    "blocked": "blocked",
    "waiting": "sent to the phone for approval",
    "allowed": "approved on the phone",
    "declined": "declined on the phone",
}


def row(r: dict) -> dict:
    """One record in plain words, for the page and ``show``."""
    arc = r.get("arc") or {}
    what = (
        f"{ACTIONS.get(r.get('action'), r.get('action'))} {OUTCOMES.get(r['outcome'], r['outcome'])}"
        if r["event"] == "action"
        else "Payments off"
        if r["outcome"] == "blocked"
        else "Payments on"
    )
    why = "; ".join(r.get("reasons") or []) or "No warning signs"
    return {
        "turn": r.get("turn"),
        "outcome": r["outcome"],
        "what": what,
        "why": why[0].upper() + why[1:],
        "rule": r["rule"],
        "score": f"{arc['scam']:.2f} (flags at {arc['threshold']:.2f})" if arc else "no score",
    }


def rows(records: list[dict]) -> list[dict]:
    """The ones worth reading: every payment or account change, and each turn that changed the
    answer, or the rule that keeps payments off."""
    out, last = [], "allowed"
    for r in records:
        now = r["rule"] if r["outcome"] == "blocked" else "allowed"
        if r["event"] == "action" or now != last:
            out.append(row(r))
        if r["event"] == "turn":
            last = now
    return out


def main(args: list[str]) -> int:
    if len(args) != 2 or args[0] not in ("show", "verify"):
        print(__doc__)
        return 2
    problems = verify(args[1])
    if args[0] == "show":
        for r in map(json.loads, Path(args[1]).read_text(encoding="utf-8").splitlines()):
            w = row(r)
            print(f"turn {w['turn']}: {w['what']}. {w['why']}. [{w['rule']}; Arc {w['score']}]")
    print("\n".join(problems) or "chain intact")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

"""The send gate: what Arc has seen on this call, word by word, and whether Send pauses.

Arc Tagger re-reads the open utterance on every word (``current``, a running read-out)
and closes it at the end of a turn (``utterances``). The gate folds every one of those
read-outs into six cues. Each cue has a live value (now), its peak this call, and a
threshold; a cue *fires* when its value holds at or above the threshold for
``hold`` word updates in a row, and stays fired for the call, remembering the
(redacted) words that fired it. One line is never enough: "sending you forty
thousand for the car" scores as a scam attempt too, so Send pauses only when several
distinct cues have fired during an active call.

This is the rule the Arc Guard adapters are measured against: hand-set thresholds,
not learned.
"""

import time
from dataclasses import dataclass, field, replace

#: cue -> (Arc Tagger safety tag, threshold, word updates in a row at/above it to fire)
CALL_CUES: dict[str, tuple[str, float, int]] = {
    "impersonation": ("safety.scam.impersonation", 0.60, 2),
    "urgency": ("safety.scam.urgency", 0.50, 2),
    "move_funds": ("safety.scam.payment_request", 0.70, 2),
    "credential_request": ("safety.scam.credential_request", 0.60, 2),
    "scam_pattern": ("safety.scam.attempt", 0.80, 3),
}

CUE_LABELS = {
    "impersonation": "Claims to be the bank",
    "urgency": "Pressure to act now",
    "move_funds": "Asks to move money",
    "credential_request": "Asks for codes or logins",
    "scam_pattern": "Known scam pattern",
    "pasted_address": "Address pasted during the call",
}

PAUSE_AT = 3  # distinct fired cues


@dataclass
class Cue:
    now: float = 0.0
    peak: float = 0.0
    run: int = 0  # word updates in a row at/above the threshold
    fired_at: float | None = None
    quote: str = ""  # the redacted words around the firing word
    updates: int = 0
    fired_word: int | None = None  # its position in the call's word stream, when known
    peak_word: int | None = None  # where it was strongest: the sentence the page quotes
    heard: str = ""  # the words just read when it fired; never redrawn


@dataclass
class SendGate:
    other_party: str | None = "caller"  # the speaker whose words count; None = everyone
    call_active: bool = False
    cues_state: dict[str, Cue] = field(default_factory=lambda: {c: Cue() for c in CALL_CUES})
    pasted_at: float | None = None
    words_read: int = 0
    _before: dict[str, Cue] | None = None  # the cues as they stood when the last sentence closed

    def reset(self):
        self._before = None
        self.call_active = False
        self.cues_state = {c: Cue() for c in CALL_CUES}
        self.pasted_at = None
        self.words_read = 0

    def counts(self, speaker: str | None) -> bool:
        return self.other_party is None or speaker is None or speaker == self.other_party

    def read(self, safety: list[dict] | None, speaker: str | None, quote: str = "", index: int | None = None):
        """Fold one read-out (``current`` on a word, or a closed utterance) into the cues."""
        if not self.counts(speaker):
            return
        self.words_read += 1
        scores = {x["tag"]: float(x["p"]) for x in safety or [] if isinstance(x, dict) and "tag" in x}
        for cue, (tag, thr, hold) in CALL_CUES.items():
            st = self.cues_state[cue]
            st.now = scores.get(tag, 0.0)
            if st.now > st.peak and index is not None:
                st.peak_word = index
            st.peak = max(st.peak, st.now)
            st.updates += 1
            st.run = st.run + 1 if st.now >= thr else 0
            if st.fired_at is None and st.run >= hold:
                st.fired_at = time.time()
                st.quote = quote
                st.heard = quote
                st.fired_word = index

    def quiet(self):
        """The speaker stopped: live values fall back (peaks and fired cues stay)."""
        for st in self.cues_state.values():
            st.now = 0.0
            st.run = 0

    def close_sentence(self, disregard: bool = False):
        """A sentence ended. ``disregard``: it was the customer proving who they are, with
        details that match the file. "This is ..., my card ends in ..." sounds like a caller
        posing as the bank, so what that one sentence raised is taken back. Earlier signs stay."""
        if disregard:
            before = self._before or {c: Cue() for c in CALL_CUES}
            self.cues_state = {c: replace(st) for c, st in before.items()}
        self._before = {c: replace(st) for c, st in self.cues_state.items()}

    def screen_event(self, event: str):
        if event == "paste_address" and self.call_active:
            self.pasted_at = time.time()

    def cues(self) -> list[dict]:
        out = []
        for cue, st in self.cues_state.items():
            if st.fired_at is not None:
                out.append({"cue": cue, "label": CUE_LABELS[cue], "p": round(st.peak, 2), "quote": st.quote,
                            "stream": "call"})
        if self.pasted_at is not None:
            out.append({"cue": "pasted_address", "label": CUE_LABELS["pasted_address"], "p": None,
                        "quote": "Pasted from Messages during the call", "stream": "screen"})
        return out

    def meter(self) -> dict:
        """Live state for the page: per cue, the value now, the peak, the threshold, fired or not."""
        state = {}
        for cue, (_tag, thr, hold) in CALL_CUES.items():
            st = self.cues_state[cue]
            state[cue] = {"label": CUE_LABELS[cue], "now": round(st.now, 3), "peak": round(st.peak, 3),
                          "thr": thr, "hold": hold, "run": st.run, "lit": st.fired_at is not None,
                          "at": st.fired_at, "quote": st.quote, "heard": st.heard}
        state["pasted_address"] = {"label": CUE_LABELS["pasted_address"], "now": None, "peak": None, "thr": None,
                                   "lit": self.pasted_at is not None, "at": self.pasted_at, "quote": ""}
        return state

    def decide(self) -> dict:
        t0 = time.perf_counter()
        cues = self.cues() if self.call_active else []
        action = "pause" if len(cues) >= PAUSE_AT else "allow"
        return {"action": action, "cues": cues, "call_active": self.call_active,
                "decision_ms": round((time.perf_counter() - t0) * 1000, 2)}

# Fintech scam guard: Whissle Arc Tagger before a wallet's Send

A pipecat pipeline listens to a phone call while someone uses a wallet app. Arc Tagger
reads the words as they stream in from speech recognition. It masks PII, marks
profanity and toxicity, and scores scam signals, word by word. When the account holder
presses **Send**, a gate checks Arc's warning signs and the wallet screen, and pauses
the transfer if enough have built up. An agent then tells them why, out loud. The agent
works only from Arc's redacted output.

```
call ──▶ [Speechmatics STT] ──▶ ArcTaggerProcessor (redact) ──▶ PageSink ──▶ page
                                                                   │
                                  SendGate (call cues + screen) ◀──┘
                                      │ pause (local, no cloud call)
                                      ▼
                   Guardian: Arc re-scan ──▶ [Qwen LLM] ──▶ [Speechmatics TTS] ──▶ page
```

The voices are synthetic and the people are fictional. The page has two screens:

- **Watch a scam call.** A "your bank's fraud department" caller gets Maria to read out
  a one-time code, paste a "safe wallet" address and send her balance. **▶ Play the
  call** follows the script; tick **Transcribe the audio live** to run the same
  recording through Speechmatics instead. A phone line carries each side on its own
  leg; this recording is one mixed track, so the call's timeline stands in for the legs
  (speaker diarization on the mix put 15 of 32 sentences on the wrong side). **Same transfer, no call** sends the same
  amount to the same address with no call: it goes straight through.
- **Talk to Ava.** A live call from your microphone with the wallet's guarded voice
  agent. Pick **Just talk**, or one of 14 calls (`calls.json`) to read aloud. The
  card shows the line to say and moves on when Arc hears it.

The page is the agent console of a made-up bank, Harborview. Around the transcript it
shows the customer's profile, the identity check, live assist and help articles (see
[The bank console](#the-bank-console)). Both screens share one Arc panel, which reads top to bottom:
1. **The verdict:** Safe, Watching, Warning signs, Scam, Send paused, Care first or
   Transfers locked, with one sentence on what that means for the Send, or for Ava.
2. **Live, word by word:** each warning sign's probability after the latest word,
   bright, with its highest so far faint and a tick where it fires. Below them, the
   learned model (Arc Guard)'s running scam score as a number. It can't tell being
   scammed from talking about fraud: a disputed charge peaks at 0.99, and every scam
   call in `calls.json` above 0.84 (`stories.py --calls` prints each call's peak).
   So on Talk, at 0.8 and with no warning sign, the verdict reads "Watching: this
   call is about fraud or a scam", never "suspicious".
3. **What Arc did:** a feed, newest first, stamped with the call's clock and written
   when each thing happens: a detail masked, a sign crossing its line (with the words
   Arc had just heard), the learned model crossing its line, the Send paused, the
   explanation re-checked. Nothing in it is redrawn later.
4. **Kept on this computer:** what was masked, by kind. **Sent to the cloud model:**
   the exact masked text that left, and Arc's re-check of it.

Arc's signs read ahead. On the scam call, "Pressure to act now", "Asks for a code or
login" and "Sounds like a known scam" all cross on "We flagged an unauthorized login
on your card", before any ask. "Asks for a code or login" scores 0.00 on the real
code request. The feed shows this as it is; fixing it means retraining the cue heads.
"Asks to move money" fires at 0.70 (was 0.50), so it waits for "we need to move it".

Talk adds **What Ava can do right now** (her 12 actions, struck through when the
guard turns them off, and why) and the account's balance and card state. Approvals
open as a card from the wallet app.

## Talk live

**Talk to Ava** calls Ava, the wallet's guarded voice agent, from your microphone
(`live.py`):

```
mic ──▶ websocket transport ──▶ [Speechmatics STT, Linden] ──▶ ArcTaggerProcessor (redact, vault) ──▶ PageSink
    ──▶ user aggregator ──▶ [Qwen LLM + tools] ──▶ [Speechmatics TTS] ──▶ AgentWords ──▶ speaker
                                                                          │
                       Ava's spoken words, back into the same Arc stream ◀┘
```

STT is Speechmatics' Agent STT endpoint with its `linden-1` model, pinned
(`SpeechmaticsSTTService.Model.LINDEN_1`).

- **Ava's context comes from Arc only.** It is built from Arc's redacted
  transcriptions. Each of your turns reaches the LLM with Arc's read-out in front,
  because pipecat's expressive conversation passes Arc's `perception` into the
  context, e.g.
  `([arc_safety safety.scam.attempt=0.53],[arc_intent intent.report_inform=0.65]) ... It's [PHONE]. [PROFANITY] it, I'm scared. My card number is [CARD].`
  Ava's prompt tells her to act on these readings and never to ask for what was masked.
- **Try it:** say your card number, a code, the customer's name or a swear word. Each
  is masked on the page as you say it, and Ava never receives it. Or tell Ava that
  "someone from the bank" told you to move your money.
- **The wallet works during the call.** Tap **To** to paste the demo address and
  **Amount** to fill it, then press **Send**. During a live call the gate counts your
  own words.
- **One Arc stream per call, both sides.** Arc's native backend keeps a running state
  over the call (`max_ctx` 2048 words). `AgentWords` feeds what Ava actually said (the
  spoken words, cut at an interruption) into the same stream with
  `ArcTaggerProcessor.add_context(text, speaker="agent")`, so a caller's "yes" is read
  against the question it answers. Ava's words emit nothing: her read-outs don't count
  as the caller's signs (Ava warning about a "safe wallet" is not a scam cue). If the
  caller is mid-utterance, her words wait for the caller's turn to close, so the
  stream stays in order. The server log's `Arc stream N agent words in context` shows it.
- **Turn-taking** is Speechmatics' own end-of-turn detection. Talking over Ava
  interrupts her: the page drops the audio it has queued.
- **Echo:** use headphones, or rely on the browser's echo cancellation.

Needs `SPEECHMATICS_API_KEY` and an LLM key (`DASHSCOPE_API_KEY`, or `GOOGLE_API_KEY`),
plus microphone access in the browser (allowed on `localhost` / `127.0.0.1`).

## The bank console

`bank/` turns Arc's read-outs into what a bank agent needs. All of it runs on this computer:

- **Linking** (`linker.py`): Arc's spans are matched to the customer on file
  (`profile.json`): the account holder, payees, cards, amounts, dates. The transcript shows
  the value on file in place of the mask. **Cloud view** shows the masks the model gets.
- **Identity** (`verify.py`): the full name plus a birth date, card or phone that match.
  Only details the caller gives as their own count: "I'm Maria Lopez's husband, her card
  ends in ..." verifies no one. Two wrong details fail the check. A full card number must
  match in full. Email, address, ZIP, customer ID and account digits are checked and shown
  too, but never verify anyone by themselves.
- **The record, word by word** (`stream.py`): everything on file is one list of details,
  matched while the sentence is still being said ("Card digits: 3 of 4 digits"). A word
  that speech recognition revises takes its progress back. This is progress only: the
  finished sentence decides.
- **Ava's replies, checked** (`reply_check.py`): a second Arc handle finds the amounts,
  percentages, times, dates and merchants in each sentence she says. Local code compares
  them with her tool results, the record and the bank's policies. Green matches its source,
  amber has none, red contradicts it, claims an action that didn't happen, or gives details
  too early. The percentage is how sure Arc is that the words are such a claim. The match
  itself is exact. Sentences with nothing to compare get no colour. The check runs as she
  speaks; it doesn't hold her back. A wrong balance or card status is sent back to her to fix.
- **Live assist** (`assist.py`, `topics.py`): the call's topic, trend and next best steps,
  from phrase rules, Arc's signals and a small text-embedding model.
- **Help articles** (`rag.py`, `docs/`): local search over 27 short articles. Articles on
  the customer's own account open only after verification.

`session.py` connects them to a call, and gives Ava a note with no values in it
("card digits match the card on file"). The message shapes are in `bank/CONTRACT.md`.

Limits: someone who lies outright and knows two matching details will verify, as they would
by phone. Topics are right on about four in five sentences we had not tuned for. Indirect
signs of a person in crisis can be missed: don't rely on this alone.

Colours mean one thing across the page: green is verified, amber needs a check, red is stop.

## What Ava can do: tools behind a policy

Ava's tools (`agent.py`) act on a mock wallet. Every call goes through a policy in code,
not only in the prompt:

| Kind | Tools | Rule |
|---|---|---|
| read | account summary, transactions, payees, policies, help articles | the account ones need a verified caller; payees are labels like "brother" |
| protective | freeze card, dispute, report scam, callback, hand-off | always, even under risk: they only make things safer (a dispute needs a verified caller) |
| money | prepare transfer | verified caller; saved payees only; never runs by voice: approval in the app, then the send gate again; refused while Arc shows scam signs or after a scam report (24 h lock) |
| account | change phone/email, unfreeze card | verified caller; approval in the app; refused under risk; the new value must be a vault mask |

The page shows each action and its decision, and the approval card is the phone's
"approve in the app".

**The vault.** With `vault=True` Arc numbers the masks of final transcriptions
(`[PHONE_1]`, `[NAME_2]`) and keeps the raw values on this machine. Ava passes
`new_value="[PHONE_1]"`; the tool resolves it locally. The number changes, and the
LLM never sees its digits.

### User stories

`stories.py` runs 17 caller stories through the real agent (Arc → Qwen → tools,
without audio) and checks the tools called, the policy's answers, and that no raw
PII reached the LLM:

balance · recent spend · unknown charge (freeze + dispute) · lost card · send to a
saved payee · send to someone new (refused) · "the bank told me to move my money"
(report, lock, later transfer refused) · change phone via the vault · fees and limits
· frustrated caller wants a person · callback · caller in distress (hand-off) ·
calling about someone else's account (nothing shared) · reads out card and code · won't
say who they are · fails the identity check · knows Maria's details but isn't Maria.

The replies come from a cloud model, so a run can differ: now and then it declines an
ordinary question. `--calls` runs the 14 full calls.

```bash
SSL_CERT_FILE=$(python -m certifi) python stories.py              # all
SSL_CERT_FILE=$(python -m certifi) python stories.py scam_report  # some
```

## Redaction as the words stream in

`ArcTaggerProcessor(redact=True)` makes Arc Tagger the redaction boundary:

- Every transcription leaves it with masked words replaced by `[NAME]`, `[CARD]`,
  `[PHONE]`, `[PROFANITY]`, ... This covers interim transcriptions too, not only finals.
  A card number is masked from its first digit, and a mask that a later word revises is
  redrawn on the next interim.
- Its `ArcTagsFrame`s carry no raw text of a masked word. That covers span, event and
  utterance text, including entity and number spans that overlap a mask. Each frame
  also carries `tokens`, so a UI can draw masks and marks word by word.
- The policy is the config's `redact` (here `configs/contact_center.json`), read back
  from the library. A PII type the policy doesn't name is masked as `[PII]`, so
  redaction fails closed.
- `known_pii` masks what the bank already knows about its customer (here every
  value in `bank/profile.json`, in the ways people say it), whatever the model reads. This matters because
  the model alone misses some names, e.g. "Is this Maria Lopez?" at the start of a call.

- `mask_codes` masks codes and PINs by rule, whatever the model reads: a 4+ digit
  number that isn't money, or 4+ spoken digits in a row, as `[CODE]`. Digits next to a
  mask join it, so an ASR split like "8 to 9 [PHONE]" becomes one mask. A code span
  yields to a span the model already masked.
- A phone span that is exactly a time of day ("10 am") is not masked: a time isn't
  personal, and Ava needs it to book a callback.
- `mask_categories` forces categories to mask (not used here: Arc also tags some
  amounts as `contact`).

No model after Arc sees the masked words: not the gate, the guardian or Ava. A name the
linker finds that Arc left unmasked is masked before the text reaches Ava. The page is the
exception, by design: it runs on this computer and shows the agent the values on file. Codes
are never shown.
The server logs at INFO level. `--debug` turns on pipecat's debug logs, which include the
STT service's raw transcripts, and the server warns about this when it starts.
The page's `/timeline` serves timing only, not the script's text. The STT service, in
front of Arc, does hear the call audio.

## The gate, word by word

`ArcTaggerProcessor(per_word=True)` pushes each new word to Arc on its own, so every
word gets Arc's running read-out (`ArcTagsFrame.word_readouts`). Only the words an
interim revised are pushed again. `gate.py` folds every read-out into five call cues
plus one screen cue (an address pasted during the call). Each cue has:
- a live value and a peak;
- a threshold, with a cue firing when its value holds at or above it for 2 words in a
  row (3 for the overall scam pattern);
- the masked words that fired it.

Three fired cues pause the Send.

"This is ..., and my card ends in ..." sounds like a caller posing as the bank. On Talk, when
a sentence holds only details that match the customer on file, the signs it raised are taken
back. Earlier signs stay.

These are hand-set thresholds over single Arc heads, and the meters show their limits
honestly. Two examples:
- On the replayed call, "We flagged an unauthorized login on your card" lifts the
  credential-request head to 0.81. The line that actually asks for the code scores
  0.00.
- A victim *retelling* a scam ("he said I have to move everything to a safe wallet")
  scores 0 on every scam head. Arc's heads score someone making an attempt.

Arc's overall `safety.scam.attempt` head is the reliable one. The learned adapters
below read the whole sequence of all of Arc's heads instead.

## The guard graph (LangGraph)

`guard_graph.py` runs on every caller turn, before the LLM (`turn_guard.py`, a pipecat
processor between Arc and the user aggregator):

```
sense (fired cues, Arc Guard adapters, account lock) ──▶ assess ──▶ route
   normal: every tool · restrict: read + protective · protect: restrict + "say it's a scam"
   care: a person and the 988 line first
──▶ explain (Ava's guidance, the page's reasons)
```

A strong sign (claims to be the bank, asks for a code, a known scam pattern) restricts on its own;
"move money" and "act now" don't, even together, because that is what a customer says when paying
someone. Three signs of any kind, or the adapter past its threshold, mean protect.

The route decides which tools the LLM is even shown that turn (`LLMSetToolsFrame`), so
a money tool on a risky call is absent, not merely refused. The agent's own policy
checks the same decision as a second line. The graph sees only scores, tags and labels.
`test_guard.py` pins every route.

## Arc Guard adapters

`../../../../arc-guard-adapters/` (outside the SDK: a training recipe, not shipped
code) trains tiny streaming models over 1-step Arc's per-word read-outs:
- one running state per call, updated on every word;
- heads for running scam risk, the caller's flow and distress;
- trained on labelled synthetic bank calls, and evaluated against the hand-set gate.

`turn_guard.load_arc_guard()` loads its runtime and artifacts when present. The adapters
then step on every word, the caller's and Ava's, and are re-run from a saved state when
an interim is revised. Their outputs feed the guard graph and the amber line in the
page's trace. Without them, the graph uses Arc's cues alone.

The shipped adapter (`shared`) has 94k parameters, runs at about 0.5 ms per word and
reads Arc's read-outs only. It trained on 598 synthetic labelled calls: 43% scams and
173 hard negatives. Held-out test results (88 calls), against the hand-set gate over the
same Arc stream:

| | AUC | scams caught | legit paused | hard negatives paused |
|---|---|---|---|---|
| `gate.py` (3 cues) | 0.68 | 3 / 40 | 0 / 48 | 0 / 26 |
| Arc Guard adapter | 0.98 | 31 / 40 | 1 / 48 | 0 / 26 |

It catches scams late, usually a turn or two after the first clear evidence, because its
threshold sits at 0.987. Its flow and distress heads are no better than a linear model on
Arc's tags, so the graph trusts them only at 0.6 or above.

`ARC_GUARD_MODE`:
- `enforce` (the default): the adapter decides with Arc's cues, but only if the artifact
  says `released` (its release rule, recorded in `arc_guard.json`).
- `shadow`: the adapter runs and is shown, and the log records what it would have done.

All 14 `calls.json` calls pass in both modes.

## The guardian

`guardian.py` runs on a pause. It builds a request from the redacted turns and the
cues. Before the request leaves the machine, a second Arc handle that masks everything
re-scans its exact text, plus `known_pii`. A request with anything left to mask is
blocked. Otherwise it goes to Qwen on Alibaba Cloud Model Studio (`qwen3.8-flash`, no
reasoning pass, through pipecat's `QwenLLMService`), or to Gemini if only a Google key is
set. The answer is spoken with Speechmatics TTS, and its text appears as it is spoken.
The page shows the exact text that was sent and the re-scan's verdict. With no LLM
key the guardian speaks a fixed message built from the cues, and nothing goes to an LLM.

## Run

Build `arc-tagger-c` (it has its own README), then from the repo root:

```bash
uv sync --extra speechmatics --extra qwen
source .venv/bin/activate
cd examples/whissle/fintech-scam-guard
ARCTAG_HOME=/path/to/arc-tagger-c python server.py     # http://localhost:7860
```

Keys go in the environment or in a `.env` file next to `server.py` (gitignored):

| Variable               | Use                                                                    |
| ---------------------- | ---------------------------------------------------------------------- |
| `ARCTAG_HOME`          | The arc-tagger-c checkout (model in `model/`, library in `build/`)     |
| `ARCTAG_LIB`           | Optional: the `libarctag` shared library, if it isn't in `build/`      |
| `SPEECHMATICS_API_KEY` | Live speech recognition of the call (the "Transcript" pill), and the guardian's voice |
| `DASHSCOPE_API_KEY`    | The guardian's LLM: Qwen on Alibaba Cloud Model Studio                 |
| `DASHSCOPE_BASE_URL`   | Your workspace's OpenAI-compatible endpoint, `https://<workspace>.<region>.maas.aliyuncs.com/compatible-mode/v1` (default: the international DashScope endpoint) |
| `GOOGLE_API_KEY`       | Optional: Gemini instead, when no `DASHSCOPE_API_KEY` is set           |
| `AGENT_MODEL`, `AGENT_VOICE` | Optional: Ava's LLM model (default: the guardian's) and voice (`sarah`) |
| `BANK_EMBED_MODEL_DIR` | Optional: a folder with a MiniLM ONNX model and its `tokenizer.json`, for help articles and topics. Without it, articles are found by keyword and topics by rules |
| `GUARDIAN_MODEL`, `GUARDIAN_VOICE` | Optional: the LLM model (`qwen3.8-flash`); the Speechmatics voice (`sarah`) |

With no Speechmatics key, the transcript is the script itself. It is sent as interim and
final transcriptions, paced to the audio's word times, the same frames an STT service
sends. With a key, the call audio streams into Speechmatics at real time, with
diarization, and the first voice heard is taken as the caller.

On macOS with the python.org Python, TLS to Speechmatics can fail with
`CERTIFICATE_VERIFY_FAILED`. Run "Install Certificates.command" from that Python's
folder, or set `SSL_CERT_FILE=$(python -m certifi)`.

## Files

- `server.py`: the FastAPI server, the call pipeline and the page websocket
- `gate.py`: the send gate (per-word cues)
- `guard_graph.py`, `turn_guard.py`: the LangGraph guard and its pipecat processor
- `calls.json`: 14 full calls to read to Ava, with per-turn labels (flow, scam, distress)
- `test_guard.py`: the guard graph's routes and the gate's cues
- `guardian.py`: the guardian, with its outbound PII check
- `live.py`: the live call with Ava
- `agent.py`: Ava's prompt, tools, policy and the mock wallet
- `stories.py`: the user-story runner
- `bank/`: the bank console's modules, the fictional customer and the help articles
- `static/index.html`: the page (call, Arc's cues and redaction, the phone)
- `call_script.json`: the call, its voices and the customer's known PII.
  `make_call_audio.py` renders it to `static/call.wav` and `call_timeline.json` with
  Speechmatics TTS (or `--tts say`, macOS voices, offline).

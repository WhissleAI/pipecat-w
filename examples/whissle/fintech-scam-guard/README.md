# Fintech scam guard: a bank's voice agent behind Whissle 1-step Arc

Lulu answers the phone for Harborview, a made-up bank. Whissle 1-step Arc Tagger reads the
caller's words as they stream in from speech recognition, on this computer. It masks PII and
profanity word by word, so the language model that runs Lulu never receives it. Local code
then checks who is calling against the record, and decides which tools Lulu may use.

```
caller ──▶ [Speechmatics STT] ──▶ ArcTaggerProcessor (redact, vault) ──▶ bank session ──▶ guard ──▶ [Qwen LLM + tools]
                                                                              │
                                                                              └──▶ page (the bank's console)
```

The page has two screens, and one console for both:

- **Sample calls.** Six recorded calls (`bank_calls.json`): a charge Maria didn't make, an
  impostor, Maria coached by a scammer, her son calling for her, a payment to her brother, and
  a new phone number. **Only the two recorded voices go in.** Both sides go through speech
  recognition in real time. Arc, the bank's checks, the guard, the language model and its tool
  calls all run live, and the page shows what they return. Lulu's next line waits for the
  model's decision. Because her voice is recorded, the model's own wording is not used, only
  its tool calls.
- **Talk to Lulu.** A live call from your microphone. Pick **Just talk**, or one of 14 calls
  (`calls.json`) to read aloud.

One mistake is planted, in the recording of the first call: Lulu says $989 for an $899 charge,
to show the reply check catching it.

## What the console shows

Two questions, answered separately:

- **Caller:** Not verified yet, Checking, One detail wrong, Verified, Not verified, or Not the
  account holder. This comes from comparing what was said with the record.
- **Is the caller being scammed?** No signs so far, Possible scam, Likely scam, Scam reported,
  or Care first. It changes when the caller describes a scam, or Arc's score crosses its threshold.

Below them: what was masked, and an activity list with the call's clock. The card at the end is
read from what happened on the call (`outcome.py`), with why each answer was given. **Details** (or the D key) adds Arc's
readings, Lulu's allowed tools, the last text the model received, and the measured speed.

Colours have one meaning each: green matches, amber needs a check, red is wrong, teal is masked.

## Talk live

**Talk to Lulu** calls Lulu, the wallet's guarded voice agent, from your microphone
(`live.py`):

```
mic ──▶ websocket transport ──▶ [Speechmatics STT, Linden] ──▶ ArcTaggerProcessor (redact, vault) ──▶ PageSink
    ──▶ user aggregator ──▶ [Qwen LLM + tools] ──▶ [Deepgram Flux TTS] ──▶ AgentWords ──▶ speaker
                                                                          │
                       Lulu's spoken words, back into the same Arc stream ◀┘
```

STT is Speechmatics' Agent STT endpoint with its `linden-1` model, pinned
(`SpeechmaticsSTTService.Model.LINDEN_1`).

- **Lulu's context comes from Arc only.** It is built from Arc's redacted
  transcriptions. Each of your turns reaches the LLM with Arc's read-out in front,
  because pipecat's expressive conversation passes Arc's `perception` into the
  context, e.g.
  `([arc_intent intent.report_inform=0.65],[arc_emotion affect.emotion.fear=0.70]) ... It's [PHONE_1]. [PROFANITY] it, I'm scared.`
  Arc's scam scores go to the guard instead: see [The guard graph](#the-guard-graph-langgraph).
- **Try it:** say your card number, a code, the customer's name or a swear word. Each
  is masked on the page as you say it, and Lulu never receives it. Or tell Lulu that
  "someone from the bank" told you to move your money.
- **One Arc stream per call, both sides.** Arc's native backend keeps a running state
  over the call (`max_ctx` 2048 words). `AgentWords` feeds what Lulu actually said (the
  spoken words, cut at an interruption) into the same stream with
  `ArcTaggerProcessor.add_context(text, speaker="agent")`, so a caller's "yes" is read
  against the question it answers. Lulu's words emit nothing: her read-outs don't count
  as the caller's signs (Lulu warning about a "safe wallet" is not a sign). If the
  caller is mid-utterance, her words wait for the caller's turn to close, so the
  stream stays in order. The server log's `Arc stream N agent words in context` shows it.
- **Arc picks how Lulu sounds** (`voice.py`). Flux has no emotion tags and reads them aloud,
  so the tone is sent as settings, one request per sentence, and the model's text is untouched:

  | The call | Tone | Speed | Expressivity |
  | --- | --- | --- | --- |
  | Nothing unusual | normal | 1.0 | 0 |
  | Warning signs, a scam described or reported, or a failed identity check | clear | 0.9 | 0 |
  | A person in crisis, hard news, or a clearly negative turn | gentle | 0.95 | -1 |

  A sentence with figures is 0.1 slower. Arc reads the words, not the caller's voice, and its
  emotion head alone is too weak for this ("She's in the hospital" reads as happy), so hard
  news is also matched by words on this computer. Expressivity is a beta setting; Deepgram
  validates only 0 for production. The page shows the tone next to Lulu's name when it isn't
  normal. Without `DEEPGRAM_API_KEY`, Lulu uses a Speechmatics voice with no tones.
- **Turn-taking** is Speechmatics' own end-of-turn detection. Talking over Lulu
  interrupts her: the page drops the audio it has queued.
- **Echo:** use headphones, or rely on the browser's echo cancellation.

Needs `SPEECHMATICS_API_KEY`, `DEEPGRAM_API_KEY` for Lulu's voice, and an LLM key (`DASHSCOPE_API_KEY`, or `GOOGLE_API_KEY`),
plus microphone access in the browser (allowed on `localhost` / `127.0.0.1`).

## The bank console

`bank/` turns Arc's read-outs into what a bank agent needs. All of it runs on this computer:

- **Linking** (`linker.py`): Arc's spans are matched to the customer on file
  (`profile.json`): the account holder, payees, cards, amounts, dates. The transcript shows
  the value on file in place of the mask. **AI model's view** shows the masks the model gets.
- **Identity** (`verify.py`): the full name plus a birth date, card or phone that match.
  Only details the caller gives as their own count: "I'm Maria Lopez's husband, her card
  ends in ..." verifies no one. Two wrong details fail the check. A full card number must
  match in full. Email, address, ZIP, customer ID and account digits are checked and shown
  too, but never verify anyone by themselves.
- **The record, word by word** (`stream.py`): everything on file is one list of details,
  matched while the sentence is still being said ("Card digits: 3 of 4 digits"). A word
  that speech recognition revises takes its progress back. This is progress only: the
  finished sentence decides.
- **Lulu's replies, checked** (`reply_check.py`): a second Arc handle finds the amounts,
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

`session.py` connects them to a call, and gives Lulu a note with no values in it
("card digits match the card on file"). The message shapes are in `bank/CONTRACT.md`.

Limits: someone who lies outright and knows two matching details will verify, as they would
by phone. Topics are right on about four in five sentences we had not tuned for. Indirect
signs of a person in crisis can be missed: don't rely on this alone.

## What Lulu can do: tools behind a policy

Lulu's tools (`agent.py`) act on a mock wallet. Every call goes through a policy in code,
not only in the prompt:

| Kind | Tools | Rule |
|---|---|---|
| read | account summary, transactions, payees, policies, help articles | the account ones need a verified caller; payees are labels like "brother" |
| protective | freeze card, dispute, report scam, callback, hand-off | always, even under risk: they only make things safer (a dispute needs a verified caller) |
| money | prepare transfer | verified caller; saved payees only; never runs by voice: approval in the app, checked again then; refused once the caller describes a scam, and for 24 h after a report |
| account | change phone/email, unfreeze card | verified caller; approval in the app; refused under risk; the new value must be a vault mask |

The page shows each action and its decision, and the approval card is the phone's
"approve in the app".

**The vault.** With `vault=True` Arc numbers the masks of final transcriptions
(`[PHONE_1]`, `[NAME_2]`) and keeps the raw values on this machine. Lulu passes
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
  personal, and Lulu needs it to book a callback.
- `not_pii` lists names that are never masked, here Lulu's own.
- `mask_categories` forces categories to mask (not used here: Arc also tags some
  amounts as `contact`).

No model after Arc sees the masked words: not the guard, not Lulu's. A name the
linker finds that Arc left unmasked is masked before the text reaches Lulu. The page is the
exception, by design: it runs on this computer and shows the agent the values on file. Codes
are never shown.
The server logs at INFO level. `--debug` turns on pipecat's debug logs, which include the
STT service's raw transcripts, and the server warns about this when it starts.
The STT service, in
front of Arc, does hear the call audio.

## The guard graph (LangGraph)

`guard_graph.py` runs on every caller turn, before the LLM (`turn_guard.py`, a pipecat
processor between Arc and the user aggregator):

```
sense (what the caller described, Arc's scam score, account lock) ──▶ assess ──▶ route
   normal: every tool · restrict: no money or account changes · protect: also say it's a scam
   care: a person and the 988 line first
──▶ explain (Lulu's guidance, the page's reasons)
```

The route decides which tools the LLM is even shown that turn (`LLMSetToolsFrame`), so a money
tool on a risky call is absent, not merely refused. The agent's own policy is a second line.

No separate model directs the call. Rules in code decide; Arc Tagger gives them two things to go by, and
the LLM only talks. `bank/assist.py` looks for a scam the caller *describes*: a safe wallet, a code someone
wants, secrecy, remote access. Arc's scam score covers what no rule spells out.

| Rule | When | Result |
|---|---|---|
| `no_signs` | neither | every tool |
| `described_but_low_score` | one described sign, but Arc's score is low | every tool |
| `described_one_sign` | the caller describes a scam, one sign | payments and account changes off |
| `arc_score` | Arc's score crossed its threshold | payments and account changes off |
| `described_two_signs`, `described_and_arc` | two signs, or one and Arc | off, and Lulu says it's a scam (two signs with a low score: off only) |
| `scam_report_lock` | a scam was reported | off for 24 hours |
| `crisis_words` | words of crisis | a person and the 988 line first |

Arc's older per-sentence scam tags decide nothing. They were trained on a scammer phoning a victim, and
this is the other way round: "Hello, this is ..." then reads as posing as someone.

A caller who gives their name and card in the middle of a scam dips the score for that turn, so each
score counts for one turn more. One described sign is ignored while the score is under 0.30.

`eval_guard.py` measures the whole guard on labelled calls, with the real Arc. These 200 calls were
opened once, after the model, threshold and rules were final:

| | Scam calls caught | Ordinary calls stopped by mistake |
|---|---|---|
| Rules alone | 10 of 100 | 14 of 100 |
| Rules and Arc's score (this demo) | 52 of 100 | 18 of 100 |

**It misses about half the scams, and most of the mistakes come from the rules.** The calls used for
choosing the threshold looked better (116 of 140 caught). All of them are synthetic. Don't rely on this with
real customers: measure on real calls first.

## One model: Arc Tagger

The same Arc Tagger that masks the words scores the call. From version 0.7 it has a running tag for
"this customer is being scammed" (`safety.scam_call`) and 13 cues behind it, such as secrecy or a request
for a code (`safety.scam_cue`). They are read after every word, with Lulu's words as context. An older
Arc Tagger has no such tags; the demo then runs on the rules alone.

It replaces a separate add-on model. On the same 200 calls:

| | Scam calls caught | Ordinary calls flagged |
|---|---|---|
| The separate add-on (before) | 8 of 100 | 17 of 100 |
| Arc Tagger's own score | 50 of 100 | 7 of 100 |

Short calls are the weak spot: 17 of 50 scams caught under 80 words. The score comes with Arc's banking
model, a preview; see [Choose Arc's model](#choose-arcs-model).

## Why the answer was no: the decision record

`decision_log.py` saves one line per decision in `decisions/<call>.jsonl` (gitignored): every caller turn,
and every payment, contact change or card unfreeze, allowed or not. Each line has:

- what was asked, and whether it was blocked, sent for approval, approved or declined, and by whom (a rule or the customer)
- the rule that decided, and the signs it went by
- Arc's score, its threshold, the cues and the word it was read at
- the identity level, the tools that were off, and the turn
- the model's version and file hash, and a hash of the rule files

**No personal data.** A line holds no words from the call and no names, numbers or new contact details.
A payee is its id. Only listed fields can be written.

**No record, no payment.** If the line can't be saved, the payment or change doesn't go ahead.

**Edits show.** Each line carries the hash of the one before. Cutting lines off the end doesn't show by
itself, so the server logs the last hash when a call ends: keep it, or the lines, in write-once storage.

```bash
python decision_log.py show decisions/<call>.jsonl
python decision_log.py verify decisions/<call>.jsonl
```

The card at the end of a call shows the same under "Why each answer was given".

## Run

Build `arc-tagger-c` and fetch a model (it has its own README), then from the repo root:

```bash
uv sync --extra speechmatics --extra qwen
source .venv/bin/activate
cd examples/whissle/fintech-scam-guard
ARCTAG_HOME=/path/to/arc-tagger-c python server.py     # http://localhost:7860
```

### Choose Arc's model

| Model | Fetch it, in the `arc-tagger-c` checkout | Run it |
|---|---|---|
| **banking** (preview) | `ARCTAG_KEY=... ./scripts/fetch_banking.sh`, with a key from Whissle | `python server.py --model banking` |
| **standard** | `./scripts/fetch_model.sh`, with a Hugging Face token | `python server.py --model standard` |

Without `--model`, the demo takes the banking model when it's there. The standard model masks and tags the
same way but has no scam score, so the rules decide alone. In your own pipeline, pass the name to the service:
`ArcTaggerProcessor(model_dir="banking", ...)`.

Keys go in the environment or in a `.env` file next to `server.py` (gitignored):

| Variable               | Use                                                                    |
| ---------------------- | ---------------------------------------------------------------------- |
| `ARCTAG_HOME`          | The arc-tagger-c checkout (model in `model/`, library in `build/`)     |
| `ARCTAG_MODEL`         | Arc's model: `banking`, `standard` or a folder                         |
| `ARCTAG_LIB`           | Optional: the `libarctag` shared library, if it isn't in `build/`      |
| `SPEECHMATICS_API_KEY` | Speech recognition, for sample and live calls |
| `DEEPGRAM_API_KEY`     | Lulu's voice (Deepgram Flux), live and in `make_call_audio.py` |
| `DASHSCOPE_API_KEY`    | Lulu's LLM: Qwen (`qwen3.8-flash`) on Alibaba Cloud Model Studio |
| `DASHSCOPE_BASE_URL`   | Your workspace's OpenAI-compatible endpoint, `https://<workspace>.<region>.maas.aliyuncs.com/compatible-mode/v1` (default: the international DashScope endpoint) |
| `GOOGLE_API_KEY`       | Optional: Gemini instead, when no `DASHSCOPE_API_KEY` is set           |
| `AGENT_MODEL`, `AGENT_VOICE` | Optional: Lulu's LLM model (default: `qwen3.8-flash`) and Flux voice (`flux-heather-en`) |
| `BANK_EMBED_MODEL_DIR` | Optional: a folder with a MiniLM ONNX model and its `tokenizer.json`, for help articles and topics. Without it, articles are found by keyword and topics by rules |

Without the speech and LLM keys, the page opens but no call can start.

A sample call uses two speech recognition streams, one per person. An account limited to two
can run one call at a time, so the server leaves a short gap between calls.

`demo_call.py [ID ...]` runs sample calls without the page and prints PASS or FAIL against what
should happen. It uses the real services. The model's tool calls can vary from run to run: it
sometimes says "I'm updating that now" and calls nothing, so it is reminded once and must then pick a tool. If it still
doesn't act, the page says so ("Caught"): nothing is filled in for it.

On macOS with the python.org Python, TLS to Speechmatics can fail with
`CERTIFICATE_VERIFY_FAILED`. Run "Install Certificates.command" from that Python's
folder, or set `SSL_CERT_FILE=$(python -m certifi)`.

## Files

- `server.py`: the FastAPI server, the call pipeline and the page websocket
- `guard_graph.py`, `turn_guard.py`: the LangGraph guard and its pipecat processor
- `calls.json`: 14 full calls to read to Lulu, with per-turn labels (flow, scam, distress)
- `test_guard.py`: the guard graph's routes, and claims Lulu makes without a tool
- `demo_call.py`: plays the sample calls; run it alone to check them
- `outcome.py`: how a call ended
- `eval_guard.py`, `openings.json`: the false-alarm measurement
- `live.py`: the live call with Lulu
- `voice.py`: Lulu's voice and its tones
- `agent.py`: Lulu's prompt, tools, policy and the mock wallet
- `stories.py`: the user-story runner
- `bank/`: the bank console's modules, the fictional customer and the help articles
- `static/index.html`, `static/app/`: the page
- `bank_calls.json`: the sample calls' scripts. `make_call_audio.py [ID ...]` records them, one
  clip per line, to `static/calls/` and `bank_calls_timeline.json`, with Lulu in the tones Arc picks.

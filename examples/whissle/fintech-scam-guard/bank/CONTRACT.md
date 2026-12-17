# Banking application contract

Shared by every module in `bank/` and by the page. Change it only with the integrator.

## Privacy rule (never broken)

Original PII values (names, digits, dates, phones, addresses) exist only on this
computer: in Arc's `PiiVault`, in `profile.json`, and on the local agent page. The
cloud LLM receives masks (`[NAME_1]`, `[CARD]`) and *outcomes* ("caller verified as the
account holder", "payee resolved to: brother"), never values. Every module that builds
text for the LLM must take masked text in and put masked text out.

## Arc input (what modules receive)

Arc's per-update output (`ArcTagsFrame.update`), as in `../../../src/pipecat/services/whissle/arc_tagger.py`:

- `spans`: `{type, family, start, end, text, score, thr, alt?}`. Families used here:
  `entity` (`entity.mention.person|organization|location|…`), `number`
  (`entity.number.money|id_pii|date|…`, `entity.numeral`), `pii`
  (`safety.pii.private_name|card_account_number|phone_number|date_of_birth|email|street_address|…`).
  On the redacting path `text` is the mask; the original is in the vault (`PiiVault.peek(mask)`).
- `utterances` (closed sentences): `{start, end, text, intent:[{tag,p,thr,on}], act:[…],
  safety:[…], emotion:[…], valence:[…], calibrated:{…}}`. Intents are coarse
  (`intent.request_information`, `intent.request_action`, `intent.schedule_arrange`, …).
- `current`: the open utterance's running read-out, same keys without text.

`speaker`: `"caller"` / `"user"` (Watch: caller = the other party, user = Maria;
Talk: user = the customer speaking to Lulu).

## Module APIs

### `bank/linker.py`
```python
load_profile(path=None) -> dict
link_span(span: dict, original: str | None, profile: dict, speaker: str | None) -> Link | None
# Link = {"start","end","kind","status","display","field","confidence","masked"}
# kind:   person | payee | merchant | card | account | money | date | phone | email | address | org
# status: verified (matches the customer on file) | known (a payee/merchant/account on file)
#         | mismatch (claims a profile field but the value differs) | unknown (not on file) | info
# display: what the LOCAL page shows, e.g. "Maria Lopez · account holder", "Jake Lopez · payee (brother)",
#          "Visa ••4412 · on file", "$42.00". May contain originals: page only, never the LLM.
# claim:  "self" (the speaker gave it as their own) | "mention" (someone else's, or just said); only
#         "self" links verify. New contact details are status "info"; a bare "Visa" is card/known.
# field:  the profile field matched, e.g. "customer.name", "cards[0].last4", "payees[p1]"
llm_outcome(link) -> str | None   # masked, value-free phrase for the LLM, e.g. "card digits match the card on file"
```

### `bank/verify.py`
```python
class Verification:
    def __init__(self, profile): ...
    def observe(self, link: Link, speaker: str | None, at: float) -> list[dict]  # events that changed
    level -> "none" | "partial" | "verified" | "failed"
    factors -> [{"id","label","state":"pending|matched|mismatch","at","evidence",   # evidence: masked/value-free
                 "role":"name|strong|supporting",   # supporting details never verify or fail anyone
                 "mentioned": bool}]                # right, but said about someone else
    def snapshot(self) -> dict    # the `verify` message body
    def allows(self, scope: str) -> bool   # scope: "general" | "account"
```
Only the customer's own speech verifies (Talk: `user`; Watch: `user` = Maria). A caller
saying Maria's details proves nothing about the caller: on Watch, details the *caller*
says are links, never factors.

### `bank/stream.py`
```python
class Record:   # everything on file as one list of details; stateless, raw words, local only
    def read(self, words, prompt=None, new_contact=()) -> list[dict]
    # [{"id","label","have","need","unit","state":"matching|matched|off","start","end", …link fields}]
    def links(self, words, items) -> list[Link]   # interim links: full matches, payees, merchants
```
Raw words come from `ArcTaggerProcessor`'s `on_raw_words` event (`BankSession.attach(arc)`).

### `bank/reply_check.py`
```python
class ReplyCheck:
    async def check(self, text, facts: Facts) -> list[dict]
    # [{"start","end","state":"ok|warn|stop","label","detail","kind","p"}]   # p: Arc's span score, or None
agent_facts(agent, profile, policies) -> Facts   # tool results so far, the record, the policies
```

### `bank/rag.py`
```python
class DocIndex:
    def __init__(self, docs_dir, model_dir=None): ...   # local ONNX MiniLM, no network
    def search(self, query: str, k=3, scopes=("general",)) -> list[Hit]
# Hit = {"doc_id","title","section","snippet","score","scope","locked"}
# query is masked text. Account-scoped docs come back with locked=True unless "account" in scopes.
```

### `bank/assist.py`
```python
class LiveAssist:
    def __init__(self, profile): ...
    def observe(self, utterance: dict, speaker, links: list, verify_snapshot, route: str | None, rag_hits) -> dict
# returns the `assist` message body: top intent/act/emotion with p, a short trend,
# and up to 3 suggestions [{"id","text","why","priority": "now|next|info"}] for the human agent / Lulu.
```

## Server → page messages (WebSocket JSON)

| type | body |
|---|---|
| `profile` | `{customer:{name, id, segment, member_since, preferred_name, risk_flags, notes}, accounts:[{label,type,currency,balance,last4}], cards:[{brand,kind,last4,status}], payees:[{label,name,relation}], recent:[transactions…], details:[{id,value}], bank:{name,app}}` (local page only) |
| `entities` | `{speaker, final, items:[Link…]}`; `start`/`end` are Arc stream word positions, matching `tags.tokens[i].start/end` |
| `verify` | `Verification.snapshot()`: `{level, factors:[…], unlocks:["account"…], said_by_caller:[…]}` |
| `verify_live` | `{speaker, items:[{id,label,have,need,unit,state}]}` while a sentence is open; empty when it closes (local page only) |
| `reply_check` | `{target:"lulu"\|"guardian", items:[{start,end,state,label,detail,kind,p}]}`; for Lulu, `start`/`end` count the words of `live_agent_text` this call (local page only) |
| `assist` | `LiveAssist(profile, screen).observe(...)`: `{speaker, screen, turn, now:{intent,act,emotion,valence: {tag,label,p,on,clear}}, topic, topic_label, topic_why:[…], trend:{summary, signals:[{id,text,why}], valence_neg:[…]}, suggestions:[{id,text,text_llm,why,priority}] (≤3), ms}`. `label` is null unless Arc's `on` is set or the tag is the clear top; `p` always present. Topics: lost_card, dispute, transfer, fees_limits, contact_change, scam_report, crisis, balance (balance and activity), other. Only `text` may quote a link `display`; `text_llm` and `why` are value-free. |
| `rag` | `{query_masked, intent, hits:[Hit…], gated: "verify the caller to open account documents" \| null}`. A locked account hit has `snippet: ""` (title only) until verified. |

Existing messages (`tags`, `meter`, `decision`, `guard`, `scam_score`, `agent_action`, …) are unchanged.

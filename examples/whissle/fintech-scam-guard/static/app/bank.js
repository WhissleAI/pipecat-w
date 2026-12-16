// Banking panels for the scam-guard page: customer profile, entity badges in the
// transcript, identity checklist, live assist and retrieved documents.
// Plain ES module, no build step. Renders the server → page messages in bank/CONTRACT.md.
//
// Transcript contract (the integrator renders Arc tokens like this):
//   <div data-spk="user|caller"> … <span class="tok" data-s="START" data-e="END">word</span> … </div>
//   START/END are Arc stream word positions (tags.tokens[i].start/end). A masked token
//   keeps its own classes, e.g. <span class="tok m" data-s="3" data-e="5">[NAME_1]</span>.
//   data-spk on any ancestor is optional; when present it must match the entities speaker.

const NS = "bk";

// ---------- small helpers ----------
const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[c]));
const clock = s => (s == null || isNaN(s)) ? "" : `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`;
const conf = () => "";  // confidence is never a colour: green, amber and red mean verified, check, stop
const pct = p => `${Math.round(Math.max(0, Math.min(1, +p || 0)) * 100)}%`;
const initials = name => String(name || "?").split(/\s+/).filter(Boolean).slice(0, 2).map(w => w[0].toUpperCase()).join("");
const cap = s => s ? s[0].toUpperCase() + s.slice(1) : "";

function money(amount, currency = "USD") {
  const n = Number(amount);
  if (!isFinite(n)) return esc(amount);
  const abs = Math.abs(n).toLocaleString("en-US", {minimumFractionDigits: 2, maximumFractionDigits: 2});
  const sign = n < 0 ? "−" : "";
  return `${sign}$${abs}${currency === "USD" ? "" : ` ${esc(currency)}`}`;
}

// "intent.request_information" → "Request information"
function human(tag) {
  if (!tag) return "";
  const last = String(tag).replace(/^(intent|discourse\.act|discourse|affect\.emotion|affect\.valence|affect)\./, "");
  return cap(last.replace(/[._]/g, " "));
}

// mask chips: "[NAME_1]" → <span class="bk-mask">[NAME_1]</span>
const withMasks = s => esc(s).replace(/\[[A-Z][A-Z_0-9]*\]/g, m => `<span class="${NS}-mask">${m}</span>`);

const ICONS = {
  check: '<path d="M3.5 8.5l3 3 6-7" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>',
  warn: '<path d="M8 2.2l6.3 11H1.7z" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linejoin="round"/><path d="M8 6.4v3.2" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"/><circle cx="8" cy="11.6" r=".95" fill="currentColor"/>',
  cross: '<path d="M4.5 4.5l7 7M11.5 4.5l-7 7" stroke="currentColor" stroke-width="2" stroke-linecap="round"/>',
  ring: '<circle cx="8" cy="8" r="5" fill="none" stroke="currentColor" stroke-width="1.6"/>',
  lock: '<rect x="3.2" y="7" width="9.6" height="7" rx="1.6" fill="none" stroke="currentColor" stroke-width="1.6"/><path d="M5.3 7V5.2a2.7 2.7 0 015.4 0V7" fill="none" stroke="currentColor" stroke-width="1.6"/>',
  unlock: '<rect x="3.2" y="7" width="9.6" height="7" rx="1.6" fill="none" stroke="currentColor" stroke-width="1.6"/><path d="M5.3 7V5.2a2.7 2.7 0 015.2-1" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"/>',
  flag: '<path d="M4 14V2.5M4 3h7.5l-1.8 2.8L11.5 8.6H4" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linejoin="round" stroke-linecap="round"/>',
  search: '<circle cx="7" cy="7" r="4.2" fill="none" stroke="currentColor" stroke-width="1.6"/><path d="M10.2 10.2L13.5 13.5" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"/>',
  q: '<circle cx="8" cy="8" r="6" fill="none" stroke="currentColor" stroke-width="1.5"/><path d="M6.3 6.3a1.8 1.8 0 113 1.4c-.7.5-1.3.9-1.3 1.8" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"/><circle cx="8" cy="11.4" r=".85" fill="currentColor"/>',
  dot: '<circle cx="8" cy="8" r="2.6" fill="currentColor"/>',
};
const icon = (name, cls = "") => `<svg class="${NS}-ic ${cls}" viewBox="0 0 16 16" width="14" height="14" aria-hidden="true" focusable="false">${ICONS[name] || ""}</svg>`;

// Build a stable skeleton once per container; later renders only fill its parts, so
// aria-live regions persist (a replaced live region is often not announced).
function skeleton(el, kind, html) {
  if (el.dataset.bkKind !== kind) {
    el.dataset.bkKind = kind;
    el.classList.add(`${NS}-host`);
    el.innerHTML = html;
  }
  return sel => el.querySelector(`[data-part="${sel}"]`);
}

// ---------- 1. profile ----------
const CARD_STATUS = {active: "Active", frozen: "Frozen", locked: "Locked", lost: "Reported lost", closed: "Closed"};

export function renderProfile(el, msg) {
  if (!el || !msg) return;
  const c = msg.customer || {};
  const accounts = msg.accounts || [], cards = msg.cards || [], payees = msg.payees || [];
  const recent = (msg.recent || msg.transactions || []).slice(0, 3);
  const flags = c.risk_flags || [], notes = c.notes || [];
  const sub = [c.preferred_name && c.preferred_name !== c.name ? `Goes by ${c.preferred_name}` : null, c.id].filter(Boolean).join(" · ");

  el.dataset.bkKind = "profile";
  el.classList.add(`${NS}-host`);
  el.innerHTML = `
  <article class="${NS}-profile" aria-label="Customer profile">
    <div class="${NS}-label">Customer${msg.bank?.name ? ` · ${esc(msg.bank.name)}` : ""}</div>
    <header class="${NS}-pf-head" data-field="customer">
      <div class="${NS}-avatar" aria-hidden="true">${esc(initials(c.name))}</div>
      <div class="${NS}-pf-who"><h3>${esc(c.name || "Unknown caller")}</h3>${sub ? `<p>${esc(sub)}</p>` : ""}</div>
    </header>
    <dl class="${NS}-pf-meta">
      ${c.member_since ? `<div><dt>Member since</dt><dd>${esc(c.member_since)}</dd></div>` : ""}
      ${c.segment ? `<div><dt>Segment</dt><dd>${esc(c.segment)}</dd></div>` : ""}
    </dl>
    ${flags.length ? `<ul class="${NS}-flags" aria-label="Risk flags">${flags.map(f =>
      `<li class="${NS}-chip ${NS}-chip-amber">${icon("flag")}<span><span class="${NS}-sr">Risk flag: </span>${esc(f)}</span></li>`).join("")}</ul>` : ""}
    ${notes.length ? `<ul class="${NS}-notes" aria-label="Notes">${notes.map(n => `<li>${esc(n)}</li>`).join("")}</ul>` : ""}

    ${accounts.length ? `<section class="${NS}-pf-sec"><h4>Accounts</h4><ul class="${NS}-rows">${accounts.map((a, i) => `
      <li class="${NS}-row${i ? "" : ` ${NS}-keep`}" data-field="accounts[${i}] accounts[${esc(a.id || i)}]">
        <span class="${NS}-row-main"><b>${esc(a.label || a.type)}</b><small>${esc(a.type || "")}${a.last4 ? ` <span aria-label="ending in ${esc(a.last4)}">••${esc(a.last4)}</span>` : ""}</small></span>
        <span class="${NS}-num">${money(a.balance, a.currency)}</span>
      </li>`).join("")}</ul></section>` : ""}

    ${cards.length ? `<section class="${NS}-pf-sec"><h4>Card</h4><ul class="${NS}-rows">${cards.map((k, i) => `
      <li class="${NS}-row ${NS}-keep" data-field="cards[${i}] cards[${esc(k.id || i)}]">
        <span class="${NS}-row-main"><b>${esc(k.brand)} ${esc(k.kind || "")}</b><small><span aria-label="ending in ${esc(k.last4)}">••${esc(k.last4)}</span></small></span>
        <span class="${NS}-pill ${NS}-pill-${esc(k.status || "active")}">${esc(CARD_STATUS[k.status] || cap(k.status || "active"))}</span>
      </li>`).join("")}</ul></section>` : ""}

    ${payees.length ? `<section class="${NS}-pf-sec"><h4>Payees</h4><ul class="${NS}-rows ${NS}-rows-tight">${payees.map((p, i) => `
      <li class="${NS}-row" data-field="payees[${esc(p.id || i)}] payees[${i}]" data-name="${esc(p.name || "")}">
        <span class="${NS}-row-main"><b>${esc(p.name || p.label)}</b></span>
        <small class="${NS}-rel">${esc([p.label !== p.relation ? p.label : null, p.relation].filter(Boolean).join(" · "))}</small>
      </li>`).join("")}</ul></section>` : ""}

    ${recent.length ? `<section class="${NS}-pf-sec"><h4>Recent</h4><ul class="${NS}-rows ${NS}-rows-tight">${recent.map((t, i) => `
      <li class="${NS}-row" data-field="transactions[${esc(t.id || i)}] recent[${i}]">
        <span class="${NS}-row-main"><b>${esc(t.merchant || t.label)}</b><small>${esc(t.date || "")}</small></span>
        <span class="${NS}-num ${Number(t.amount) > 0 ? `${NS}-pos` : ""}">${money(t.amount, t.currency || "USD")}</span>
      </li>`).join("")}</ul></section>` : ""}
  </article>`;
}

// Mark profile rows a link resolved to (field "cards[0].last4" lights the cards[0] row).
export function markProfileLinks(profileEl, items) {
  if (!profileEl) return;
  for (const l of items || []) {
    if (!l?.field || !["verified", "known"].includes(l.status)) continue;
    // the page profile may carry no payee ids: a payee link also matches its row by name
    const name = ["payee", "merchant"].includes(l.kind) ? String(l.display || "").split(" · ")[0].trim() : "";
    for (const row of profileEl.querySelectorAll("[data-field]")) {
      const keys = row.dataset.field.split(" ");
      if (keys.some(k => l.field === k || l.field.startsWith(k + ".") || l.field.startsWith(k + "[")) ||
          (name && row.dataset.name === name)) row.classList.add(`${NS}-linked`);
    }
  }
}

// ---------- 2. entity badges in the transcript ----------
const RANK = {mismatch: 5, verified: 4, known: 3, unknown: 2, info: 1};
const KIND_GROUP = {person: "id", card: "id", account: "id", phone: "id", email: "id", address: "id", date: "id",
  payee: "payee", merchant: "org", org: "org", money: "money"};
const STATUS_SENTENCE = {verified: "Matches the customer on file.", known: "On file.", mismatch: "Doesn't match what's on file.",
  unknown: "Not on file.", info: "Detected by Arc."};
const STATE = new WeakMap();
let uid = 0;

function shortLabel(l) {
  if (l.label) return l.label;
  if (l.status === "mismatch") return "doesn't match";
  if (l.status === "unknown") return "not on file";
  if (l.kind === "card") return "card on file";
  if (l.kind === "account") return "account on file";
  const tail = String(l.display || "").split(" · ").slice(1).join(" · ");
  const payee = tail.match(/^payee\s*\(([^)]+)\)/i);
  if (payee) return `payee · ${payee[1]}`;
  if (l.kind === "payee") return "payee";
  if (tail === "account holder") return "name matches";  // giving the name proves nothing yet
  return tail || (l.status === "verified" ? "matches" : "on file");
}

// Agent view: the bank already has this value on file (or heard the name), so its own
// screen shows it in place of the mask. Codes are never shown. Cloud view keeps masks.
const SHOWN = new Set(["person", "payee", "merchant", "card", "phone", "email", "address", "date"]);
function resolvedValue(l) {
  if (!SHOWN.has(l.kind)) return null;
  if (!(["verified", "known"].includes(l.status) || (l.kind === "person" && l.status === "unknown"))) return null;
  const v = String(l.said || l.display || "").split(" · ")[0].trim();
  return v && !v.includes("[") ? v : null;
}
function showMask(tok) {
  if (tok.dataset.mask === undefined) return;
  tok.textContent = tok.dataset.mask; delete tok.dataset.mask;
  tok.classList.remove(`${NS}-resolved`); tok.removeAttribute("title");
}
function resolveTokens(root, toks, link) {
  const masked = toks.filter(t => (t.dataset.mask ?? t.textContent).trim().startsWith("["));
  const value = root.dataset.view === "cloud" || toks.length !== masked.length ? null : resolvedValue(link);
  masked.forEach((t, i) => {
    const mask = t.dataset.mask ?? t.textContent;
    if (!value || i) { showMask(t); return; }  // one value per phrase
    const text = value + (mask.match(/\]([^\w\s]*)\s*$/)?.[1] || "");
    if (t.dataset.mask === undefined) t.dataset.mask = mask;
    if (t.textContent !== text) t.textContent = text;
    t.classList.add(`${NS}-resolved`); t.title = `The cloud sees ${mask.trim()}`;
  });
}

/** "agent": values on file shown in place; "cloud": exactly the masks the language model gets. */
export function setTranscriptView(root, view) {
  if (!root) return;
  root.dataset.view = view; apply(root, stateFor(root));
}

function linkKey(l) { return `${l.speaker ?? "_"}:${l.start}-${l.end}`; }

function stateFor(root) {
  let st = STATE.get(root);
  if (!st) {
    st = {id: ++uid, final: new Map(), interim: new Map(), applying: false, raf: 0};
    st.observer = new MutationObserver(() => {
      if (st.applying || st.raf) return;
      st.raf = requestAnimationFrame(() => { st.raf = 0; apply(root, st); });
    });
    st.observer.observe(root, {childList: true, subtree: true});
    root.addEventListener("keydown", e => {
      if (e.key === "Escape" && e.target.classList?.contains(`${NS}-badge`)) hideTip();
    });
    STATE.set(root, st);
  }
  return st;
}

/** Merge an `entities` message into the transcript's link set and (re)mark its tokens.
 *  Interim messages replace the speaker's previous interim links; final ones commit
 *  and replace any older final link they overlap. Safe to call repeatedly. Tokens
 *  re-rendered later are re-marked automatically (MutationObserver). */
export function highlightEntities(transcriptEl, msg) {
  if (!transcriptEl) return;
  const st = stateFor(transcriptEl);
  const spk = msg?.speaker ?? null, skey = spk ?? "_";
  const items = (msg?.items || []).filter(l => l && Number.isFinite(+l.start) && Number.isFinite(+l.end))
    .map(l => ({...l, start: +l.start, end: +l.end, speaker: l.speaker ?? spk}));
  if (msg?.final === false) st.interim.set(skey, items);
  else {
    st.interim.delete(skey);
    for (const l of items) {
      for (const [k, old] of st.final) if (old.speaker === l.speaker && old.start < l.end && old.end > l.start) st.final.delete(k);
      st.final.set(linkKey(l), l);
    }
  }
  apply(transcriptEl, st);
}

/** Forget all links for a transcript (new call). */
export function clearEntities(transcriptEl) {
  const st = STATE.get(transcriptEl);
  if (!st) return;
  st.final.clear(); st.interim.clear(); apply(transcriptEl, st);
}

function apply(root, st) {
  st.applying = true;
  try {
    const links = [...st.final.values(), ...[...st.interim.values()].flat()];
    const byKey = new Map();
    for (const tok of root.querySelectorAll(".tok[data-s][data-e]")) {
      const s = +tok.dataset.s, e = +tok.dataset.e;
      const tspk = tok.closest("[data-spk]")?.dataset.spk ?? null;
      let best = null;
      for (const l of links) {
        if (!(s < l.end && e > l.start)) continue;
        if (tspk && l.speaker && tspk !== l.speaker) continue;
        if (!best || (RANK[l.status] || 0) > (RANK[best.status] || 0)) best = l;
      }
      const cls = [...tok.classList].filter(c => c.startsWith(`${NS}-`));
      if (!best) { showMask(tok); if (cls.length) { tok.classList.remove(...cls); delete tok.dataset.bk; } continue; }
      const k = linkKey(best);
      if (!byKey.has(k)) byKey.set(k, {link: best, toks: []});
      byKey.get(k).toks.push(tok);
    }

    const keep = new Set();
    for (const [k, {link, toks}] of byKey) {
      const group = KIND_GROUP[link.kind] || "id";
      const want = [`${NS}-ent`, `${NS}-g-${group}`, `${NS}-s-${link.status || "info"}`];
      toks.forEach((t, i) => {
        const extra = [...t.classList].filter(c => c.startsWith(`${NS}-`) && !want.includes(c));
        if (extra.length) t.classList.remove(...extra);
        t.classList.add(...want);
        t.classList.toggle(`${NS}-said-by-caller`, link.speaker === "caller" && link.status === "verified");
        t.classList.toggle(`${NS}-first`, i === 0);
        t.classList.toggle(`${NS}-last`, i === toks.length - 1);
        t.dataset.bk = k;
      });
      resolveTokens(root, toks, link);
      const id = `${NS}-b${st.id}-${k.replace(/[^a-zA-Z0-9-]/g, "_")}`;
      keep.add(id);
      const last = toks[toks.length - 1];
      let badge = root.querySelector(`#${CSS.escape(id)}`);
      // the other party saying the customer's details proves nothing about who they are
      const byCaller = link.speaker === "caller" && link.status === "verified";
      // right, but said about someone else ("her card ends in ..."): it proves nothing either
      const other = !byCaller && link.claim === "mention" && link.status === "verified";
      const sig = `${other}|${link.status}|${link.kind}|${link.display}|${link.label || ""}|${byCaller}`;
      if (!badge) {
        badge = document.createElement("button");
        badge.type = "button"; badge.id = id;
        badge.addEventListener("mouseenter", () => showTip(badge));
        badge.addEventListener("focus", () => showTip(badge));
        badge.addEventListener("mouseleave", hideTip);
        badge.addEventListener("blur", hideTip);
        badge.addEventListener("click", () => showTip(badge));
      }
      if (badge.dataset.sig !== sig) {
        badge.dataset.sig = sig;
        const status = link.status || "info";
        const inline = ["verified", "known", "mismatch"].includes(status);
        const ic = status === "mismatch" ? "warn" : status === "unknown" ? "q" : byCaller ? "ring" : other ? "warn" : inline ? "check" : "dot";
        badge.className = `${NS}-badge ${NS}-g-${group} ${NS}-s-${status}${byCaller || other ? ` ${NS}-by-caller` : ""}${inline ? "" : ` ${NS}-badge-mini`}`;
        badge.innerHTML = `${icon(ic)}${inline ? `<span>${esc(other ? "not their own" : shortLabel(link))}${byCaller ? ": caller knows" : ""}</span>` : ""}`;
        const conf = link.confidence != null ? ` Confidence ${pct(link.confidence)}.` : "";
        const said = byCaller ? "Said by the caller, so it verifies no one." : other ? "Right, but said about someone else. It verifies no one." : STATUS_SENTENCE[status] || "";
        badge.setAttribute("aria-label", `${link.display || shortLabel(link)}. ${said}${conf}`);
        badge.dataset.tip = link.display || shortLabel(link);
        badge.dataset.tipSub = `${said}${conf}`;
      }
      if (last.nextElementSibling !== badge || badge.previousSibling !== last) last.after(badge);
    }
    for (const b of root.querySelectorAll(`.${NS}-badge`)) if (!keep.has(b.id)) b.remove();
  } finally {
    st.observer.takeRecords();
    st.applying = false;
  }
}

// One shared tooltip on <body>, positioned fixed so scrolling containers can't clip it.
// Visual only (aria-hidden): the badge's accessible name already carries the same words.
let tipEl = null;
function showTip(badge) {
  if (!tipEl) {
    tipEl = document.createElement("div");
    tipEl.className = `${NS}-tip`; tipEl.setAttribute("aria-hidden", "true");
    document.body.appendChild(tipEl);
  }
  tipEl.className = `${NS}-tip ${[...badge.classList].filter(c => c.startsWith(`${NS}-s-`) || c.startsWith(`${NS}-g-`)).join(" ")}`;
  tipEl.innerHTML = `<b>${esc(badge.dataset.tip)}</b><span>${esc(badge.dataset.tipSub)}</span>`;
  tipEl.style.visibility = "hidden"; tipEl.classList.add("on");
  const r = badge.getBoundingClientRect(), w = tipEl.offsetWidth, h = tipEl.offsetHeight;
  const left = Math.max(8, Math.min(window.innerWidth - w - 8, r.left + r.width / 2 - w / 2));
  const top = r.top - h - 8 < 8 ? r.bottom + 8 : r.top - h - 8;
  tipEl.style.left = `${left}px`; tipEl.style.top = `${top}px`; tipEl.style.visibility = "";
}
function hideTip() { tipEl?.classList.remove("on"); }

// ---------- 3. identity checklist ----------
const LEVELS = {none: "Not verified", partial: "Partly verified", verified: "Verified", failed: "Failed"};
const FACTOR_LABELS = {name: "Full name", dob: "Date of birth", card_last4: "Card digits", phone: "Phone number",
  email: "Email", address: "Address", zip: "ZIP code", customer_id: "Customer ID", account: "Account digits"};
const SUPPORTING = ["email", "address", "zip", "customer_id", "account"];
const SECOND = ["dob", "card_last4", "phone"];
const STATE_WORD = {pending: "Waiting", matched: "Matched", mismatch: "Doesn't match", skipped: "Not needed",
  mentioned: "Not their own", matching: "", confirming: "Matches so far", off: "Doesn't match"};
// what the panel knows between messages: the record's values, the last decision, the open sentence's progress
const ID = new WeakMap();
const idState = el => ID.get(el) || (ID.set(el, {values: {}, last: {level: "none", factors: []}, live: {}}), ID.get(el));

/** The record's values on file, shown beside each detail (this screen is the bank's own). */
export function setIdentityDetails(el, details) {
  if (!el) return;
  const st = idState(el);
  st.values = Object.fromEntries((details || []).map(d => [d.id, d.value]));
  renderVerify(el, st.last);
}
/** Progress while a sentence is still being said. The decision comes with the next `verify`. */
export function renderVerifyLive(el, msg) {
  if (!el || msg.speaker !== "user") return;  // the other party's words move nothing here
  const st = idState(el);
  st.live = Object.fromEntries((msg.items || []).map(i => [i.id, i]));
  renderVerify(el, st.last);
}

export function renderVerify(el, msg) {
  if (!el || !msg) return;
  const st = idState(el); st.last = msg;
  if (!(msg.factors || []).length) st.live = {};
  const part = skeleton(el, "verify", `
    <section class="${NS}-verify" aria-label="Identity check">
      <div class="${NS}-head"><div class="${NS}-label">Identity</div>
        <span class="${NS}-level" data-part="level" role="status" aria-live="polite" aria-atomic="true"></span></div>
      <ol class="${NS}-checks" data-part="checks"></ol>
      <p class="${NS}-unlock" data-part="unlock"></p>
      <p class="${NS}-said" data-part="said" hidden></p>
    </section>`);

  const level = LEVELS[msg.level] ? msg.level : "none";
  const lv = part("level");
  if (lv.dataset.level !== level) {
    lv.dataset.level = level;
    lv.className = `${NS}-level ${NS}-lvl-${level}`;
    const ic = level === "verified" ? "check" : level === "failed" ? "cross" : level === "partial" ? "dot" : "ring";
    lv.innerHTML = `${icon(ic)}<span>${LEVELS[level]}</span>`;
  }

  const factors = msg.factors || [];
  const byId = Object.fromEntries(factors.map(f => [f.id, f]));
  const name = byId.name || {id: "name", label: FACTOR_LABELS.name, state: "pending"};
  const seconds = SECOND.map(id => byId[id] || {id, label: FACTOR_LABELS[id], state: "pending"});
  const others = SUPPORTING.filter(id => byId[id] || st.values[id]).map(id => byId[id] || {id, label: FACTOR_LABELS[id], state: "pending"});
  const secondDone = seconds.some(f => f.state === "matched");
  const row = (f, sub) => {
    const live = f.state === "matched" ? null : st.live[f.id];
    const state = live ? {matching: "matching", matched: "confirming", off: "off"}[live.state]
      : f.state === "pending" && f.mentioned ? "mentioned"
      : sub && secondDone && f.state === "pending" ? "skipped" : (STATE_WORD[f.state] ? f.state : "pending");
    const ic = {matched: "check", mismatch: "cross", off: "cross", mentioned: "warn", matching: "dot", confirming: "dot", pending: "ring", skipped: "ring"}[state];
    const word = state === "matching" ? `${live.have} of ${live.need} ${live.unit}` : STATE_WORD[state];
    const value = st.values[f.id];
    return `<li class="${NS}-check ${NS}-st-${state}">
      <span class="${NS}-check-ic">${icon(ic)}</span>
      <span class="${NS}-check-main"><b>${esc(f.label || FACTOR_LABELS[f.id] || human(f.id))}</b></span>
      <span class="${NS}-check-state" title="${esc(value || "")}">${state === "pending" && value ? `<span class="${NS}-sr">${word}, on file: </span>${esc(value)}` : word}</span>
      ${live ? `<span class="${NS}-meter" aria-hidden="true"><i style="width:${pct(live.have / live.need)}"></i></span>` : ""}
    </li>`;
  };
  part("checks").innerHTML = row(name) +
    `<li class="${NS}-group"><div class="${NS}-group-h">Plus one of</div><ol>${seconds.map(f => row(f, true)).join("")}</ol></li>` +
    (others.length ? `<li class="${NS}-group"><div class="${NS}-group-h">Also checked</div><ol>${others.map(f => row(f)).join("")}</ol></li>` : "");

  const unlocks = msg.unlocks || [];
  const un = part("unlock");
  un.className = `${NS}-unlock${unlocks.includes("account") ? ` ${NS}-on` : ""}`;
  un.innerHTML = unlocks.includes("account")
    ? `${icon("unlock")}<span>Account details and documents open</span>`
    : `${icon("lock")}<span>Account details open after verification</span>`;

  const said = (msg.said_by_caller || []).map(s => typeof s === "string" ? s : s.label || (s.kind === "person" ? "another name" : s.kind) || s.id).filter(Boolean);
  const sp = part("said");
  sp.hidden = !said.length;
  sp.innerHTML = said.length ? `<b>The caller knows:</b> ${esc([...new Set(said)].join(", "))}. <span class="more">That verifies no one.</span>` : "";
}

// ---------- 4. live assist ----------
const PRIORITY = {now: "Say now", next: "Next", info: "Good to know"};
const PORDER = {now: 0, next: 1, info: 2};

function readPart(v) {
  if (!v) return [];
  if (Array.isArray(v)) return v.filter(x => x && x.tag).sort((a, b) => (b.p || 0) - (a.p || 0));
  if (typeof v === "string") return [{tag: v, p: null}];
  return v.tag ? [v] : [];
}

export function renderAssist(el, msg) {
  if (!el || !msg) return;
  const part = skeleton(el, "assist", `
    <section class="${NS}-assist" aria-label="Live assist">
      <div class="${NS}-head"><div class="${NS}-label">Live assist</div><span class="${NS}-topic" data-part="topic" hidden></span></div>
      <div class="${NS}-read" data-part="read"></div>
      <p class="${NS}-trend" data-part="trend" hidden></p>
      <ol class="${NS}-sugs" data-part="sugs"></ol>
      <div class="${NS}-sr" data-part="live" aria-live="polite" aria-atomic="true"></div>
    </section>`);

  const now = msg.now || msg.read || msg;
  const rows = [["Intent", readPart(now.intent).slice(0, 1)], ["Act", readPart(now.act).slice(0, 1)], ["Feeling", readPart(now.emotion).slice(0, 2)]];
  part("read").innerHTML = rows.filter(([, xs]) => xs.length).map(([k, xs]) => `
    <div class="${NS}-rd"><span class="${NS}-rd-k">${k}</span>
      <div class="${NS}-rd-v">${xs.map((x, i) => `
        <div class="${NS}-rd-item${i || x.label === null ? ` ${NS}-rd-alt` : ""}"><span>${esc(x.label || human(x.tag))}</span>${x.p != null ? `<em>${pct(x.p)}</em>
        <span class="${NS}-meter" aria-hidden="true"><i class="${conf(x.p)}" style="width:${pct(x.p)}"></i></span>` : ""}</div>`).join("")}
      </div></div>`).join("") || `<p class="${NS}-empty">Waiting for the first sentence.</p>`;

  const topic = part("topic");
  topic.hidden = !msg.topic || msg.topic === "other"; topic.textContent = msg.topic_label || human(msg.topic || "");

  const trendText = typeof msg.trend === "string" ? msg.trend : msg.trend?.summary || msg.trend?.text;
  const tr = part("trend");
  tr.hidden = !trendText;
  tr.innerHTML = trendText ? `<span class="${NS}-trend-k">Trend</span> ${esc(trendText)}` : "";

  const sugs = (msg.suggestions || []).slice().sort((a, b) => (PORDER[a.priority] ?? 3) - (PORDER[b.priority] ?? 3)).slice(0, 3);
  const list = part("sugs");
  const prev = new Set([...list.children].map(li => li.dataset.id));
  list.innerHTML = sugs.map(s => {
    const p = PRIORITY[s.priority] ? s.priority : "info";
    return `<li class="${NS}-sug ${NS}-p-${p}${prev.has(String(s.id)) ? "" : ` ${NS}-new`}" data-id="${esc(s.id)}">
      <span class="${NS}-sug-p">${PRIORITY[p]}</span>
      <p class="${NS}-sug-t">${esc(s.text)}</p>
      ${s.why ? `<p class="${NS}-sug-why">${esc(s.why)}</p>` : ""}
    </li>`;
  }).join("") || `<li class="${NS}-empty">Waiting for the call.</li>`;

  const top = sugs[0];
  const live = part("live");
  if (top && live.dataset.id !== String(top.id)) { live.dataset.id = String(top.id); live.textContent = `${PRIORITY[top.priority] || "Suggestion"}: ${top.text}`; }
}

// ---------- 5. knowledge ----------
export function renderKnowledge(el, msg) {
  if (!el || !msg) return;
  const hits = msg.hits || [];
  const gated = msg.gated || (hits.some(h => h.locked) ? "verify the caller to open account documents" : null);
  el.dataset.bkKind = "knowledge";
  el.classList.add(`${NS}-host`);
  el.innerHTML = `
  <section class="${NS}-know" aria-label="Knowledge">
    <div class="${NS}-head"><div class="${NS}-label">Knowledge</div>${hits.length ? `<span class="${NS}-count">${hits.length} found</span>` : ""}</div>
    ${msg.query_masked ? `<p class="${NS}-query">${icon("search")}<span><span class="${NS}-query-k">Searched:</span> ${withMasks(msg.query_masked)}</span></p>` : ""}
    ${gated ? `<p class="${NS}-gated">${icon("lock")}<span>${esc(cap(gated))}</span></p>` : ""}
    <ol class="${NS}-docs">${hits.map(h => `
      <li class="${NS}-doc${h.locked ? ` ${NS}-locked` : ""}">
        <div class="${NS}-doc-h">
          ${h.locked ? icon("lock", `${NS}-doc-lock`) : ""}
          <b>${esc(h.title)}</b>
          <span class="${NS}-score" title="Match ${pct(h.score)}"><span class="${NS}-meter" aria-hidden="true"><i class="${conf(h.score)}" style="width:${pct(h.score)}"></i></span><em>${pct(h.score)}<span class="${NS}-sr"> match</span></em></span>
        </div>
        <div class="${NS}-doc-sec">${esc([h.section, h.scope === "account" ? "Account" : h.scope === "general" ? "General" : h.scope].filter(Boolean).join(" · "))}${h.locked ? `<span class="${NS}-sr">, locked</span>` : ""}</div>
        ${h.locked ? `<p class="${NS}-doc-snip">Locked until the caller is verified.</p>` : h.snippet ? `<p class="${NS}-doc-snip">${withMasks(h.snippet)}</p>` : ""}
      </li>`).join("") || `<li class="${NS}-empty">Nothing retrieved yet.</li>`}</ol>
  </section>`;
}

// ---------- layout + dispatch ----------
/** Create the panel layout inside `root`. Returns the four panel elements.
 *  ids: bkProfile, bkVerify, bkAssist, bkKnowledge. */
export function mountBankPanels(root) {
  root.classList.add(`${NS}-layout`);
  root.innerHTML = `
    <aside class="${NS}-panel ${NS}-col-profile" id="bkProfile"><p class="${NS}-empty">No customer loaded.</p></aside>
    <div class="${NS}-stack">
      <section class="${NS}-panel" id="bkVerify"></section>
      <section class="${NS}-panel" id="bkAssist"></section>
      <section class="${NS}-panel" id="bkKnowledge"></section>
    </div>`;
  const panels = {profile: root.querySelector("#bkProfile"), verify: root.querySelector("#bkVerify"),
    assist: root.querySelector("#bkAssist"), knowledge: root.querySelector("#bkKnowledge")};
  renderVerify(panels.verify, {level: "none", factors: []});
  renderAssist(panels.assist, {suggestions: []});
  renderKnowledge(panels.knowledge, {hits: []});
  return panels;
}

/** Route one server message to its panel. Returns true if it was a bank message. */
export function applyBankMessage(msg, {panels, transcript} = {}) {
  switch (msg?.type) {
    case "profile": renderProfile(panels?.profile, msg); setIdentityDetails(panels?.verify, msg.details); return true;
    case "entities":
      if (transcript) highlightEntities(transcript, msg);
      if (msg.final !== false) markProfileLinks(panels?.profile, msg.items);
      return true;
    case "verify": renderVerify(panels?.verify, msg); return true;
    case "verify_live": renderVerifyLive(panels?.verify, msg); return true;
    case "assist": renderAssist(panels?.assist, msg); return true;
    case "rag": renderKnowledge(panels?.knowledge, msg); return true;
  }
  return false;
}

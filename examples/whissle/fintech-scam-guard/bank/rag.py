"""Document retrieval for the bank's help articles, on this computer.

`DocIndex(docs_dir, model_dir=None).search(query, k=3, scopes=("general",))` -> list[Hit]
(see CONTRACT.md). Queries are masked text; mask tokens like `[PHONE_1]` become plain words
("phone number") or are dropped, so no value ever reaches the index.

Each document has `asks`: example questions in callers' words, embedded beside its sections. They
only help matching; a Hit never shows them. Titles, text and `asks` hold no customer value.

Embeddings: all-MiniLM-L6-v2 on ONNX Runtime, with a pure-Python BERT WordPiece tokenizer read
from the model's `tokenizer.json` (no `tokenizers`, no torch, no network). Inputs, mean pooling
and L2 normalisation match ask_the_moon's model_server (`app/embed.py`). Doc vectors are cached
in `<docs_dir>/.cache/<hash>.npy`, keyed by the model file and the chunk texts.

Without the model it falls back to BM25 keyword search and logs a warning, so the demo still runs.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import threading
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np
from loguru import logger

# MiniLM in a sibling checkout of ask_the_moon (not shipped here); set BANK_EMBED_MODEL_DIR elsewhere
DEFAULT_MODEL_DIR = str(
    Path(__file__).resolve().parents[6] / "ask_the_moon" / "model_server" / "models" / "minilm"
)
MODEL_FILES = ("model.int8.onnx", "model.onnx")
MAX_TOKENS = 256
SNIPPET_CHARS = 240
ASK_WEIGHT = (
    0.6  # a doc's score: this much from its best example question, the rest from its best section
)

# Mask types that say what the caller wants to do. The rest are dropped: a card's last digits or a
# birth date arrive as [CODE_1] or [DOB_1] and would pull the query to articles about codes.
# When a sentence is about a code, its own words say so.
MASK_WORDS = {
    "CARD": "card",
    "PHONE": "phone number",
    "EMAIL": "email",
    "ADDRESS": "address",
    "MONEY": "money",
    "AMOUNT": "money",
}
_MASK_RE = re.compile(r"\[([A-Z][A-Z_]*?)(?:_\d+)?\]")


def unmask(query: str) -> str:
    """`[PHONE_1]` -> "phone number"; masks not in MASK_WORDS (names, codes, dates, ...) are dropped."""
    out = _MASK_RE.sub(lambda m: " " + MASK_WORDS.get(m.group(1), "") + " ", query)
    return re.sub(r"\s+", " ", out).strip()


# ---------------------------------------------------------------- tokenizer


def _is_punct(ch: str) -> bool:
    cp = ord(ch)
    if 33 <= cp <= 47 or 58 <= cp <= 64 or 91 <= cp <= 96 or 123 <= cp <= 126:
        return True
    return unicodedata.category(ch).startswith("P")


def _is_cjk(cp: int) -> bool:
    return (
        0x4E00 <= cp <= 0x9FFF
        or 0x3400 <= cp <= 0x4DBF
        or 0x20000 <= cp <= 0x2A6DF
        or 0x2A700 <= cp <= 0x2B73F
        or 0x2B740 <= cp <= 0x2B81F
        or 0x2B820 <= cp <= 0x2CEAF
        or 0xF900 <= cp <= 0xFAFF
        or 0x2F800 <= cp <= 0x2FA1F
    )


class WordPiece:
    """BERT uncased WordPiece, as `tokenizer.json` describes it (BertNormalizer with lowercase and
    accent stripping, BertPreTokenizer, greedy longest-match subwords, [CLS] ... [SEP])."""

    def __init__(self, tokenizer_json: str | Path, max_tokens: int = MAX_TOKENS):
        spec = json.loads(Path(tokenizer_json).read_text())
        model = spec["model"]
        if model.get("type") != "WordPiece":
            raise ValueError(f"not a WordPiece tokenizer: {model.get('type')}")
        self.vocab: dict[str, int] = model["vocab"]
        self.prefix = model.get("continuing_subword_prefix", "##")
        self.max_chars = int(model.get("max_input_chars_per_word", 100))
        self.unk = self.vocab[model.get("unk_token", "[UNK]")]
        self.cls, self.sep, self.pad = self.vocab["[CLS]"], self.vocab["[SEP]"], self.vocab["[PAD]"]
        norm = spec.get("normalizer") or {}
        self.lowercase = norm.get("lowercase", True)
        sa = norm.get("strip_accents")
        self.strip_accents = self.lowercase if sa is None else sa
        self.max_tokens = max_tokens
        self._cache: dict[str, list[int]] = {}

    def normalize(self, text: str) -> str:
        out = []
        for ch in text:
            cp = ord(ch)
            if (
                cp == 0
                or cp == 0xFFFD
                or (unicodedata.category(ch).startswith("C") and ch not in "\t\n\r")
            ):
                continue
            if ch in "\t\n\r" or unicodedata.category(ch) == "Zs":
                out.append(" ")
            elif _is_cjk(cp):
                out.append(f" {ch} ")
            else:
                out.append(ch)
        text = "".join(out)
        if self.lowercase:
            text = text.lower()
        if self.strip_accents:
            text = "".join(
                c for c in unicodedata.normalize("NFD", text) if unicodedata.category(c) != "Mn"
            )
        return text

    @staticmethod
    def pre_tokenize(text: str) -> list[str]:
        words = []
        for chunk in text.split():
            cur = ""
            for ch in chunk:
                if _is_punct(ch):
                    if cur:
                        words.append(cur)
                        cur = ""
                    words.append(ch)
                else:
                    cur += ch
            if cur:
                words.append(cur)
        return words

    def word_ids(self, word: str) -> list[int]:
        hit = self._cache.get(word)
        if hit is not None:
            return hit
        if len(word) > self.max_chars:
            return [self.unk]
        ids, start = [], 0
        while start < len(word):
            end, found = len(word), None
            while start < end:
                piece = word[start:end] if start == 0 else self.prefix + word[start:end]
                if piece in self.vocab:
                    found = self.vocab[piece]
                    break
                end -= 1
            if found is None:
                ids = [self.unk]
                break
            ids.append(found)
            start = end
        self._cache[word] = ids
        return ids

    def encode(self, text: str) -> list[int]:
        ids: list[int] = []
        for w in self.pre_tokenize(self.normalize(text)):
            ids.extend(self.word_ids(w))
        return [self.cls, *ids[: self.max_tokens - 2], self.sep]

    def tokens(self, text: str) -> list[str]:
        inv = {v: k for k, v in self.vocab.items()}
        return [inv[i] for i in self.encode(text)]


# ---------------------------------------------------------------- embedder


class Embedder:
    def __init__(self, model_dir: Path, model_file: str | None = None):
        import onnxruntime as ort

        names = (model_file,) if model_file else MODEL_FILES
        path = next((model_dir / n for n in names if (model_dir / n).exists()), None)
        if path is None or not (model_dir / "tokenizer.json").exists():
            raise FileNotFoundError(f"no MiniLM model/tokenizer in {model_dir}")
        self.file = path.name
        self.tok = WordPiece(model_dir / "tokenizer.json")
        so = ort.SessionOptions()
        so.intra_op_num_threads = 2
        self.sess = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
        self.inputs = {i.name for i in self.sess.get_inputs()}
        self.lock = threading.Lock()

    def embed(self, texts: list[str], batch: int = 16) -> np.ndarray:
        out = []
        for i in range(0, len(texts), batch):
            enc = [self.tok.encode(t or " ") for t in texts[i : i + batch]]
            n = max(len(e) for e in enc)
            ids = np.zeros((len(enc), n), dtype=np.int64)
            mask = np.zeros((len(enc), n), dtype=np.int64)
            for r, e in enumerate(enc):
                ids[r, : len(e)] = e
                mask[r, : len(e)] = 1
            feeds = {"input_ids": ids, "attention_mask": mask}
            if "token_type_ids" in self.inputs:
                feeds["token_type_ids"] = np.zeros_like(ids)
            with self.lock:
                hidden = self.sess.run(None, feeds)[0]  # (b, t, 384)
            m = mask[..., None].astype(np.float32)
            v = (hidden * m).sum(1) / np.clip(m.sum(1), 1e-9, None)  # mean pooling
            out.append(v / np.clip(np.linalg.norm(v, axis=1, keepdims=True), 1e-9, None))
        return np.concatenate(out).astype(np.float32)


# ---------------------------------------------------------------- keyword fallback

_STOP = set(
    "a an the and or but if of to in on at for from by with about as is are was were be been it its this that "
    "i me my we our you your he she they them his her their do does did have has had can could would should "
    "will just so not no what how when where who why which there here than then".split()
)


def _words(text: str) -> list[str]:
    out = []
    for w in re.findall(r"[a-z0-9]+", text.lower()):
        if w in _STOP:
            continue
        for suf in ("ing", "ed", "es", "s"):
            if len(w) > len(suf) + 3 and w.endswith(suf):
                w = w[: -len(suf)]
                break
        out.append(w)
    return out


class BM25:
    def __init__(self, texts: list[str], k1: float = 1.4, b: float = 0.75):
        self.docs = [Counter(_words(t)) for t in texts]
        self.lens = [sum(d.values()) for d in self.docs]
        self.avg = sum(self.lens) / max(len(self.lens), 1)
        df = Counter(w for d in self.docs for w in d)
        n = len(self.docs)
        self.idf = {w: math.log(1 + (n - c + 0.5) / (c + 0.5)) for w, c in df.items()}
        self.k1, self.b = k1, b

    def scores(self, query: str) -> np.ndarray:
        q = _words(query)
        s = np.zeros(len(self.docs), dtype=np.float32)
        for i, (d, n) in enumerate(zip(self.docs, self.lens)):
            for w in q:
                f = d.get(w)
                if f:
                    s[i] += (
                        self.idf[w]
                        * f
                        * (self.k1 + 1)
                        / (f + self.k1 * (1 - self.b + self.b * n / self.avg))
                    )
        return s


# ---------------------------------------------------------------- docs


def parse_doc(path: Path) -> dict:
    """Front matter and `## ` sections -> {id,title,scope,tags,asks,sections}.

    Front matter is `key: value`, `tags: [a, b]` and `asks: question | question`.
    """
    text = path.read_text()
    meta: dict = {}
    body = text
    if text.startswith("---"):
        _, head, body = text.split("---", 2)
        for line in head.strip().splitlines():
            if ":" not in line:
                continue
            key, val = line.split(":", 1)
            val = val.strip()
            if key.strip() == "asks":
                meta["asks"] = [a.strip() for a in val.split("|") if a.strip()]
            elif val.startswith("[") and val.endswith("]"):
                meta[key.strip()] = [t.strip() for t in val[1:-1].split(",") if t.strip()]
            else:
                if len(val) >= 2 and val[0] == val[-1] and val[0] in "\"'":
                    val = val[1:-1].replace('\\"', '"')
                meta[key.strip()] = val
    meta.setdefault("id", path.stem)
    meta.setdefault("title", path.stem)
    meta.setdefault("scope", "general")
    meta.setdefault("tags", [])
    meta.setdefault("asks", [])
    sections: list[tuple[str, str]] = []
    name, lines = "", []
    for line in body.strip().splitlines():
        if line.startswith("# ") and not sections and not lines:
            continue  # the H1 repeats the title
        if line.startswith("## "):
            if "".join(lines).strip():
                sections.append((name, "\n".join(lines).strip()))
            name, lines = line[3:].strip(), []
        else:
            lines.append(line)
    if "".join(lines).strip():
        sections.append((name, "\n".join(lines).strip()))
    meta["sections"] = sections
    return meta


def _plain(md: str) -> str:
    md = re.sub(r"^\s*(?:[-*]|\d+\.)\s+", "", md, flags=re.M)
    return re.sub(r"\s+", " ", md.replace("**", "").replace("`", "")).strip()


def _snippet(text: str, n: int = SNIPPET_CHARS) -> str:
    if len(text) <= n:
        return text
    cut = text[:n].rsplit(" ", 1)[0]
    return cut.rstrip(",;:") + "…"


class DocIndex:
    def __init__(self, docs_dir, model_dir=None, model_file: str | None = None):
        self.docs_dir = Path(docs_dir)
        self.docs = [parse_doc(p) for p in sorted(self.docs_dir.glob("*.md"))]
        self.chunks: list[dict] = []
        for d in self.docs:
            for name, text in d["sections"]:
                plain = _plain(text)
                self.chunks.append(
                    {
                        "doc_id": d["id"],
                        "title": d["title"],
                        "section": name,
                        "scope": d["scope"],
                        "text": plain,
                        # what gets embedded: the title and tags anchor every chunk to its topic
                        "embed": f"{d['title']}. {name}. {plain} ({', '.join(d['tags'])})",
                    }
                )
        # One vector per section, then one per example question (`asks`): callers' short spoken
        # questions sit closer to other questions than to article prose.
        self.texts = [c["embed"] for c in self.chunks]
        self.owner = [c["doc_id"] for c in self.chunks]
        for d in self.docs:
            self.texts += d["asks"]
            self.owner += [d["id"]] * len(d["asks"])
        mdir = Path(model_dir or os.environ.get("BANK_EMBED_MODEL_DIR") or DEFAULT_MODEL_DIR)
        model_file = model_file or os.environ.get("BANK_EMBED_MODEL_FILE") or None
        self.embedder: Embedder | None = None
        self.vectors: np.ndarray | None = None
        self.bm25: BM25 | None = None
        try:
            self.embedder = Embedder(mdir, model_file)
            self.vectors = self._doc_vectors()
            self.backend = f"minilm:{self.embedder.file}"
        except Exception as e:  # noqa: BLE001 - fail open to keywords
            logger.warning(
                f"rag: embedding model unavailable ({e.__class__.__name__}: {e}); using keyword search"
            )
            self.embedder = None
            self.bm25 = BM25(
                [
                    f"{c['title']} {c['title']} {c['section']} {c['text']} {c['embed']}"
                    for c in self.chunks
                ]
                + self.texts[len(self.chunks) :]
            )
            self.backend = "keyword"

    def _doc_vectors(self) -> np.ndarray:
        h = hashlib.sha256(self.embedder.file.encode())
        for t in self.texts:
            h.update(t.encode() + b"\0")
        cache = self.docs_dir / ".cache" / f"{h.hexdigest()[:16]}.npy"
        if cache.exists():
            try:
                v = np.load(cache)
                if v.shape[0] == len(self.texts):
                    return v
            except Exception:  # noqa: BLE001 - rebuild a bad cache
                pass
        v = self.embedder.embed(self.texts)
        try:
            cache.parent.mkdir(exist_ok=True)
            for old in cache.parent.glob("*.npy"):
                old.unlink(missing_ok=True)
            tmp = cache.with_name(f"{cache.stem}.{os.getpid()}.tmp")
            with open(tmp, "wb") as f:
                np.save(f, v)
            os.replace(tmp, cache)  # atomic: a parallel reader never sees half a file
        except OSError as e:
            logger.debug(f"rag: no vector cache ({e})")
        return v

    def search(self, query: str, k: int = 3, scopes=("general",)) -> list[dict]:
        q = unmask(query or "")
        if not q or not self.chunks:
            return []
        if self.embedder is not None:
            scores = self.vectors @ self.embedder.embed([q])[0]
        else:
            scores = self.bm25.scores(q)
        section: dict[str, int] = {}  # best section per doc: what the snippet shows
        for i in np.argsort(-scores[: len(self.chunks)]):
            section.setdefault(self.owner[i], int(i))
        ask: dict[str, int] = {}  # best example question per doc
        for i in np.argsort(-scores[len(self.chunks) :]) + len(self.chunks):
            ask.setdefault(self.owner[i], int(i))
        best = {  # what the article says and what callers ask, blended
            d: (1 - ASK_WEIGHT) * float(scores[i]) + ASK_WEIGHT * float(scores[ask.get(d, i)])
            for d, i in section.items()
        }
        open_account = "account" in scopes
        hits = []
        for doc_id, score in sorted(best.items(), key=lambda x: -x[1])[:k]:
            if self.embedder is None and score <= 0:
                continue
            c = self.chunks[section[doc_id]]
            locked = c["scope"] == "account" and not open_account
            hits.append(
                {
                    "doc_id": c["doc_id"],
                    "title": c["title"],
                    "section": c["section"],
                    # a locked account document shows its title only, never its contents
                    "snippet": "" if locked else _snippet(c["text"]),
                    "score": round(score, 4),
                    "scope": c["scope"],
                    "locked": locked,
                }
            )
        return hits

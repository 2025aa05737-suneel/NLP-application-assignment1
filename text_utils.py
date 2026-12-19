"""Text preprocessing helpers: sentence splitting, tokenisation, detokenisation and edit extraction.

Preprocessing here is intentionally *non-destructive*: we never lower-case, stem or strip
punctuation, because tense, number, articles, capitalisation and word order are exactly the
information a grammar corrector needs (Task 1 requirement).
"""
import re
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from typing import List, Tuple

# ----------------------------------------------------------------------------- sentences

ABBREVIATIONS = {
    "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "vs", "etc", "e.g", "i.e",
    "fig", "approx", "dept", "inc", "ltd",
}

# Lazily match "everything up to a sentence terminator that is followed by whitespace/end".
_SENT_RE = re.compile(r'.+?(?:[.!?]+["\')\]]*(?=\s|$)|$)', re.S)


def _raw_split(block: str) -> List[str]:
    return [m.group(0).strip() for m in _SENT_RE.finditer(block) if m.group(0).strip()]


def split_sentences(text: str) -> List[str]:
    """Split text into sentences. Uses NLTK's punkt if it is installed with its data,
    otherwise a regex splitter that is aware of common abbreviations."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    try:  # optional, better splitter
        import nltk  # type: ignore
        nltk.data.find("tokenizers/punkt_tab")
        out: List[str] = []
        for block in re.split(r"\n+", text):
            if block.strip():
                out.extend(s.strip() for s in nltk.sent_tokenize(block) if s.strip())
        return out
    except Exception:
        pass

    out = []
    for block in re.split(r"\n+", text):
        block = block.strip()
        if not block:
            continue
        buf = ""
        for piece in _raw_split(block):
            buf = f"{buf} {piece}" if buf else piece
            last = buf.split()[-1].rstrip(".").lower()
            if buf.endswith(".") and last in ABBREVIATIONS:
                continue  # "Dr." etc. -> keep gluing to the next piece
            out.append(buf)
            buf = ""
        if buf:
            out.append(buf)
    return out


# ----------------------------------------------------------------------------- tokens

TOKEN_RE = re.compile(r"\w+(?:['’]\w+)*|[^\w\s]", re.UNICODE)
_NO_SPACE_BEFORE = set(".,!?;:%)]}…")
_NO_SPACE_AFTER = set("([{")


def tokenize(text: str) -> List[str]:
    return TOKEN_RE.findall(text)


def is_punct(tok: str) -> bool:
    return bool(tok) and not any(ch.isalnum() for ch in tok)


def normalize_spacing(text: str) -> str:
    """Undo pre-tokenised spacing ("facts ." -> "facts.", "it 's" -> "it's", "do n't" -> "don't").

    The Kaggle data is stored tokenised, but models and users write normal text. Evaluation uses this
    so that a pure spacing difference is not counted as a grammatical error.
    """
    t = re.sub(r"\s+", " ", str(text)).strip()
    t = re.sub(r"\s+([.,!?;:%)\]}])", r"\1", t)
    t = re.sub(r"([(\[{])\s+", r"\1", t)
    t = re.sub(r"(\w)\s+n[\'\u2019]t\b", r"\1n't", t)
    t = re.sub(r"\s+([\'\u2019](?:s|re|ve|ll|d|m))\b", r"\1", t)
    return t


def needs_space(prev_text: str, first_token: str) -> bool:
    """True if a space should separate `prev_text` and a token starting the next chunk."""
    if not prev_text:
        return False
    if first_token in _NO_SPACE_BEFORE:
        return False
    if prev_text[-1] in _NO_SPACE_AFTER:
        return False
    return True


def detok(tokens: List[str]) -> str:
    out = ""
    for t in tokens:
        out += (" " if needs_space(out, t) else "") + t
    return out


# ----------------------------------------------------------------------------- edits


@dataclass
class Edit:
    """One contiguous change between the source and a candidate correction."""

    tag: str                  # replace | delete | insert
    i1: int
    i2: int
    j1: int
    j2: int
    o: List[str]              # original tokens (may be empty for an insertion)
    c: List[str]              # corrected tokens (may be empty for a deletion)
    category: str = ""
    explanation: str = ""
    accepted: bool = True
    reason: str = ""          # why the guard rejected it (if rejected)
    extra: dict = field(default_factory=dict)


def _merge_moves(ops, a, b, max_gap: int = 3):
    """Merge a delete+insert pair that only *moves* words into one 'replace' op.

    difflib reports "What you are doing ?" -> "What are you doing ?" as delete 'you' ... insert 'you'.
    If the tokens inside the merged span are the same multiset, the real edit is a re-ordering.
    """
    out = []
    k = 0
    while k < len(ops):
        tag, i1, i2, j1, j2 = ops[k]
        if tag == "equal":
            out.append(ops[k])
            k += 1
            continue
        cur = (i1, i2, j1, j2)
        merged = False
        while (k + 2 < len(ops) and ops[k + 1][0] == "equal" and ops[k + 2][0] != "equal"
               and (ops[k + 1][2] - ops[k + 1][1]) <= max_gap):
            n = ops[k + 2]
            cand = (cur[0], n[2], cur[2], n[4])
            a_span = [t.lower() for t in a[cand[0]:cand[1]]]
            b_span = [t.lower() for t in b[cand[2]:cand[3]]]
            if sorted(a_span) == sorted(b_span) and a_span != b_span:
                cur = cand
                k += 2
                merged = True
            else:
                break
        if merged:
            out.append(("replace", cur[0], cur[1], cur[2], cur[3]))
        else:
            out.append(ops[k])
        k += 1
    return out


def _split_aligned_replaces(ops, a, b):
    """Split a many-to-many replace of equal length into one edit per token (as ERRANT does).

    "acadmic subject" -> "academic subjects" becomes a spelling edit and a noun-number edit instead of
    one opaque 2-token edit that the guard would reject. Pure re-orderings (same words, other order)
    are kept together so they are still recognised as word-order edits.
    """
    out = []
    for tag, i1, i2, j1, j2 in ops:
        n = i2 - i1
        if (tag == "replace" and n > 1 and n == j2 - j1
                and sorted(t.lower() for t in a[i1:i2]) != sorted(t.lower() for t in b[j1:j2])):
            out.extend(("replace", i1 + k, i1 + k + 1, j1 + k, j1 + k + 1) for k in range(n))
        else:
            out.append((tag, i1, i2, j1, j2))
    return out


def extract_edits(src_tokens: List[str], tgt_tokens: List[str]) -> Tuple[list, List[Edit]]:
    """Align two token lists; return (all opcodes after move-merging, list of Edit).

    Alignment is done on lower-cased tokens so that a capitalisation fix ("i" -> "I") does not get
    glued to a neighbouring grammatical edit; case-only differences are reported as their own edits.
    """
    al = [t.lower() for t in src_tokens]
    bl = [t.lower() for t in tgt_tokens]
    sm = SequenceMatcher(a=al, b=bl, autojunk=False)
    raw_ops = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag != "equal":
            raw_ops.append((tag, i1, i2, j1, j2))
            continue
        k, n = 0, i2 - i1
        while k < n:
            if src_tokens[i1 + k] == tgt_tokens[j1 + k]:
                start = k
                while k < n and src_tokens[i1 + k] == tgt_tokens[j1 + k]:
                    k += 1
                raw_ops.append(("equal", i1 + start, i1 + k, j1 + start, j1 + k))
            else:                                   # same word, different capitalisation
                raw_ops.append(("replace", i1 + k, i1 + k + 1, j1 + k, j1 + k + 1))
                k += 1
    ops = _split_aligned_replaces(_merge_moves(raw_ops, src_tokens, tgt_tokens), src_tokens, tgt_tokens)
    edits = []
    for tag, i1, i2, j1, j2 in ops:
        if tag == "equal":
            continue
        edits.append(Edit(tag, i1, i2, j1, j2, src_tokens[i1:i2], tgt_tokens[j1:j2]))
    return ops, edits


def edit_key(e: Edit) -> tuple:
    """Hashable identity of an edit, used by the evaluation metrics."""
    return (e.i1, e.i2, tuple(e.c))

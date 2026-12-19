"""The NLP processing engine (Layer 3).

Pipeline for every sentence
    1. candidate  = correction proposed by a backend (T5 model or rule-based corrector)
    2. edits      = token-level diff between the original and the candidate
    3. category   = rule-based classification of every edit
    4. guard      = overcorrection prevention: keep only edits that are small, grammatical and
                    meaning-preserving; reject the rest and keep the original words
    5. output     = corrected sentence, error list, highlight segments, rejected edits

Modes
    t5_guarded : T5 candidate + guard                (default)
    t5_raw     : T5 candidate, every edit accepted   (baseline for the overcorrection analysis)
    rules      : rule-based corrector (no model needed)
"""
import os
from typing import Dict, List

from classifier import (
    GRAMMAR_CATEGORIES, LOW_RISK_CATEGORIES, OTHER, PUNCT, classify, explain,
)
from rule_corrector import rule_correct
from t5_corrector import T5Corrector, T5Unavailable
from text_utils import Edit, detok, extract_edits, needs_space, split_sentences, tokenize

MODES = ("t5_guarded", "t5_raw", "rules")
T5_MODES = {"t5_guarded", "t5_raw"}

# Guard thresholds (tunable; see README "Overcorrection prevention")
MAX_EDIT_RATIO = float(os.getenv("GEC_MAX_EDIT_RATIO", "0.5"))   # changed tokens / sentence tokens
MAX_EDIT_SPAN = int(os.getenv("GEC_MAX_EDIT_SPAN", "4"))         # tokens in one single edit


class GrammarEngine:
    def __init__(self, t5: T5Corrector = None):
        self.t5 = t5 or T5Corrector()

    # ------------------------------------------------------------------ public API
    def warmup(self) -> None:
        self.t5.load()

    def correct_text(self, text: str, mode: str = "t5_guarded") -> Dict:
        if mode not in MODES:
            raise ValueError(f"Unknown mode '{mode}'. Choose one of: {', '.join(MODES)}")
        sentences = split_sentences(text)
        candidates = self._candidates(sentences, mode)
        results = [self._analyse(s, c, guard=(mode != "t5_raw")) for s, c in zip(sentences, candidates)]
        n_err = sum(1 for r in results if r["has_error"])
        return {
            "mode": mode,
            "summary": {
                "sentences": len(results),
                "sentences_with_errors": n_err,
                "total_errors": sum(len(r["errors"]) for r in results),
                "rejected_edits": sum(len(r["rejected_edits"]) for r in results),
            },
            "results": results,
        }

    def correct_sentence(self, sentence: str, mode: str = "t5_guarded") -> Dict:
        return self.correct_text(sentence, mode)["results"][0] if sentence.strip() else {}

    # ------------------------------------------------------------------ candidates
    def _candidates(self, sentences: List[str], mode: str) -> List[str]:
        if mode == "rules":
            return [rule_correct(s) for s in sentences]
        return self.t5.correct_batch(sentences)

    # ------------------------------------------------------------------ analysis
    def _analyse(self, original: str, candidate: str, guard: bool) -> Dict:
        a = tokenize(original)
        b = tokenize(candidate) if candidate.strip() else a
        ops, edits = extract_edits(a, b)

        for e in edits:
            prev = a[e.i1 - 1] if e.i1 > 0 else ""
            e.category = classify(e, prev_token=prev, at_sentence_start=(e.i1 == 0))
            e.explanation = explain(e, e.category)

        if guard:
            self._apply_guard(edits, a)

        accepted = [e for e in edits if e.accepted]
        rejected = [e for e in edits if not e.accepted]

        # corrected string
        if not accepted:
            corrected = original
        elif not rejected:
            corrected = candidate
        else:
            corrected = detok(self._rebuild(a, b, ops, edits))

        errors = [{
            "category": e.category,
            "original_text": detok(e.o),
            "corrected_text": detok(e.c),
            "explanation": e.explanation,
            "type": e.tag,
        } for e in accepted]
        categories = list(dict.fromkeys(e["category"] for e in errors))

        return {
            "original": original,
            "corrected": corrected,
            "has_error": bool(accepted),
            "error_category": ", ".join(categories) if categories else "No error found",
            "errors": errors,
            "segments": self._segments(a, b, ops, edits),
            "rejected_edits": [{
                "original_text": detok(e.o), "corrected_text": detok(e.c),
                "category": e.category, "reason": e.reason,
            } for e in rejected],
        }

    # ------------------------------------------------------------------ overcorrection guard
    def _apply_guard(self, edits: List[Edit], src_tokens: List[str]) -> None:
        """Mark edits as rejected when they look like over-correction.

        Rules (each one maps to a failure mode of seq2seq GEC models):
          1. oversized single edit   -> more than MAX_EDIT_SPAN tokens in one edit
          2. unsupported category    -> 'Other' edits are lexical/stylistic (paraphrases, synonym swaps)
                                        and may change the meaning, so they are not grammar fixes
          3. stylistic punctuation   -> only capitalisation and sentence-final . ? ! are accepted
                                        (e.g. added Oxford commas are rejected)
          4. whole-sentence rewrite  -> if 3+ substantive edits survived 1-3 and together they change
                                        more than MAX_EDIT_RATIO of the sentence, reject them all
        """
        if not edits:
            return
        for e in edits:
            if max(len(e.o), len(e.c)) > MAX_EDIT_SPAN:
                e.accepted, e.reason = False, f"Edit longer than {MAX_EDIT_SPAN} tokens"
            elif e.category == OTHER:
                e.accepted, e.reason = False, "Lexical/stylistic change that may alter the meaning"
            elif e.category == PUNCT:
                case_only = [t.lower() for t in e.o] == [t.lower() for t in e.c]
                capitalising = case_only and all(x[:1].islower() and y[:1].isupper() for x, y in zip(e.o, e.c))
                final_mark = all(t in {".", "?", "!"} for t in e.o + e.c)
                if not (capitalising or final_mark):
                    e.accepted, e.reason = False, "Stylistic punctuation / lower-casing change"
            elif e.category not in GRAMMAR_CATEGORIES | LOW_RISK_CATEGORIES:
                e.accepted, e.reason = False, "Unsupported error category"
        # whole-sentence check on the edits that survived: too many changes = a rewrite, not a fix
        survivors = [e for e in edits if e.accepted]
        substantive = [e for e in survivors if e.category != PUNCT]
        changed = sum(max(len(e.o), len(e.c)) for e in substantive)
        if len(substantive) >= 3 and changed / max(len(src_tokens), 1) > MAX_EDIT_RATIO:
            for e in survivors:
                e.accepted, e.reason = False, "Rewrites most of the sentence (edit ratio above threshold)"

    # ------------------------------------------------------------------ output builders
    @staticmethod
    def _rebuild(a, b, ops, edits):
        """Token list using candidate tokens for accepted edits and original tokens otherwise."""
        by_start = {(e.i1, e.i2, e.j1, e.j2): e for e in edits}
        out: List[str] = []
        for tag, i1, i2, j1, j2 in ops:
            if tag == "equal":
                out.extend(a[i1:i2])
            else:
                e = by_start[(i1, i2, j1, j2)]
                out.extend(b[j1:j2] if e.accepted else a[i1:i2])
        return out

    @staticmethod
    def _segments(a, b, ops, edits):
        """Chunks used by the frontend to highlight errors (original side) and fixes (corrected side)."""
        by_start = {(e.i1, e.i2, e.j1, e.j2): e for e in edits}
        raw = []   # (type, orig_tokens, corr_tokens, meta)
        for tag, i1, i2, j1, j2 in ops:
            if tag == "equal":
                raw.append(("equal", a[i1:i2], a[i1:i2], None))
                continue
            e = by_start[(i1, i2, j1, j2)]
            if e.accepted:
                raw.append((tag, a[i1:i2], b[j1:j2], e))
            else:
                raw.append(("equal", a[i1:i2], a[i1:i2], None))
        merged = []
        for item in raw:                      # merge neighbouring 'equal' chunks
            if merged and item[0] == "equal" and merged[-1][0] == "equal":
                merged[-1] = ("equal", merged[-1][1] + item[1], merged[-1][2] + item[2], None)
            else:
                merged.append(item)
        segments, prev_text = [], ""
        for typ, o, c, e in merged:
            first = (o or c)[0] if (o or c) else ""
            seg = {
                "type": typ,
                "orig": detok(o),
                "corr": detok(c),
                "lead_space": needs_space(prev_text, first),
            }
            if e is not None:
                seg.update(category=e.category, explanation=e.explanation)
            segments.append(seg)
            prev_text = detok(o) or detok(c) or prev_text
        return segments

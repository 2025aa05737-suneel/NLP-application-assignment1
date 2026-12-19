"""Rule-based classification of an edit (original tokens -> corrected tokens) into a grammatical
error category, plus human-readable explanations.

Classification works on the *difference* between the input and the correction, so it can label
corrections coming from any backend (T5, rules, LanguageTool, ...). The approach is similar in
spirit to ERRANT, but implemented with small lexicons instead of spaCy POS tags.
"""
from difflib import SequenceMatcher
from typing import List, Optional, Tuple

from lexicon import (
    BE_FORMS, DETERMINERS, IRREGULAR_PLURALS, IRREGULAR_VERBS, MODALS, NUMBER_WORDS,
    PREPOSITIONS, PRONOUNS, REGULAR_VERBS, SUBJECT_PRONOUNS,
)
from text_utils import Edit, is_punct

# ----------------------------------------------------------------------------- categories

SVA = "Subject-verb agreement"
TENSE = "Verb tense and aspect"
DET = "Article and determiner"
PREP = "Preposition"
PRON = "Pronoun agreement"
WORD_ORDER = "Word order"
NOUN_NUM = "Singular/plural noun"
SPELLING = "Spelling"
PUNCT = "Punctuation/capitalisation"
OTHER = "Other"

GRAMMAR_CATEGORIES = {SVA, TENSE, DET, PREP, PRON, WORD_ORDER, NOUN_NUM}
LOW_RISK_CATEGORIES = {SPELLING, PUNCT}

# ----------------------------------------------------------------------------- verb analysis

_FORMS = {}  # surface form -> (lemma, kind)   kind in base|s|past|pp|ing


def _third_person(lemma: str) -> str:
    if lemma == "have":
        return "has"
    if lemma.endswith(("s", "x", "z", "ch", "sh", "o")):
        return lemma + "es"
    if lemma.endswith("y") and lemma[-2:-1] not in "aeiou":
        return lemma[:-1] + "ies"
    return lemma + "s"


def _build_forms() -> None:
    for w, kind in (("am", "base"), ("is", "s"), ("are", "base"), ("be", "base"),
                    ("was", "past"), ("were", "past"), ("been", "pp"), ("being", "ing")):
        _FORMS[w] = ("be", kind)
    for lemma, (past, pp) in IRREGULAR_VERBS.items():
        _FORMS.setdefault(lemma, (lemma, "base"))
        _FORMS.setdefault(_third_person(lemma), (lemma, "s"))
        _FORMS.setdefault(past, (lemma, "past"))
        if pp != past:
            _FORMS.setdefault(pp, (lemma, "pp"))
        _FORMS.setdefault(lemma + "ing", (lemma, "ing"))
    _FORMS.update({"doing": ("do", "ing"), "having": ("have", "ing"), "going": ("go", "ing"),
                   "seeing": ("see", "ing"), "making": ("make", "ing"), "taking": ("take", "ing")})


_build_forms()

_NEG = {"can't": "can", "won't": "will", "shan't": "shall"}


def verb_info(word: str) -> Optional[Tuple[str, str]]:
    """Return (lemma, kind) if `word` looks like a verb form we know, else None."""
    w = word.lower().replace("’", "'")
    if w in _NEG:
        return (_NEG[w], "base")
    if w.endswith("n't"):
        return verb_info(w[:-3])
    if w in MODALS:
        return (w, "base")
    if w in _FORMS:
        return _FORMS[w]
    if w in REGULAR_VERBS:
        return (w, "base")
    if w.endswith("ing"):
        for stem in (w[:-3], w[:-3] + "e", w[:-4]):
            if stem in REGULAR_VERBS:
                return (stem, "ing")
    if w.endswith("ed"):
        for stem in (w[:-2], w[:-1], w[:-3] + "y", w[:-3]):
            if stem in REGULAR_VERBS:
                return (stem, "past")
    if w.endswith("s"):
        for stem in (w[:-1], w[:-2], w[:-3] + "y"):
            if stem in REGULAR_VERBS:
                return (stem, "s")
    return None


def _tense_group(kind: str) -> str:
    return "present" if kind in ("base", "s") else kind


def _is_plural_pair(a: str, b: str) -> bool:
    """True if one of a, b is the regular/irregular plural of the other."""
    a, b = a.lower(), b.lower()
    for sing, plur in ((a, b), (b, a)):
        if IRREGULAR_PLURALS.get(sing) == plur:
            return True
        if plur in (sing + "s", sing + "es"):
            return True
        if sing.endswith("y") and plur == sing[:-1] + "ies":
            return True
        if sing.endswith("f") and plur == sing[:-1] + "ves":
            return True
    # common learner error: regular suffix on an irregular noun (child -> childs)
    for sing, plur in IRREGULAR_PLURALS.items():
        if {a, b} == {sing + "s", plur}:
            return True
    return False


# ----------------------------------------------------------------------------- classify


def classify(edit: Edit, prev_token: str = "", at_sentence_start: bool = False) -> str:
    """Return the category of `edit`."""
    o, c = edit.o, edit.c
    ol, cl = [t.lower() for t in o], [t.lower() for t in c]
    changed = ol + cl

    # 1. punctuation / capitalisation only
    if ol == cl and o != c:
        return PUNCT
    if all(is_punct(t) for t in o + c):
        return PUNCT

    # 2. word order: same words, different order
    if len(o) > 1 and sorted(ol) == sorted(cl) and ol != cl:
        return WORD_ORDER

    # 3. closed-class words
    if all(t in PRONOUNS for t in changed):
        return PRON
    if all(t in DETERMINERS for t in changed):
        return DET
    if all(t in PREPOSITIONS for t in changed):
        return PREP
    # merged edit such as "on the" -> "in": a preposition change together with a determiner that
    # was dropped or added. It is one grammatical fix (preposition), not a lexical rewrite.
    if all(t in PREPOSITIONS or t in DETERMINERS for t in changed) and any(t in PREPOSITIONS for t in changed):
        return PREP

    # 4. one-to-one replacements
    if len(o) == 1 and len(c) == 1:
        vo, vc = verb_info(o[0]), verb_info(c[0])
        # singular/plural noun pair (but 'go'/'goes' style pairs are verbs)
        if _is_plural_pair(o[0], c[0]):
            verby = (vo is not None and vc is not None) or prev_token.lower() in SUBJECT_PRONOUNS
            nouny = prev_token.lower() in DETERMINERS or prev_token.lower() in NUMBER_WORDS or prev_token.isdigit()
            if verby and not nouny:
                return SVA
            return NOUN_NUM
        if vo and vc and vo[0] == vc[0]:
            return SVA if _tense_group(vo[1]) == _tense_group(vc[1]) else TENSE
        if vo and vc and vo[0] != vc[0] and o[0].lower() in BE_FORMS | MODALS and c[0].lower() in BE_FORMS | MODALS:
            return TENSE
        # spelling: one token, very similar characters
        if len(o[0]) >= 3 and SequenceMatcher(None, ol[0], cl[0]).ratio() >= 0.8:
            return SPELLING
        # transposed letters ("yaer" -> "year"): same letters, different order, 4+ characters
        if len(o[0]) >= 4 and ol[0] != cl[0] and sorted(ol[0]) == sorted(cl[0]) and vo is None and vc is None:
            return SPELLING

    # 4b. words wrongly split or joined ("alot" -> "a lot", "some thinmg" -> "something")
    if len(o) != len(c) and all(t.isalpha() for t in o + c):
        jo, jc = "".join(ol), "".join(cl)
        if len(jo) >= 4 and SequenceMatcher(None, jo, jc).ratio() >= 0.8:
            return SPELLING

    # 5. multi-token verb-phrase changes (have seen -> saw, is working -> has been working,
    #    will rain -> rains). Every changed word must be verb-like AND the two sides must share a
    #    lemma (or one side must be empty: an auxiliary was inserted/removed). A swap such as
    #    "completed" -> "finished" is a lexical change, not a tense change.
    alpha = [t for t in changed if not is_punct(t)]
    if alpha and (len(o) + len(c)) <= 6:
        def lemmas(toks):
            return {verb_info(t)[0] for t in toks if verb_info(t) is not None}
        verbish = all(verb_info(t) is not None or t in BE_FORMS or t in MODALS for t in alpha)
        if verbish and (not o or not c or (lemmas(o) & lemmas(c))):
            return TENSE

    # 6. anything else is a lexical/stylistic change
    return OTHER


# ----------------------------------------------------------------------------- explanations


def explain(edit: Edit, category: str) -> str:
    o = " ".join(edit.o)
    c = " ".join(edit.c)
    q = lambda s: f"'{s}'"
    if category == SVA:
        return (f"The verb must agree with its subject in number and person, so use {q(c)} instead of {q(o)}.")
    if category == TENSE:
        return (f"The verb form does not fit the tense or time context of the sentence; "
                f"use {q(c)} instead of {q(o)}.")
    if category == DET:
        if not o:
            return f"A determiner is missing here: add {q(c)}."
        if not c:
            return f"The {q(o)} is not needed here; remove it."
        return (f"Use {q(c)} instead of {q(o)} ('a' goes before a consonant sound, "
                f"'an' before a vowel sound, 'the' for something specific).")
    if category == PREP:
        if not c:
            return f"The preposition {q(o)} is not needed after this word; remove it."
        if not o:
            return f"A preposition is missing here: add {q(c)}."
        return f"This word takes the preposition {q(c)}, not {q(o)}."
    if category == PRON:
        return (f"The pronoun must agree with the noun it refers to (person, number, gender, case); "
                f"use {q(c)} instead of {q(o)}.")
    if category == WORD_ORDER:
        return f"The word order is not natural English here; it should read {q(c)}."
    if category == NOUN_NUM:
        return (f"Wrong singular/plural form: use {q(c)} instead of {q(o)} "
                f"(check the number word or determiner before it).")
    if category == SPELLING:
        return f"Spelling: {q(o)} should be {q(c)}."
    if category == PUNCT:
        return "Punctuation or capitalisation fix."
    return f"Changed {q(o)} to {q(c)}."

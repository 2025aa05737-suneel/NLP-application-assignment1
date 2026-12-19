"""A small rule-based grammar corrector.

It plays two roles in the project:
  1. the *rule-based baseline* in the comparative analysis (Task 4B), and
  2. an offline fallback so the web app still runs when the T5 model is not installed.

It covers five categories: subject-verb agreement, verb tense (using the time expression as
context), articles (a/an by *sound*), prepositions (fixed collocations) and singular/plural nouns.
It deliberately does NOT try to cover everything; the gaps are what the T5 model is for.
"""
import re

from lexicon import (
    A_BEFORE_VOWEL_LETTER, AN_BEFORE_CONSONANT_LETTER, COMMON_NOUNS, IRREGULAR_PLURALS,
    IRREGULAR_VERBS, PAST_TIME_MARKERS, PREP_COLLOCATIONS, REGULAR_VERBS, UNI_EXCEPTIONS,
)

_I = re.IGNORECASE


def _keep_case(src: str, repl: str) -> str:
    """Give `repl` the same leading capitalisation as `src`."""
    if src[:1].isupper():
        return repl[:1].upper() + repl[1:]
    return repl


def _third_person(v: str) -> str:
    if v == "have":
        return "has"
    if v.endswith(("s", "x", "z", "ch", "sh", "o")):
        return v + "es"
    if v.endswith("y") and v[-2:-1] not in "aeiou":
        return v[:-1] + "ies"
    return v + "s"


def _base_verbs() -> set:
    return set(REGULAR_VERBS) | set(IRREGULAR_VERBS) | {"are", "were"}


# ----------------------------------------------------------------------------- articles

def _article_for(word: str) -> str:
    w = word.lower()
    if w.startswith(AN_BEFORE_CONSONANT_LETTER):
        return "an"
    if w.startswith(A_BEFORE_VOWEL_LETTER) and not w.startswith(UNI_EXCEPTIONS):
        return "a"
    return "an" if w[:1] in "aeiou" else "a"


def fix_articles(s: str) -> str:
    def repl(m):
        art, word = m.group(1), m.group(2)
        if len(word) > 1 and word.isupper():  # acronym such as NLP / MBA: sound depends on letter name
            return m.group(0)
        right = _article_for(word)
        if art.lower() == right:
            return m.group(0)
        return f"{_keep_case(art, right)} {word}"
    return re.sub(r"\b(a|an)\s+([A-Za-z][\w'-]*)", repl, s, flags=_I)


# ----------------------------------------------------------------------------- agreement

def fix_subject_verb(s: str) -> str:
    # verbs whose simple past equals the base form (put, set, read...) are ambiguous -> skip them
    ambiguous = {v for v, (past, _pp) in IRREGULAR_VERBS.items() if past == v}
    verbs = _base_verbs() - {"are", "were"} - ambiguous
    verb_alt = "|".join(sorted(verbs, key=len, reverse=True))

    # he/she/it + base verb (or plural be) -> 3rd person singular.
    # Only in subject position (sentence start or after a conjunction/comma) so that
    # "Did he go?", "let it go", "make it work" are left alone.
    def sg3(m):
        lead, subj, v = m.group(1), m.group(2), m.group(3)
        vl = v.lower()
        new = {"are": "is", "were": "was", "don't": "doesn't"}.get(vl, _third_person(vl))
        return f"{lead}{subj} {_keep_case(v, new)}"
    s = re.sub(rf"(^|[,;]\s*|\b(?:and|but|or|that|because|when|if|while|so|then|although|though)\s+)(he|she|it)\s+({verb_alt}|are|were|don't)\b",
               sg3, s, flags=_I)

    # each/every/everyone/everybody/someone/... (+ noun) + plural verb -> singular
    def each(m):
        pre, v = m.group(1), m.group(2)
        new = {"are": "is", "were": "was", "have": "has", "do": "does", "don't": "doesn't"}.get(v.lower())
        if new is None:
            new = _third_person(v.lower())
        return f"{pre} {_keep_case(v, new)}"
    s = re.sub(r"\b((?:each|every)\s+\w+|everyone|everybody|someone|somebody|nobody|anyone)\s+(have|are|were|do|don't|go)\b",
               each, s, flags=_I)

    # they/we/you + singular be/have/do -> plural
    plural_map = {"was": "were", "is": "are", "has": "have", "does": "do", "doesn't": "don't"}
    s = re.sub(r"\b(they|we|you)\s+(was|is|has|does|doesn't)\b",
               lambda m: f"{m.group(1)} {_keep_case(m.group(2), plural_map[m.group(2).lower()])}", s, flags=_I)

    # "The <plural head noun> of the <noun> is" -> head noun decides agreement (not the nearest noun)
    def head_plural(m):
        v = m.group(4)
        new = {"is": "are", "was": "were", "has": "have", "does": "do"}[v.lower()]
        return f"{m.group(1)} of {m.group(2) or ''}{m.group(3)} {_keep_case(v, new)}"
    s = re.sub(r"\b((?:the|these|those|my|our|their|his|her)\s+\w{3,}s)\s+of\s+((?:the|a|an|this|that|my|our|their)\s+)?(\w+)\s+(is|was|has|does)\b",
               lambda m: head_plural(m) if _plural_head(m.group(1)) else m.group(0), s, flags=_I)

    # "The <singular head noun> of the <plural noun> are" -> singular verb
    def head_singular(m):
        v = m.group(4)
        new = {"are": "is", "were": "was", "have": "has", "do": "does"}[v.lower()]
        return f"{m.group(1)} of {m.group(2) or ''}{m.group(3)} {_keep_case(v, new)}"
    s = re.sub(r"\b((?:the|this|that|my|our|his|her)\s+[a-z]{3,})\s+of\s+((?:the|these|those|my|our|their)\s+)?(\w+s)\s+(are|were|have|do)\b",
               lambda m: head_singular(m) if _singular_head(m.group(1)) else m.group(0), s, flags=_I)
    return s


_NOT_PLURAL = {"news", "series", "species", "mathematics", "physics", "economics", "politics",
               "athletics", "means", "status", "analysis", "basis", "thesis"}


def _plural_head(phrase: str) -> bool:
    noun = phrase.split()[-1].lower()
    return noun.endswith("s") and not noun.endswith(("ss", "us", "is")) and noun not in _NOT_PLURAL


def _singular_head(phrase: str) -> bool:
    noun = phrase.split()[-1].lower()
    return not noun.endswith("s") or noun.endswith(("ss", "us", "is")) or noun in _NOT_PLURAL


# ----------------------------------------------------------------------------- tense

_PP_TO_PAST = {pp: past for _, (past, pp) in IRREGULAR_VERBS.items()}


def fix_tense(s: str) -> str:
    """present perfect + a finished-past time expression -> simple past (context dependent).

    "I have seen him yesterday"  -> "I saw him yesterday"
    "She has finished it two hours ago" -> "She finished it two hours ago"
    """
    if not re.search(PAST_TIME_MARKERS, s, flags=_I):
        return s

    def repl(m):
        pp = m.group(2)
        pl = pp.lower()
        if pl == "been":
            return m.group(0)
        if pl in _PP_TO_PAST:
            return _PP_TO_PAST[pl]
        if pl.endswith("ed"):
            return pp
        return m.group(0)
    # note: subject stays; only "have/has + participle" collapses to the past form
    return re.sub(r"\b(have|has)\s+(\w+)\b", repl, s, flags=_I)


# ----------------------------------------------------------------------------- prepositions

def fix_prepositions(s: str) -> str:
    for pattern, repl in PREP_COLLOCATIONS:
        def sub(m, repl=repl):
            out = m.expand(repl)
            return _keep_case(m.group(0), out)
        s = re.sub(pattern, sub, s, flags=_I)
    return s


# ----------------------------------------------------------------------------- noun number

def _pluralise(noun: str) -> str:
    if noun in IRREGULAR_PLURALS:
        return IRREGULAR_PLURALS[noun]
    if noun.endswith("y") and noun[-2:-1] not in "aeiou":
        return noun[:-1] + "ies"
    if noun.endswith(("s", "x", "ch", "sh")):
        return noun + "es"
    return noun + "s"


def fix_noun_number(s: str) -> str:
    nouns = "|".join(sorted(COMMON_NOUNS, key=len, reverse=True))
    quant = r"two|three|four|five|six|seven|eight|nine|ten|many|several|these|those|few|both"
    # also repair learner plurals like "childs"
    for sing, plur in IRREGULAR_PLURALS.items():
        s = re.sub(rf"\b{sing}s\b", lambda m, p=plur: _keep_case(m.group(0), p), s, flags=_I)
    return re.sub(rf"\b({quant})\s+({nouns})\b", lambda m: f"{m.group(1)} {_pluralise(m.group(2).lower())}", s, flags=_I)


# ----------------------------------------------------------------------------- public API

def rule_correct(sentence: str) -> str:
    s = sentence
    for fn in (fix_subject_verb, fix_tense, fix_prepositions, fix_articles, fix_noun_number):
        s = fn(s)
    return s

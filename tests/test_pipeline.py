"""Offline tests (no model needed):  python -m unittest discover -s tests -v"""
import os
import sys
import unittest
from types import SimpleNamespace

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from app import create_app                      # noqa: E402
from classifier import (                         # noqa: E402
    DET, NOUN_NUM, PREP, PRON, SVA, TENSE, WORD_ORDER, classify)
from engine import GrammarEngine                 # noqa: E402
from evaluation import errant_edit_key           # noqa: E402
from rule_corrector import rule_correct          # noqa: E402
from text_utils import extract_edits, split_sentences, tokenize  # noqa: E402


def category_of(src, tgt):
    a = tokenize(src)
    _, edits = extract_edits(a, tokenize(tgt))
    return [classify(e, a[e.i1 - 1] if e.i1 else "", e.i1 == 0) for e in edits]


class TextUtils(unittest.TestCase):
    def test_sentence_split(self):
        self.assertEqual(split_sentences("She go. They was playing cricket! Is it? Dr. Rao agreed."),
                         ["She go.", "They was playing cricket!", "Is it?", "Dr. Rao agreed."])

    def test_newlines_and_empty(self):
        self.assertEqual(split_sentences("One.\n\nTwo."), ["One.", "Two."])
        self.assertEqual(split_sentences("   "), [])


class ErrantEvaluation(unittest.TestCase):
    def test_official_edit_identity(self):
        edit = SimpleNamespace(o_start=1, o_end=2, c_str="goes", type="R:VERB:SVA")
        self.assertEqual(errant_edit_key(edit), (1, 2, "goes", "R:VERB:SVA"))


class Classifier(unittest.TestCase):
    def test_categories(self):
        cases = [
            ("She go to college.", "She goes to college.", [SVA]),
            ("They was playing.", "They were playing.", [SVA]),
            ("I have seen him yesterday.", "I saw him yesterday.", [TENSE]),
            ("Yesterday we go home.", "Yesterday we went home.", [TENSE]),
            ("I bought an university book.", "I bought a university book.", [DET]),
            ("She is best student.", "She is the best student.", [DET]),
            ("I am interested on NLP.", "I am interested in NLP.", [PREP]),
            ("She discussed about it.", "She discussed it.", [PREP]),
            ("The girl lost his umbrella.", "The girl lost her umbrella.", [PRON]),
            ("What you are doing?", "What are you doing?", [WORD_ORDER]),
            ("Where he is going?", "Where is he going?", [WORD_ORDER]),
            ("He has three brother.", "He has three brothers.", [NOUN_NUM]),
            ("Many childs play.", "Many children play.", [NOUN_NUM]),
        ]
        for src, tgt, expected in cases:
            self.assertEqual(category_of(src, tgt), expected, f"{src!r} -> {tgt!r}")


class NewBehaviour(unittest.TestCase):
    def test_normalize_spacing(self):
        from text_utils import normalize_spacing
        self.assertEqual(normalize_spacing("it 's fine , do n't worry ."), "it's fine, don't worry.")

    def test_aligned_replace_is_split_per_token(self):
        a = tokenize("many acadmic subject here")
        _, edits = extract_edits(a, tokenize("many academic subjects here"))
        self.assertEqual([(" ".join(e.o), " ".join(e.c)) for e in edits],
                         [("acadmic", "academic"), ("subject", "subjects")])

    def test_word_order_edit_not_split(self):
        a = tokenize("What you are doing ?")
        _, edits = extract_edits(a, tokenize("What are you doing ?"))
        self.assertEqual(len(edits), 1)

    def test_merged_determiner_preposition_edit(self):
        self.assertEqual(category_of("isolated on the society", "isolated in society")[0], PREP)

    def test_transposed_spelling_and_split_word(self):
        from classifier import SPELLING
        self.assertEqual(category_of("year after yaer", "year after year"), [SPELLING])
        self.assertEqual(category_of("we have alot of time", "we have a lot of time"), [SPELLING])


class RuleCorrector(unittest.TestCase):
    def test_illustrative_cases(self):
        pairs = [
            ("She go to college every day.", "She goes to college every day."),
            ("He have completed the assignment.", "He has completed the assignment."),
            ("They was playing cricket.", "They were playing cricket."),
            ("I am interested on NLP.", "I am interested in NLP."),
            ("Each student have submitted the report.", "Each student has submitted the report."),
            ("The results of the experiment is significant.", "The results of the experiment are significant."),
            ("She discussed about the research proposal.", "She discussed the research proposal."),
            ("He bought an university book.", "He bought a university book."),
            ("I have seen him yesterday.", "I saw him yesterday."),
        ]
        for src, tgt in pairs:
            self.assertEqual(rule_correct(src), tgt)

    def test_correct_sentences_untouched(self):
        for s in ["The students completed their assignments.", "Did he go there?", "Let it go.",
                  "The news of the day is bad.", "He read the book yesterday.", "It is an NLP model."]:
            self.assertEqual(rule_correct(s), s)

    def test_context_dependent_agreement(self):
        # the verb agrees with the head noun, not the nearest noun
        self.assertEqual(rule_correct("The list of items are on the table."), "The list of items is on the table.")
        self.assertEqual(rule_correct("The results of the experiment is good."), "The results of the experiment are good.")


class Guard(unittest.TestCase):
    def setUp(self):
        self.engine = GrammarEngine()

    def run_guard(self, src, cand, guard=True):
        return self.engine._analyse(src, cand, guard=guard)

    def test_paraphrase_of_correct_sentence_is_rejected(self):
        r = self.run_guard("The students completed their assignments.", "The pupils finished their assignments.")
        self.assertEqual(r["corrected"], "The students completed their assignments.")
        self.assertFalse(r["has_error"])
        raw = self.run_guard("The students completed their assignments.", "The pupils finished their assignments.", guard=False)
        self.assertTrue(raw["has_error"])          # without the guard it is over-corrected

    def test_good_edit_kept_bad_edit_dropped(self):
        r = self.run_guard("He go to school and eat lunch quickly.", "He goes to school and has lunch rapidly.")
        self.assertEqual(r["corrected"], "He goes to school and eat lunch quickly.")
        self.assertEqual([e["category"] for e in r["errors"]], [SVA])
        self.assertEqual(len(r["rejected_edits"]), 2)

    def test_added_clause_is_rejected_but_fix_kept(self):
        r = self.run_guard("I am interested on NLP.", "I am interested in NLP, as it is useful.")
        self.assertEqual(r["corrected"], "I am interested in NLP.")

    def test_stylistic_commas_rejected(self):
        r = self.run_guard("We like apples oranges and bananas.", "We like apples, oranges, and bananas.")
        self.assertFalse(r["has_error"])

    def test_capitalisation_and_final_period_accepted(self):
        r = self.run_guard("i have seen him yesterday", "I saw him yesterday.")
        self.assertEqual(r["corrected"], "I saw him yesterday.")

    def test_no_lowercasing(self):
        r = self.run_guard("The cat sat on the mat.", "A feline rested upon the rug.")
        self.assertEqual(r["corrected"], "The cat sat on the mat.")


class Api(unittest.TestCase):
    def setUp(self):
        self.client = create_app(GrammarEngine()).test_client()

    def test_correct_rules(self):
        r = self.client.post("/correct", json={"text": "She go to college every day. They was playing cricket.", "mode": "rules"})
        self.assertEqual(r.status_code, 200)
        data = r.get_json()
        self.assertEqual([x["corrected"] for x in data["results"]],
                         ["She goes to college every day.", "They were playing cricket."])
        self.assertEqual(data["results"][0]["error_category"], SVA)
        for key in ("original", "corrected", "error_category", "errors", "segments"):
            self.assertIn(key, data["results"][0])

    def test_validation(self):
        self.assertEqual(self.client.post("/correct", json={}).status_code, 400)
        self.assertEqual(self.client.post("/correct", json={"text": "   "}).status_code, 400)
        self.assertEqual(self.client.post("/correct", json={"text": "x", "mode": "nope"}).status_code, 400)
        self.assertEqual(self.client.post("/correct", data="x").status_code, 415)
        self.assertEqual(self.client.post("/correct", json={"text": "a" * 6000}).status_code, 413)

    def test_missing_model_gives_503_not_crash(self):
        r = self.client.post("/correct", json={"text": "She go home.", "mode": "t5_guarded"})
        self.assertIn(r.status_code, (200, 503))   # 503 when torch/transformers are not installed


if __name__ == "__main__":
    unittest.main()

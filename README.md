# Grammar Error Detection and Correction (Flask + T5)

Web application with three layers:

| Layer | Files | Role |
|---|---|---|
| 1. Frontend | `templates/index.html`, `static/style.css`, `static/script.js` | Input, "Check Grammar", Clear, highlighted original/corrected text, categories, explanations; talks to Flask with `fetch()` |
| 2. Backend | `app.py` | `POST /correct`, validation, JSON responses, error handling |
| 3. NLP engine | `engine.py`, `t5_corrector.py`, `rule_corrector.py`, `classifier.py`, `text_utils.py`, `lexicon.py` | Sentence splitting, candidate correction, edit extraction, error classification, overcorrection guard |

Evaluation: `evaluation.py`. Dataset preparation: `prepare_dataset.py`. Tests: `tests/`.

## 1. Install and run

```bash
python -m venv venv
source venv/bin/activate            # Windows: venv\Scripts\activate
pip install -r requirements.txt
python app.py                        # first run downloads the T5 model (~900 MB)
```
Open http://127.0.0.1:5000

* No GPU is needed; CPU is fine for a few sentences (each sentence takes roughly 1-3 s on CPU).
* `GEC_PRELOAD=0 python app.py` starts instantly and loads the model on the first request.
* If `torch`/`transformers` are missing, the app still starts and the **Rule-based** method works.
* Other models: `GEC_MODEL_NAME=prithivida/grammar_error_correcter_v1 GEC_TASK_PREFIX="gec: " python app.py`

## 2. REST API

`POST /correct`, `Content-Type: application/json`
```json
{ "text": "She go to college every day. They was playing cricket.", "mode": "t5_guarded" }
```
`mode` is optional: `t5_guarded` (default), `t5_raw`, `rules`.

Response (trimmed):
```json
{
  "mode": "t5_guarded",
  "summary": {"sentences": 2, "sentences_with_errors": 2, "total_errors": 2, "rejected_edits": 0},
  "results": [{
    "original": "She go to college every day.",
    "corrected": "She goes to college every day.",
    "has_error": true,
    "error_category": "Subject-verb agreement",
    "errors": [{"category": "Subject-verb agreement", "original_text": "go", "corrected_text": "goes",
                "explanation": "The verb must agree with its subject ...", "type": "replace"}],
    "segments": [ ... chunks used by the frontend for highlighting ... ],
    "rejected_edits": []
  }]
}
```
Errors: `400` empty/invalid input or unknown mode, `413` too long, `415` not JSON, `503` model unavailable, `500` unexpected.
`GET /health` reports whether the model is loaded.

## 3. How the engine works

For every sentence: **candidate -> diff -> classify -> guard -> output**.

1. **Candidate**: T5 (`vennify/t5-base-grammar-correction`, pretrained, *inference only*) or the rule-based corrector.
2. **Diff**: token-level alignment (difflib) between original and candidate. Alignment is case-insensitive so a capitalisation fix is its own edit; a word that only moves is merged into one *word order* edit.
3. **Classify** every edit (aligned many-to-many replacements are first split into one edit per token; merged determiner+preposition edits, transposed letters and wrongly split/joined words are recognised) with `classifier.py` (lexicons for determiners, prepositions, pronouns, irregular verbs and plural nouns). Categories: subject-verb agreement, verb tense/aspect, article/determiner, preposition, pronoun agreement, word order, singular/plural noun, plus spelling and punctuation/capitalisation.
4. **Guard (overcorrection prevention)**: each edit is accepted or rejected:
   * edit longer than `GEC_MAX_EDIT_SPAN` (4) tokens: rejected (added or rewritten phrases)
   * category *Other* (synonym swaps, paraphrase): rejected, it may change the meaning
   * stylistic punctuation (e.g. added commas) and lower-casing: rejected; only capitalisation and sentence-final `. ? !` are accepted
   * if 3+ substantive edits survive and together change more than `GEC_MAX_EDIT_RATIO` (0.5) of the sentence: all rejected (a rewrite, not a fix)
   Rejected edits keep the user's original words and are listed in the UI under "suggested change(s) not applied".
5. **Output**: corrected sentence (accepted edits only), error list, highlight segments.

**Context-dependent correction** (advanced requirement), with examples to show in the report:
* `I have seen him yesterday` -> `I saw him yesterday`: the correct tense depends on the time expression, not on the verb alone (the rule corrector implements this explicitly; T5 learns it from context).
* `The results of the experiment is significant` -> `are` but `The list of items are ...` -> `is`: the verb agrees with the *head noun*, not the nearest noun.

## 4. Task 1 - dataset

Download the Kaggle dataset (login required), then:
```bash
python prepare_dataset.py --input path/to/train.csv
# if the columns are not detected automatically:
python prepare_dataset.py --input train.csv --input-col "<erroneous column>" --target-col "<corrected column>"
```
Outputs in `data/`: `processed_pairs.csv`, `category_stats.csv` (category distribution = evidence of >= 4 categories), `kaggle_test_sample.csv` (60 unseen pairs for evaluation). Preprocessing keeps case, punctuation, tense, number and articles untouched.

## 5. Task 4 - evaluation

```bash
# A. 45 hand-written sentences (33 erroneous + 12 correct controls), data/test_set.csv
python evaluation.py --modes rules t5_raw t5_guarded --errant --out results_testset
# B. 200 held-out Kaggle sentences (188 erroneous + 12 controls)
python evaluation.py --modes rules t5_raw t5_guarded --errant --test-file data/kaggle_test_sample.csv --out results_kaggle
# C. more stable overcorrection rate: add 100 extra already-correct sentences as controls
python evaluation.py --modes rules t5_raw t5_guarded --test-file data/test_set.csv --extra-controls 100 --out results_controls
```
Writes `comparison.md` and `details_<mode>.csv` (column `outcome`: `correct`, `missed error`,
`wrong or partial correction`, `overcorrection`) and, with `--errant`, `errant_categories_<mode>.csv`.

* **Spacing normalisation:** the Kaggle text is pre-tokenised ("facts ."). `evaluation.py` normalises
  spacing of inputs and references (`text_utils.normalize_spacing`) so a spacing difference is not scored
  as a grammar error. `--keep-spacing` switches this off. ERRANT is called with `tokenise=True`.
* **Precision / Recall / F0.5**: edit-level; an edit is a true positive only if span and replacement match.
  F0.5 counts precision twice as much as recall because a wrong correction is worse than a missed one.
* **Exact match** and **GLEU** (needs `nltk`). **Overcorrection rate** = modified control sentences / all controls.
* **ERRANT** (`--errant`): official edit-level scoring with error-type labels (`en_core_web_sm` in requirements).
* **Configurations compared:** rule-based vs model-based, and T5 with vs without the guard.
* `results_kaggle/` holds the final evaluation on the 200 held-out Kaggle sentences and `results_testset/` the final
  evaluation on `data/test_set.csv` (45 hand-written sentences), both with the real T5 model.

## 6. Tests

```bash
python -m unittest discover -s tests -v      # 21 offline tests, no model needed
```

## 7. Known limitations (state these in the report)

* The classifier and rule corrector are **lexicon-based**: unknown verbs and nouns can be mislabelled (e.g. a plural noun vs a 3rd-person verb). Using spaCy POS tags or ERRANT would be the upgrade.
* The rule corrector was written with the ten assignment sentences in mind, so those are optimistic. `data/test_set.csv` (hand-written, unseen) and `kaggle_test_sample.csv` give an unbiased comparison.
* The model is used **only for inference**; it is not fine-tuned here. Say so explicitly in the report (the assignment asks you to distinguish inference from training).
* Sentences are corrected independently, so cross-sentence context (pronoun reference, tense consistency across a paragraph) is not used.
* The regex sentence splitter handles common abbreviations only; NLTK punkt is used automatically when its data is installed (`python -m nltk.downloader punkt_tab`).

## 8. Ideas for extra credit

* Fine-tune T5 on `processed_pairs.csv` (Colab GPU) and add it as a fourth mode.
* Add LanguageTool (`language_tool_python`, needs Java) as another backend for the comparison table.
* Compare the ERRANT category labels and scores with the built-in classifier.

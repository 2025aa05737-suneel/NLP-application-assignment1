"""Experimental evaluation (Task 4).

    python evaluation.py --modes rules t5_raw t5_guarded
    python evaluation.py --modes rules --test-file data/kaggle_test_sample.csv
    python evaluation.py --errant --modes rules t5_raw t5_guarded

Test file columns: input, reference, is_control (0/1, optional), category (optional).

Metrics
  * Edit-level Precision / Recall / F0.5 : the hypothesis edits and the reference edits are both
    obtained by aligning against the *source* sentence; an edit counts as a true positive only if
    it has the same span and the same replacement (the same idea as ERRANT, with a simpler aligner).
    F0.5 weights precision twice as much as recall: a wrong "correction" annoys users more than a
    missed error.
  * Exact match : the corrected sentence equals the reference (control sentences must stay unchanged).
  * GLEU        : sentence-level n-gram metric that rewards changes the reference makes and penalises
    changes it does not (computed with NLTK when installed).
  * Overcorrection rate : share of already-correct control sentences that the system modified.
  * ERRANT      : optional official edit-level correction scoring with error-type labels.
"""
import argparse
import os
import sys
from collections import Counter

import pandas as pd

from engine import MODES, T5_MODES, GrammarEngine
from t5_corrector import T5Unavailable
from text_utils import edit_key, extract_edits, normalize_spacing, tokenize


def f_beta(p: float, r: float, beta: float = 0.5) -> float:
    if p + r == 0:
        return 0.0
    b2 = beta * beta
    return (1 + b2) * p * r / (b2 * p + r)


def gleu(source: str, reference: str, hypothesis: str):
    try:
        from nltk.translate.gleu_score import sentence_gleu
    except ImportError:
        return None
    return sentence_gleu([tokenize(reference)], tokenize(hypothesis))


def errant_edit_key(edit) -> tuple:
    """ERRANT correction identity: span, replacement, and official error type."""
    return (edit.o_start, edit.o_end, edit.c_str, edit.type)


def errant_edit_text(edit) -> str:
    return f"{edit.type}: {edit.o_str}->{edit.c_str}"


def load_errant():
    try:
        import errant
    except ImportError as exc:
        raise RuntimeError(
            "ERRANT is not installed. Run: pip install -r requirements.txt") from exc
    try:
        return errant.load("en")
    except OSError as exc:
        raise RuntimeError(
            "ERRANT's English model is missing. Run: "
            "python -m pip install https://github.com/explosion/spacy-models/"
            "releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl"
        ) from exc


def evaluate_mode(engine: GrammarEngine, df: pd.DataFrame, mode: str, errant_annotator=None):
    inputs = df["input"].tolist()
    if mode in T5_MODES:
        engine.t5.correct_batch(inputs)            # one batched pass, cached for later modes

    tp = fp = fn = 0
    errant_tp = errant_fp = errant_fn = 0
    errant_categories = Counter()
    rows, gleus = [], []
    for _, r in df.iterrows():
        src, ref = r["input"], r["reference"]
        res = engine.correct_sentence(src, mode)
        hyp = res["corrected"]
        a = tokenize(src)
        hyp_edits = {edit_key(e) for e in extract_edits(a, tokenize(hyp))[1]}
        ref_edits = {edit_key(e) for e in extract_edits(a, tokenize(ref))[1]}
        tp += len(hyp_edits & ref_edits)
        fp += len(hyp_edits - ref_edits)
        fn += len(ref_edits - hyp_edits)

        errant_hyp_text = ""
        errant_ref_text = ""
        if errant_annotator is not None:
            source = errant_annotator.parse(src, tokenise=True)
            hyp_annotated = errant_annotator.parse(hyp, tokenise=True)
            ref_annotated = errant_annotator.parse(ref, tokenise=True)
            hyp_errant = errant_annotator.annotate(source, hyp_annotated)
            ref_errant = errant_annotator.annotate(source, ref_annotated)
            hyp_errant_keys = {errant_edit_key(e) for e in hyp_errant}
            ref_errant_keys = {errant_edit_key(e) for e in ref_errant}
            errant_tp += len(hyp_errant_keys & ref_errant_keys)
            errant_fp += len(hyp_errant_keys - ref_errant_keys)
            errant_fn += len(ref_errant_keys - hyp_errant_keys)
            for edit in hyp_errant:
                key = errant_edit_key(edit)
                if key in ref_errant_keys:
                    errant_categories[f"{edit.type} TP"] += 1
                else:
                    errant_categories[f"{edit.type} FP"] += 1
            for edit in ref_errant:
                key = errant_edit_key(edit)
                if key not in hyp_errant_keys:
                    errant_categories[f"{edit.type} FN"] += 1
            errant_hyp_text = "; ".join(errant_edit_text(e) for e in hyp_errant)
            errant_ref_text = "; ".join(errant_edit_text(e) for e in ref_errant)

        is_control = bool(r.get("is_control", 0)) or src == ref
        if hyp == ref:
            outcome = "correct"
        elif is_control:
            outcome = "overcorrection"
        elif hyp == src:
            outcome = "missed error"
        else:
            outcome = "wrong or partial correction"
        g = gleu(src, ref, hyp)
        if g is not None:
            gleus.append(g)
        rows.append({
            "id": r.get("id", ""), "category": r.get("category", ""), "input": src, "reference": ref,
            "hypothesis": hyp, "outcome": outcome,
            "detected_categories": res["error_category"],
            "rejected_by_guard": "; ".join(f"{x['original_text']}->{x['corrected_text']} ({x['reason']})"
                                           for x in res["rejected_edits"]),
            "errant_hypothesis_edits": errant_hyp_text,
            "errant_reference_edits": errant_ref_text,
        })
    out = pd.DataFrame(rows)

    precision = tp / (tp + fp) if tp + fp else 1.0
    recall = tp / (tp + fn) if tp + fn else 1.0
    errant_precision = errant_tp / (errant_tp + errant_fp) if errant_tp + errant_fp else 1.0
    errant_recall = errant_tp / (errant_tp + errant_fn) if errant_tp + errant_fn else 1.0
    controls = out[out["outcome"].isin(["correct", "overcorrection"]) & (out["input"] == out["reference"])]
    errors = out[out["input"] != out["reference"]]
    summary = {
        "Mode": mode,
        "Sentences": len(out),
        "TP": tp, "FP": fp, "FN": fn,
        "Precision": round(precision, 3),
        "Recall": round(recall, 3),
        "F0.5": round(f_beta(precision, recall), 3),
        "Exact match (all)": round((out["outcome"] == "correct").mean(), 3),
        "Exact match (erroneous only)": round((errors["outcome"] == "correct").mean(), 3) if len(errors) else None,
        "GLEU": round(sum(gleus) / len(gleus), 3) if gleus else "n/a (install nltk)",
        "Controls": len(controls),
        "Overcorrected controls": int((controls["outcome"] == "overcorrection").sum()),
        "Overcorrection rate": round((controls["outcome"] == "overcorrection").mean(), 3) if len(controls) else None,
    }
    if errant_annotator is not None:
        summary.update({
            "ERRANT TP": errant_tp,
            "ERRANT FP": errant_fp,
            "ERRANT FN": errant_fn,
            "ERRANT Precision": round(errant_precision, 3),
            "ERRANT Recall": round(errant_recall, 3),
            "ERRANT F0.5": round(f_beta(errant_precision, errant_recall), 3),
        })

    category_rows = []
    if errant_annotator is not None:
        categories = sorted({k.rsplit(" ", 1)[0] for k in errant_categories})
        for category in categories:
            cat_tp = errant_categories[f"{category} TP"]
            cat_fp = errant_categories[f"{category} FP"]
            cat_fn = errant_categories[f"{category} FN"]
            cat_p = cat_tp / (cat_tp + cat_fp) if cat_tp + cat_fp else 1.0
            cat_r = cat_tp / (cat_tp + cat_fn) if cat_tp + cat_fn else 1.0
            category_rows.append({
                "Category": category,
                "TP": cat_tp,
                "FP": cat_fp,
                "FN": cat_fn,
                "Precision": round(cat_p, 3),
                "Recall": round(cat_r, 3),
                "F0.5": round(f_beta(cat_p, cat_r), 3),
            })
    return summary, out, pd.DataFrame(category_rows)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--modes", nargs="+", default=["rules"], choices=MODES)
    ap.add_argument("--test-file", default="data/test_set.csv")
    ap.add_argument("--out", default="results")
    ap.add_argument("--extra-controls", type=int, default=0,
                    help="append N already-correct sentences from --controls-file as extra control "
                         "sentences (gives a more stable overcorrection rate)")
    ap.add_argument("--controls-file", default="data/processed_pairs.csv")
    ap.add_argument("--keep-spacing", action="store_true",
                    help="do not normalise pre-tokenised spacing (\"facts .\" -> \"facts.\")")
    ap.add_argument("--errant", action="store_true",
                    help="add official ERRANT edit-level metrics and error-type labels")
    args = ap.parse_args()

    df = pd.read_csv(args.test_file)
    if "reference" not in df.columns or "input" not in df.columns:
        print("The test file needs 'input' and 'reference' columns.")
        return 1
    if args.extra_controls:
        pool = pd.read_csv(args.controls_file)
        pool = pool[pool["input"] == pool["reference"]]
        pool = pool[~pool["input"].isin(df["input"])]
        extra = pool.sample(n=min(args.extra_controls, len(pool)), random_state=42)[["input", "reference"]]
        extra["is_control"] = 1
        extra["category"] = "No error"
        df = pd.concat([df, extra], ignore_index=True)
        if "id" in df.columns:
            df["id"] = range(1, len(df) + 1)
        print(f"Added {len(extra)} extra control sentences from {args.controls_file}")
    if not args.keep_spacing:
        # The Kaggle text is pre-tokenised ("facts ."). Without this step every normally spaced model
        # output would differ from the reference by spacing alone, which is not a grammar error.
        df["input"] = df["input"].map(normalize_spacing)
        df["reference"] = df["reference"].map(normalize_spacing)
    os.makedirs(args.out, exist_ok=True)
    engine = GrammarEngine()
    errant_annotator = load_errant() if args.errant else None

    summaries = []
    for mode in args.modes:
        try:
            summary, detail, errant_categories = evaluate_mode(
                engine, df, mode, errant_annotator)
        except T5Unavailable as exc:
            print(f"[skip] {mode}: {exc}")
            continue
        summaries.append(summary)
        detail.to_csv(os.path.join(args.out, f"details_{mode}.csv"), index=False)
        if args.errant:
            errant_categories.to_csv(
                os.path.join(args.out, f"errant_categories_{mode}.csv"), index=False)
        print(f"\n=== {mode} ===")
        for k, v in summary.items():
            print(f"  {k:30s} {v}")
        fails = detail[detail["outcome"] != "correct"]
        print(f"  -> {len(fails)} sentences differ from the reference (see details_{mode}.csv)")
        if "category" in detail and detail["category"].notna().any():
            by_cat = detail.groupby("category")["outcome"].apply(lambda s: f"{(s == 'correct').sum()}/{len(s)}")
            print("  exact match by category:")
            for cat, val in by_cat.items():
                print(f"     {cat:30s} {val}")

    if summaries:
        columns = ["Mode", "Precision", "Recall", "F0.5", "GLEU",
                   "Exact match (all)", "Exact match (erroneous only)",
                   "Overcorrected controls", "Controls", "Overcorrection rate"]
        if args.errant:
            columns += ["ERRANT Precision", "ERRANT Recall", "ERRANT F0.5"]
        table = pd.DataFrame(summaries)[columns]
        path = os.path.join(args.out, "comparison.md")
        with open(path, "w", encoding="utf8") as f:
            f.write(table.to_markdown(index=False) if _has_tabulate() else table.to_string(index=False))
        print(f"\nComparison table written to {path}")
    return 0


def _has_tabulate() -> bool:
    try:
        import tabulate  # noqa: F401
        return True
    except ImportError:
        return False


if __name__ == "__main__":
    sys.exit(main())

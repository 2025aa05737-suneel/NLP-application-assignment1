"""Task 1 - dataset preparation and preprocessing.

Download the Kaggle dataset first (it needs a free Kaggle login):
  https://www.kaggle.com/datasets/pranav082001/grammaratical-error-correction-dataset
and unzip it, e.g. to data/kaggle/.

    python prepare_dataset.py --input data/kaggle/train.csv
    python prepare_dataset.py --input data/kaggle/train.csv --input-col "Ungrammatical Statement" --target-col "Standard English"

What it does
  1. loads the CSV and finds the (erroneous, corrected) columns (override with --input-col/--target-col)
  2. cleans it: whitespace, empty rows, duplicates, identical pairs are kept and counted separately
  3. splits multi-sentence rows into sentence pairs (when both sides have the same sentence count)
  4. classifies every edit with the project's classifier -> error-category distribution
  5. writes data/processed_pairs.csv, data/category_stats.csv and an unseen test sample
     data/kaggle_test_sample.csv (used by evaluation.py --test-file ...)

Nothing is lower-cased, stemmed or stripped of punctuation: tense, number, articles, and word
order are exactly the information the correction model needs.
"""
import argparse
import os
import re
import sys

import pandas as pd

from classifier import classify
from text_utils import extract_edits, split_sentences, tokenize

INPUT_HINTS = ("ungrammatical", "incorrect", "erroneous", "error", "source", "input", "original", "wrong", "before")
TARGET_HINTS = ("standard", "correct", "target", "output", "reference", "grammatical", "after", "fixed")


def find_columns(df: pd.DataFrame, input_col, target_col):
    cols = list(df.columns)
    lower = {c: str(c).lower() for c in cols}
    if input_col is None:
        input_col = next((c for c in cols if any(h in lower[c] for h in INPUT_HINTS)), None)
    if target_col is None:
        target_col = next((c for c in cols
                           if c != input_col and any(h in lower[c] for h in TARGET_HINTS)), None)
    if input_col is None or target_col is None:
        print(f"Could not tell which columns hold the erroneous and corrected text. Columns found: {cols}")
        print("Pass them explicitly with --input-col and --target-col.")
        sys.exit(1)
    return input_col, target_col


def clean(s: str) -> str:
    return re.sub(r"\s+", " ", str(s)).strip()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True, help="path to the Kaggle CSV")
    ap.add_argument("--input-col")
    ap.add_argument("--target-col")
    ap.add_argument("--out-dir", default="data")
    ap.add_argument("--test-size", type=int, default=60, help="rows reserved as an unseen test sample")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    df = pd.read_csv(args.input)
    icol, tcol = find_columns(df, args.input_col, args.target_col)
    print(f"Using input column '{icol}' and target column '{tcol}'  ({len(df)} rows)")

    df = df[[icol, tcol]].dropna().rename(columns={icol: "input", tcol: "reference"})
    df["input"] = df["input"].map(clean)
    df["reference"] = df["reference"].map(clean)
    df = df[(df["input"] != "") & (df["reference"] != "")].drop_duplicates().reset_index(drop=True)
    print(f"After cleaning and de-duplication: {len(df)} rows")

    pairs = []
    for _, r in df.iterrows():
        si, sr = split_sentences(r["input"]), split_sentences(r["reference"])
        if len(si) == len(sr):
            pairs.extend(zip(si, sr))
    pairs = pd.DataFrame(pairs, columns=["input", "reference"]).drop_duplicates().reset_index(drop=True)
    pairs["is_control"] = (pairs["input"] == pairs["reference"]).astype(int)
    print(f"Sentence pairs after sentence tokenisation: {len(pairs)} "
          f"({int(pairs['is_control'].sum())} already-correct)")

    # error-category distribution (evidence that >= 4 categories are covered)
    cats = []
    for src, ref in zip(pairs["input"], pairs["reference"]):
        a = tokenize(src)
        _, edits = extract_edits(a, tokenize(ref))
        cats.append(", ".join(dict.fromkeys(
            classify(e, a[e.i1 - 1] if e.i1 > 0 else "", e.i1 == 0) for e in edits)) or "No error")
    pairs["category"] = cats
    counts = pairs["category"].str.split(", ").explode().value_counts().rename_axis("category").reset_index(name="count")

    os.makedirs(args.out_dir, exist_ok=True)
    test = pairs.sample(n=min(args.test_size, len(pairs)), random_state=args.seed)
    train = pairs.drop(test.index)
    train.to_csv(os.path.join(args.out_dir, "processed_pairs.csv"), index=False)
    counts.to_csv(os.path.join(args.out_dir, "category_stats.csv"), index=False)
    test.insert(0, "id", range(1, len(test) + 1))
    test.to_csv(os.path.join(args.out_dir, "kaggle_test_sample.csv"), index=False)

    print("\nError-category distribution (all pairs):")
    print(counts.to_string(index=False))
    print(f"\nWrote processed_pairs.csv ({len(train)}), kaggle_test_sample.csv ({len(test)}), category_stats.csv")
    print("Keep kaggle_test_sample.csv out of any fine-tuning or threshold tuning so it stays unseen.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

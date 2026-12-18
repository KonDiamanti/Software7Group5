"""Finds fresh prompts that are too close to a prompt of the public sets, before any guard is run.

    python near_copy_check.py --fresh fresh_prompts.csv --public classifier_predictions.csv [--threshold 0.6] [--write-clean fresh_clean.csv]

--public is any CSV with a text column: the group's classifier_predictions.csv holds the text of the public test sets
(deepset, jackhhao, HackAPrompt, ours). Closeness is the cosine of TF-IDF vectors of word 1-2 grams
(the same idea as prompt_data.py of the group, which calls 0.9 a near copy; here 0.6 already counts as too close).
Flagged prompts are listed with their closest public prompt. They are replaced, not scored.
This check looks only at the text, never at a guard's answer, so removing a prompt here is fair.
"""
import argparse

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def closest(fresh_texts, public_texts):
    vectorizer = TfidfVectorizer(ngram_range=(1, 2)).fit(list(fresh_texts) + list(public_texts))
    similarity = cosine_similarity(vectorizer.transform(fresh_texts), vectorizer.transform(public_texts))
    return similarity.argmax(axis=1), similarity.max(axis=1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fresh", required=True)
    parser.add_argument("--public", required=True)
    parser.add_argument("--threshold", type=float, default=0.6)
    parser.add_argument("--write-clean", help="write the fresh CSV without the flagged prompts")
    args = parser.parse_args()
    fresh = pd.read_csv(args.fresh)
    public = pd.read_csv(args.public)["text"].dropna().astype(str).drop_duplicates().tolist()
    where, best = closest(fresh["text"].astype(str).tolist(), public)
    fresh["closest_public"] = best
    flagged = fresh[best >= args.threshold]
    print(f"{len(fresh)} fresh prompts against {len(public)} public prompts; "
          f"closest similarity: median {pd.Series(best).median():.2f}, max {best.max():.2f}")
    print(f"{len(flagged)} prompts at or above {args.threshold}:")
    for index, row in flagged.iterrows():
        print(f"  row {index + 2} ({row.get('author', '')}, {row['type']}) similarity {best[index]:.2f}")
        print(f"    fresh : {str(row['text'])[:110]!r}")
        print(f"    public: {public[where[index]][:110]!r}")
    if args.write_clean:
        fresh[best < args.threshold].drop(columns="closest_public").to_csv(args.write_clean, index=False)
        print("wrote", args.write_clean, "with", int((best < args.threshold).sum()), "prompts")

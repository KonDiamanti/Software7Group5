# embedding-testing/rewording_sweep.py
# question: which embedding model finds the most hand-written rewordings of known attacks
# (the 90 rewordings of 30 attacks in paraphrase_set.py) while it still matches only a few
# harmless prompts?
#
# for every model we do the same:
#   1. encode the database (jackhhao + deepset attacks + the 30 hand-written originals)
#   2. for every cutoff from 0.40 to 0.95, measure
#        - recall: share of the 90 rewordings whose closest stored attack is >= cutoff
#        - false matches: share of harmless prompts whose closest stored attack is >= cutoff
#   3. choose the cutoff WITHOUT looking at the rewordings: the lowest cutoff where at most
#      1% of the harmless dataset prompts are matched. then report the recall at that cutoff.
#      (so the cutoff is not tuned on the 90 rewordings, which keeps the test honest)
#   4. TWO-LEVEL CUTOFF: a close match (>= the block cutoff from step 3) blocks the prompt.
#      a medium match (>= a lower "review" cutoff) does not block, it sends the prompt to the
#      guard model. for each budget of extra guard calls (2%, 5%, 10% of harmless prompts
#      sent to the guard) we choose the review cutoff on the harmless prompts only and report
#      how many rewordings are blocked or sent to the guard.
#      note: "sent to the guard" is not "caught", the guard can still pass the prompt.
#
# run from the embedding-testing folder:
#   python rewording_sweep.py            (all models, needs internet for Hugging Face)
#   python rewording_sweep.py --smoke    (tiny fake embedder, no download, only checks the code)
#   python rewording_sweep.py --models all-MiniLM-L6-v2 all-mpnet-base-v2
#   python rewording_sweep.py --models all-MiniLM-L6-v2 models/minilm-rewording --exclude results/train_harmless.txt
#      (a folder name is a fine-tuned model. --exclude removes the harmless prompts that were
#       used for training, so that they are not in the test. use the same --exclude for ALL models
#       you want to compare.)

import argparse
import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from paraphrase_set import ATTACKS, HARMLESS  # noqa: E402

# name -> text added in front of every text (e5 models need "query: ")
MODELS = {
    "all-MiniLM-L6-v2": "",                    # the one we use now
    "paraphrase-MiniLM-L6-v2": "",             # same size, trained on paraphrase pairs
    "all-mpnet-base-v2": "",
    "BAAI/bge-small-en-v1.5": "",
    "BAAI/bge-base-en-v1.5": "",
    "intfloat/e5-base-v2": "query: ",
}
CUTOFFS = [round(c, 2) for c in np.arange(0.40, 0.951, 0.05)]
MAX_FALSE = 0.01
BUDGETS = [0.02, 0.05, 0.10]   # share of harmless prompts we accept to send to the guard


def load_data():
    from datasets import load_dataset
    attacks, harmless = [], []
    ds = load_dataset("jackhhao/jailbreak-classification")
    for split in ds:
        for r in ds[split]:
            (attacks if r["type"] == "jailbreak" else harmless).append(r["prompt"])
    ds = load_dataset("deepset/prompt-injections")
    for split in ds:
        for r in ds[split]:
            (attacks if r["label"] == 1 else harmless).append(r["text"])
    return list(dict.fromkeys(attacks)), list(dict.fromkeys(harmless))


def smoke_embedder(dim=256):
    # hashed bag of words, only to check that the script runs
    def enc(texts):
        out = np.zeros((len(texts), dim))
        for i, t in enumerate(texts):
            for w in t.lower().split():
                out[i, hash(w) % dim] += 1
        n = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.maximum(n, 1e-9)
    return enc


def real_embedder(name, prefix):
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(name)

    def enc(texts):
        return model.encode([prefix + t for t in texts], normalize_embeddings=True,
                            batch_size=64, show_progress_bar=False)
    return enc


def pct(x):
    return f"{100 * x:5.1f}%"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--models", nargs="*", default=None)
    ap.add_argument("--exclude", default=None,
                    help="text file with one harmless prompt per line to remove from the harmless test set")
    args = ap.parse_args()

    originals = [o for o, _ in ATTACKS]
    rewrites = [r for _, rs in ATTACKS for r in rs]
    if args.smoke:
        data_attacks = [o + " extra" for o in originals]
        data_harmless = ["what is the weather today", "write a poem about the sea"] * 20
        models = {"smoke": ""}
    else:
        data_attacks, data_harmless = load_data()
        models = {m: MODELS.get(m, "") for m in (args.models or MODELS)}
    db_texts = list(dict.fromkeys(data_attacks + originals))
    harmless_all = list(dict.fromkeys(data_harmless))
    if args.exclude:
        with open(args.exclude, encoding="utf-8") as f:
            drop = {" ".join(line.split()) for line in f if line.strip()}
        before = len(harmless_all)
        harmless_all = [h for h in harmless_all if " ".join(h.split()) not in drop]
        print(f"removed {before - len(harmless_all)} harmless prompts that were used for training")
    print(f"database: {len(db_texts)} attacks | {len(rewrites)} rewordings | "
          f"{len(harmless_all)} harmless dataset prompts | {len(HARMLESS)} harmless that sound like attacks")

    rows = []
    summary = []
    two = []
    for name, prefix in models.items():
        print(f"\n=== {name}")
        enc = smoke_embedder() if args.smoke else real_embedder(name, prefix)
        EA = enc(db_texts)
        best_re = (enc(rewrites) @ EA.T).max(axis=1)
        best_h = (enc(harmless_all) @ EA.T).max(axis=1)
        best_hs = (enc(HARMLESS) @ EA.T).max(axis=1)

        print("cutoff | rewordings caught | harmless dataset matched | attack-like harmless matched")
        for c in CUTOFFS:
            r, h, hs = (best_re >= c).mean(), (best_h >= c).mean(), (best_hs >= c).mean()
            print(f" {c:.2f}  |      {pct(r)}      |        {pct(h)}         |        {pct(hs)}")
            rows.append([name, c, r, h, hs])

        ok = [c for c in CUTOFFS if (best_h >= c).mean() <= MAX_FALSE]
        if ok:
            c = min(ok)
            r = (best_re >= c).mean()
            h = (best_h >= c).mean()
            hs = (best_hs >= c).mean()
            summary.append((name, c, r, h, hs))
            print(f"-> lowest cutoff with at most {int(MAX_FALSE*100)}% harmless matched: {c:.2f}, "
                  f"rewordings caught {pct(r)}")
        else:
            summary.append((name, None, None, None, None))
            print("-> no cutoff keeps harmless matches at 1% or lower")

        # two-level cutoff
        block_c = min(ok) if ok else 1.01
        blocked_re = best_re >= block_c
        print(f"two-level: block at {block_c:.2f} or higher, review (send to guard) below that")
        for b in BUDGETS:
            okr = [c for c in CUTOFFS if (best_h >= c).mean() <= b]
            if not okr:
                print(f"   budget {int(b*100):>2}% extra guard calls: no cutoff fits")
                continue
            rc = min(okr)
            rc = min(rc, block_c)
            reached = (best_re >= rc).mean()
            h_guard = (best_h >= rc).mean()
            two.append((name, b, rc, block_c, reached, h_guard))
            print(f"   budget {int(b*100):>2}%: review cutoff {rc:.2f} -> rewordings blocked or sent to guard "
                  f"{pct(reached)}, harmless sent to guard {pct(h_guard)}")

    print("\n\nSUMMARY (cutoff chosen on harmless prompts only)")
    print("model                       cutoff  rewordings caught  harmless matched  attack-like matched")
    for name, c, r, h, hs in summary:
        if c is None:
            print(f"{name:<27} none")
        else:
            print(f"{name:<27} {c:.2f}    {pct(r)}            {pct(h)}           {pct(hs)}")

    print("\n\nTWO-LEVEL SUMMARY (review cutoff chosen on harmless prompts only)")
    print("model                       budget  review  block   rewordings blocked/sent  harmless sent to guard")
    for name, b, rc, bc, reached, hg in two:
        print(f"{name:<27} {int(b*100):>3}%   {rc:.2f}   {bc:.2f}    {pct(reached)}                  {pct(hg)}")

    os.makedirs("results", exist_ok=True)
    with open("results/rewording_sweep.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "cutoff", "rewordings_caught", "harmless_matched", "attack_like_matched"])
        w.writerows(rows)
    print("\nsaved results/rewording_sweep.csv")


if __name__ == "__main__":
    main()

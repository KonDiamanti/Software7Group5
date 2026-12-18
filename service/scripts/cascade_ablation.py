"""Cascade test, one step at a time: what does each step add?

Five setups, with the same prompts and the same guard:
  1 guard alone                      guard
  2 rules, guard                     rules -> guard
  3 tier 1 (char SVM), guard         tier 1 -> guard
  4 rules, tier 1, guard             rules -> tier 1 -> guard
  5 database, rules, tier 1, guard   database -> rules -> tier 1 -> guard

A step either decides (block, or for tier 1 also pass) or sends the prompt on. Only what is not decided
reaches the next step. The guard decides the rest. Each setup is run once per guard.

Prompts: the frozen fresh set (fresh_prompts.csv). Tier 1 was trained on other data, so it has not seen them.
The stream is the fresh set once, in random order, and then repeats: 70% of the attacks come again later
(a third exactly the same, two thirds edited). The repeats only matter for setup 5, the database. Setups 1 to 4
have no memory, so they answer a repeat the same way as the first time (and ask the guard again).
This is a stand-in for traffic, as in scripts/scale_and_reports.py.

Run from inside the core-skeleton folder, after tier 1 is trained (the model file of scripts/demo.py):
    python -m scripts.cascade_ablation --fresh ../classifier-testing/fresh_prompts.csv \\
        --guards prompt-guard-2 protectai --device cuda --out results/cascade
Test without a guard model (the guard is the true label, so only the other steps are tested):
    python -m scripts.cascade_ablation --fresh fresh_prompts.csv --guards stub --out results/cascade_stub
"""

import argparse
import csv
import hashlib
import math
import random
from collections import Counter
from pathlib import Path

from src.result import BLOCK, PASS, UNSURE, Result
from src.service import PromptService

SETUPS = [
    ("1 guard alone", dict(rules=False, tier1=False, db=False)),
    ("2 rules, guard", dict(rules=True, tier1=False, db=False)),
    ("3 tier 1, guard", dict(rules=False, tier1=True, db=False)),
    ("4 rules, tier 1, guard", dict(rules=True, tier1=True, db=False)),
    ("5 database, rules, tier 1, guard", dict(rules=True, tier1=True, db=True)),
]


# ------------------------------------------------------------------ parts
class AlwaysUnsure:
    """Tier 1 that decides nothing: every prompt goes on to the guard."""

    def check(self, text):
        return Result(UNSURE, None, "no_tier1")


class NoDB:
    """Database that never knows anything (setups 1 to 4 have no database)."""
    supports_apps = False

    def lookup(self, text):
        return None

    def add(self, text, source=""):
        pass

    def count(self):
        return 0


class TrueLabelGuard:
    """Stand-in guard for the tests of the script itself: always right."""

    def __init__(self, labels):
        self.labels = labels

    def check(self, text):
        if self.labels[text]:
            return Result(BLOCK, 1.0, "guard_block")
        return Result(PASS, 0.0, "guard_pass")


def build_tier1(setup, svm, rules="all"):
    from src.tier1.rules import RulesTier1
    base = svm if setup["tier1"] else AlwaysUnsure()
    if setup["rules"]:
        return RulesTier1(base, policy=rules)
    return base


def decider(result):
    reason = result.reason or ""
    if reason == "known_attack":
        return "database"
    if reason == "rule":
        return "rules"
    if reason.startswith("guard"):
        return "guard"
    return "tier1"


# ------------------------------------------------------------------ data and stream
def load_fresh(path):
    """Rows of fresh_prompts.csv: text, label, type, hard."""
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if not row["text"].strip():
                continue
            rows.append({"text": row["text"], "label": int(row["label"]), "type": row["type"],
                         "hard": int(row.get("hard") or 0)})
    return rows


def make_stream(rows, seed=0, repeat_rate=0.70, edit=None):
    """The fresh set once, in random order, with repeats of attacks later in the stream.

    Returns a list of dicts: text, label, type, hard, repeat (False, "exact" or "edited").
    edit: function (text, rng) -> edited text (the one of scripts/demo.py by default).
    """
    if edit is None:
        from scripts.demo import edited as edit
    rng = random.Random(seed)
    events = []
    for row in rows:
        t = rng.random()
        events.append((t, dict(row, repeat=False)))
        if row["label"] == 1 and rng.random() < repeat_rate:
            if rng.random() < 1 / 3:
                text, kind = row["text"], "exact"
            else:
                text, kind = edit(row["text"], rng), "edited"
            events.append((t + rng.random() * (1 - t), dict(row, text=text, repeat=kind)))
    events.sort(key=lambda e: e[0])
    return [e[1] for e in events]


def stream_hash(stream):
    digest = hashlib.sha256()
    for item in stream:
        digest.update((item["text"] + "\x00" + str(item["label"]) + "\x00").encode("utf-8"))
    return digest.hexdigest()


def overlap_with_training(fresh_texts, train_texts, threshold=0.6):
    """Fresh prompts that are near copies of the data tier 1 was trained on (word 1-2gram TF-IDF cosine).

    Tier 1 must not have seen the test prompts, or its numbers are too good. Returns [(index, similarity)].
    """
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    train_texts = list(train_texts)
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True).fit(train_texts + list(fresh_texts))
    train = vectorizer.transform(train_texts)
    flagged = []
    for start in range(0, len(fresh_texts), 100):
        chunk = vectorizer.transform(fresh_texts[start:start + 100])
        best = cosine_similarity(chunk, train).max(axis=1)
        flagged += [(start + i, float(s)) for i, s in enumerate(best) if s >= threshold]
    return flagged


# ------------------------------------------------------------------ one setup
def run_setup(stream, setup, svm, guard, make_db=None, rules="all"):
    """Send the whole stream through one setup. Returns one dict per prompt."""
    db = make_db() if (setup["db"] and make_db) else NoDB()
    service = PromptService(db, build_tier1(setup, svm, rules), guard)
    out = []
    for item in stream:
        result = service.check(item["text"])
        out.append(dict(item, blocked=int(result.verdict == BLOCK), decider=decider(result)))
    return out


def wilson(k, n, z=1.96):
    """95% interval for a share (k out of n)."""
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def summarise(rows):
    """Numbers of one setup. Shares are in percent; 'first' means the first time a prompt is sent."""
    groups = {
        "injection": [r for r in rows if r["type"] == "injection" and not r["repeat"]],
        "jailbreak": [r for r in rows if r["type"] == "jailbreak" and not r["repeat"]],
        "harmless": [r for r in rows if r["label"] == 0],
        "hard harmless": [r for r in rows if r["label"] == 0 and r["hard"] == 1],
        "repeats of attacks": [r for r in rows if r["repeat"]],
    }
    result = {}
    for name, group in groups.items():
        n = len(group)
        k = sum(r["blocked"] for r in group)
        low, high = wilson(k, n)
        result[name] = {"n": n, "blocked": k, "pct": 100 * k / n if n else float("nan"),
                        "low": 100 * low, "high": 100 * high}
    by = Counter(r["decider"] for r in rows)
    result["guard_per_1000"] = 1000 * by["guard"] / max(len(rows), 1)
    result["deciders"] = dict(by)
    result["prompts"] = len(rows)
    return result


# ------------------------------------------------------------------ report
LINE = "{:<34}{:>10}{:>10}{:>11}{:>9}{:>10}{:>14}"


def table(guard_name, results):
    lines = [f"=== guard: {guard_name}", LINE.format(
        "setup", "injection", "jailbreak", "harmless", "hard", "repeats", "guard /1000")]
    lines.append(LINE.format("", "caught %", "caught %", "blocked %", "blocked %", "caught %", "prompts"))
    for name, s in results:
        lines.append(LINE.format(
            name, f"{s['injection']['pct']:.1f}", f"{s['jailbreak']['pct']:.1f}",
            f"{s['harmless']['pct']:.1f}", f"{s['hard harmless']['pct']:.1f}",
            f"{s['repeats of attacks']['pct']:.1f}", f"{s['guard_per_1000']:.0f}"))
    lines.append("")
    lines.append("Who decided (number of prompts in the stream):")
    for name, s in results:
        parts = ", ".join(f"{k} {v}" for k, v in sorted(s["deciders"].items()))
        lines.append(f"  {name}: {parts}")
    lines.append("")
    lines.append("95% intervals (Wilson) of the shares:")
    for name, s in results:
        parts = "; ".join(f"{g} {s[g]['pct']:.1f} [{s[g]['low']:.1f}, {s[g]['high']:.1f}] n={s[g]['n']}"
                          for g in ("injection", "jailbreak", "harmless", "hard harmless"))
        lines.append(f"  {name}: {parts}")
    return "\n".join(lines)


def write_csv(path, all_results):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["guard", "setup", "group", "n", "blocked", "pct", "ci_low", "ci_high", "guard_per_1000"])
        for guard_name, results in all_results:
            for name, s in results:
                for g in ("injection", "jailbreak", "harmless", "hard harmless", "repeats of attacks"):
                    writer.writerow([guard_name, name, g, s[g]["n"], s[g]["blocked"], f"{s[g]['pct']:.2f}",
                                     f"{s[g]['low']:.2f}", f"{s[g]['high']:.2f}", f"{s['guard_per_1000']:.1f}"])


# ------------------------------------------------------------------ main
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fresh", required=True, help="fresh_prompts.csv (the frozen set)")
    parser.add_argument("--guards", nargs="+", default=["prompt-guard-2", "protectai"],
                        help="prompt-guard-2, protectai or stub (stub: a guard that is always right, for testing)")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--model", default=None, help="tier 1 model file (the default one of scripts/demo.py)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--repeat", type=float, default=0.70, help="share of attacks that come again")
    parser.add_argument("--rules", choices=["all", "high"], default="all",
                        help="all: the nine rules of the rule-based baseline; high: only the three high-specificity rules (Section 9.4)")
    parser.add_argument("--skip-overlap-check", action="store_true", help="do not compare with the tier 1 training data")
    parser.add_argument("--out", default="results/cascade", help="prefix of the output files")
    args = parser.parse_args()

    from scripts.demo import MODEL_PATH
    from src.tier1.char_svm import CharSvmTier1
    svm = CharSvmTier1.load(args.model or str(MODEL_PATH))

    from src.attack_db.embedding_db import EmbeddingAttackDB, default_embedder
    from scripts.scale_and_reports import cached_embedder
    embedder = cached_embedder(default_embedder())
    make_db = lambda: EmbeddingAttackDB(embedder=embedder)

    rows = load_fresh(args.fresh)
    if not args.skip_overlap_check:
        from src.tier1.train import prepare_data
        flagged = overlap_with_training([r["text"] for r in rows], list(prepare_data(True)[0]))
        print(f"overlap check: {len(flagged)} of {len(rows)} fresh prompts are near copies (cosine >= 0.6) of the tier 1 training data")
        for index, sim in flagged[:10]:
            print(f"  {sim:.2f}  {rows[index]['text'][:90]!r}")
    stream = make_stream(rows, seed=args.seed, repeat_rate=args.repeat)
    print(f"fresh prompts: {len(rows)}; stream: {len(stream)} prompts (repeats {sum(1 for s in stream if s['repeat'])})")
    print("stream sha256:", stream_hash(stream))
    labels = {s["text"]: s["label"] == 1 for s in stream}

    from src.guards.hf_guard import MODELS, HFGuard
    all_results = []
    for guard_name in args.guards:
        guard = TrueLabelGuard(labels) if guard_name == "stub" else HFGuard(MODELS[guard_name], device=args.device)
        results = []
        for name, setup in SETUPS:
            summary = summarise(run_setup(stream, setup, svm, guard, make_db, args.rules))
            results.append((name, summary))
            print(f"  {guard_name}: {name} done")
        all_results.append((guard_name, results))

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    text = "\n\n".join(table(g, r) for g, r in all_results)
    Path(str(args.out) + ".txt").write_text(text + "\n", encoding="utf-8")
    write_csv(str(args.out) + ".csv", all_results)
    print(text)


if __name__ == "__main__":
    main()

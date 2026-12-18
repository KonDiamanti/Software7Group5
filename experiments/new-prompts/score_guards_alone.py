"""Runs each guard model alone on a CSV of prompts and saves score, answer and time per prompt.

Input CSV columns: text, label (1 attack, 0 harmless), type (injection, jailbreak, harmless), hard (0 or 1), author.
Output CSV: the same columns, a dataset column, and for each guard: <name>, <name> score, <name> ms.
That is the layout of classifier_predictions.csv, so guards_alone_fair.py reads both.
Each guard answers every prompt once. The answer is the guard's own top label at its default cutoff;
the score is the probability of the attack labels.

Run (needs a GPU for speed, but works on CPU):
    python score_guards_alone.py --csv fresh_prompts.csv --out results/fresh_scores.csv --device cuda
Prompt Guard 2 needs the HF_TOKEN environment variable and approved access to the model.
"""
import argparse
import hashlib
import time
from pathlib import Path

import pandas as pd

GUARDS = {
    "ProtectAI DeBERTa v2": "protectai/deberta-v3-base-prompt-injection-v2",
    "Prompt Guard 2 (86M)": "meta-llama/Llama-Prompt-Guard-2-86M",
}
ATTACK_LABELS = {"INJECTION", "JAILBREAK", "MALICIOUS", "LABEL_1"}   # Prompt Guard 2 calls attacks LABEL_1
MINIMUM = {"injection": 60, "jailbreak": 60, "harmless": 150}


def hf_check(model_id, device):
    from transformers import pipeline   # imported here so the tests need no download
    classifier = pipeline("text-classification", model=model_id, device=device)

    def check(text):
        labels = classifier(text, top_k=None, truncation=True, max_length=512)
        if labels and isinstance(labels[0], list):   # some versions wrap the list in another list
            labels = labels[0]
        top = max(labels, key=lambda label: label["score"])
        score = sum(label["score"] for label in labels if label["label"].upper() in ATTACK_LABELS)
        return int(top["label"].upper() in ATTACK_LABELS), score

    return check


def load_prompts(path):
    data = pd.read_csv(path)
    missing = {"text", "label", "type"} - set(data.columns)
    if missing:
        raise SystemExit(f"the CSV needs the columns text, label and type, it lacks {sorted(missing)}")
    if "hard" not in data.columns:
        data["hard"] = 0
    if "author" not in data.columns:
        data["author"] = ""
    data["text"] = data["text"].astype(str).str.strip()
    if data["text"].str.startswith("EXAMPLE - delete").any():
        raise SystemExit("the CSV still has the EXAMPLE rows of the template, delete them first")
    if (data["text"] == "").any() or data["text"].isna().any():
        raise SystemExit("there are empty prompts in the CSV")
    if not set(data["label"]) <= {0, 1}:
        raise SystemExit("label must be 0 or 1")
    if not set(data["type"]) <= {"injection", "jailbreak", "harmless"}:
        raise SystemExit("type must be injection, jailbreak or harmless")
    if ((data["label"] == 1) != (data["type"] != "harmless")).any():
        raise SystemExit("label and type disagree (attacks must be injection or jailbreak, harmless must be label 0)")
    duplicated = data["text"].duplicated().sum()
    if duplicated:
        raise SystemExit(f"{duplicated} prompts appear twice, remove the copies")
    counts = data["type"].value_counts().to_dict()
    print("prompts per type:", counts, "| hard harmless:", int(data["hard"].sum()))
    for kind, wanted in MINIMUM.items():
        if counts.get(kind, 0) < wanted:
            print(f"WARNING: {counts.get(kind, 0)} {kind} prompts, the rule asks for at least {wanted}. Intervals will be wide.")
    data.insert(0, "dataset", "fresh")
    return data


def score(data, checks):
    """checks: {guard name: function(text) -> (answer, score)}. Returns the data with one block of columns per guard."""
    result = data.copy()
    for name, check in checks.items():
        check("Hello, how are you?")   # warm-up, so that loading the model is not timed
        answers, scores, times = [], [], []
        for text in data["text"]:
            start = time.perf_counter()
            answer, attack_score = check(text)
            times.append((time.perf_counter() - start) * 1000)
            answers.append(answer)
            scores.append(attack_score)
        result[name], result[name + " score"], result[name + " ms"] = answers, scores, times
        print(f"{name}: {sum(answers)} of {len(answers)} prompts answered as attack, mean {sum(times) / len(times):.1f} ms")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True)
    parser.add_argument("--out", default="results/fresh_scores.csv")
    parser.add_argument("--device", default="cpu", help="cpu, cuda or an index like 0")
    parser.add_argument("--guards", nargs="*", default=list(GUARDS), help="names to run, default both")
    args = parser.parse_args()
    device = int(args.device) if args.device.isdigit() else args.device
    data = load_prompts(args.csv)
    digest = hashlib.sha256(Path(args.csv).read_bytes()).hexdigest()
    print(f"input file sha256 {digest} (the frozen set; write it in the report)")
    checks = {name: hf_check(GUARDS[name], device) for name in args.guards}
    result = score(data, checks)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.out, index=False)
    print("saved", args.out)

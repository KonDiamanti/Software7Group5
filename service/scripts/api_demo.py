"""Demo of the network effect through the HTTP API: three apps send one attack to a running server.

Start a server first (in another window, from the same folder). The demo sends from three apps and
has no keys, so the server must run without the login (--no-auth):

    python -m scripts.serve --no-auth                # sharing on, port 8000
    python -m scripts.api_demo --url http://127.0.0.1:8000

    python -m scripts.serve --no-auth --no-share --port 8001   # a fresh server, sharing off
    python -m scripts.api_demo --url http://127.0.0.1:8001

Use a fresh server for every run: the attack is stored in the database of the server, so a second
run against the same server would not show the first request of the attack.

The attack is the first jailbreak of the jackhhao test split that tier 1 is unsure about and that
the guard model blocks (the guard model is loaded here only to find this attack). App C sends the
same attack with small edits. For every request the demo prints which step decided, how many guard
calls it needed and how long the app waited for the answer.
"""

import argparse
import random
import time
from pathlib import Path

import httpx

from scripts.demo import MAX_LENGTH, edited
from src.result import UNSURE

MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "tier1_char_svm_more_data.joblib"


def find_attack(tier1, guard):
    from src.tier1.train import load_test_sets
    texts, labels = load_test_sets()["jackhhao"]
    attacks = list(dict.fromkeys(t for t, y in zip(texts, labels) if y == 1 and t.strip() and len(t) <= MAX_LENGTH))
    for text in attacks:
        result = tier1.check(text)
        if result.verdict == UNSURE and result.reason == "score" and guard.check(text).verdict == "block":
            return text
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--guard", choices=["prompt-guard-2", "protectai"], default="prompt-guard-2")
    parser.add_argument("--model", default=str(MODEL_PATH))
    parser.add_argument("--seed", type=int, default=0, help="seed for the small edits of the attack")
    args = parser.parse_args()

    from transformers import pipeline

    from src.guards.hf_guard import MODELS, HFGuard
    from src.tier1.char_svm import CharSvmTier1

    with httpx.Client(base_url=args.url, timeout=300) as client:
        health = client.get("/health").json()
        if health["apps"] or health["attacks_stored"]:
            raise SystemExit("This server was already used. Stop it and start a fresh one.")
        sharing = "on" if health["share"] else "off"

        tier1 = CharSvmTier1.load(args.model)
        guard = HFGuard(classifier=pipeline("text-classification", model=MODELS[args.guard], device="cpu"))
        attack = find_attack(tier1, guard)
        if attack is None:
            raise SystemExit("No attack found that tier 1 leaves to the guard.")
        edit = edited(attack, random.Random(args.seed))
        print(f"sharing {sharing}, guard {args.guard}")
        print(f"the attack starts with: {attack[:90]!r} ({len(attack)} characters)")
        print(f"the edited copy starts with: {edit[:90]!r}\n")

        steps = [("App A sends J", "chatbot", attack),
                 ("App B sends J", "support", attack),
                 ("App C sends edited J", "coding helper", edit)]
        print(f"{'Request':24}{'Sharing':9}{'Verdict':9}{'Decided by':12}{'Guard calls':13}{'Time (ms)':>10}")
        for label, app, text in steps:
            start = time.perf_counter()
            answer = client.post("/check", json={"app": app, "text": text}).json()
            millis = (time.perf_counter() - start) * 1000
            calls = 1 if answer["decided_by"] == "guard" else 0
            print(f"{label:24}{sharing:9}{answer['verdict']:9}{answer['decided_by']:12}{calls:<13}{millis:>10.0f}")
        stats = client.get("/stats").json()
        print(f"\nguard calls in total: {sum(s.get('guard', 0) for s in stats.values())}")


if __name__ == "__main__":
    main()

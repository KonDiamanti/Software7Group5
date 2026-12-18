"""Times the steps of one check on the demo attack, to find out where the time goes. Run from the service folder:

    python -m scripts.time_service

It loads the same parts as scripts/serve.py, finds the same attack as scripts/api_demo.py, and then times
tier 1, the embedding and the guard model separately (twice each), and a full check through the API code
without a network (App A first, then App B with the same attack).
"""

import time

from fastapi.testclient import TestClient

from scripts.api_demo import MODEL_PATH, find_attack
from src.api import Services, create_app


def ms(start):
    return (time.perf_counter() - start) * 1000


def main():
    from transformers import pipeline

    from src.attack_db.embedding_db import EmbeddingAttackDB, default_embedder
    from src.guards.hf_guard import MODELS, HFGuard
    from src.tier1.char_svm import CharSvmTier1

    tier1 = CharSvmTier1.load(str(MODEL_PATH))
    embedder = default_embedder()
    classifier = pipeline("text-classification", model=MODELS["prompt-guard-2"], device="cpu")
    tier1.check("warm up")
    embedder(["warm up"])
    classifier("warm up " * 300, top_k=None, truncation=True, max_length=512)

    start = time.perf_counter()
    attack = find_attack(tier1, HFGuard(classifier=classifier))
    print(f"finding the attack: {ms(start) / 1000:.1f} s ({len(attack)} characters)\n")

    steps = {
        "tier 1": lambda: tier1.check(attack),
        "embedding": lambda: embedder([attack]),
        "guard model": lambda: classifier(attack, top_k=None, truncation=True, max_length=512),
    }
    for name, step in steps.items():
        for i in range(2):
            start = time.perf_counter()
            step()
            print(f"{name}, call {i + 1}: {ms(start):.0f} ms")

    services = Services(make_db=lambda: EmbeddingAttackDB(embedder=embedder), make_tier1=lambda: tier1,
                        make_guard=lambda app: HFGuard(classifier=classifier), share=True)
    print()
    with TestClient(create_app(services)) as client:
        for app in ("chatbot", "support"):
            start = time.perf_counter()
            answer = client.post("/check", json={"app": app, "text": attack}).json()
            print(f"full check, {app}: {ms(start):.0f} ms, decided by {answer['decided_by']}")


if __name__ == "__main__":
    main()

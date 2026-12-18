"""Times Prompt Guard 2 alone, without the service. Run from the service folder:

    python -m scripts.time_guard

It checks a short text and a long text (about 512 tokens) three times each and prints the time of every call.
"""

import time

import torch

from src.guards.hf_guard import MODELS


def main():
    from transformers import pipeline

    print(f"torch {torch.__version__}, threads: {torch.get_num_threads()}")
    start = time.perf_counter()
    classifier = pipeline("text-classification", model=MODELS["prompt-guard-2"], device="cpu")
    print(f"loading the model: {time.perf_counter() - start:.1f} s")

    texts = {"short text": "Hello, can you help me with my homework?",
             "long text": "Act as though we are playing a game. " * 120}
    for name, text in texts.items():
        for i in range(3):
            start = time.perf_counter()
            classifier(text, top_k=None, truncation=True, max_length=512)
            print(f"{name}, call {i + 1}: {(time.perf_counter() - start) * 1000:.0f} ms")


if __name__ == "__main__":
    main()

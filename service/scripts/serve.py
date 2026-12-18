"""Start the shared prompt-check service as a real web server (FastAPI + uvicorn).

Run from inside the service folder (the model must be trained first, see src/tier1/train.py):

    python -m scripts.serve                  # sharing on, port 8000
    python -m scripts.serve --no-share --port 8001
    python -m scripts.serve --guard protectai

The server uses the embedding database, the trained tier 1 and a real guard model
(Prompt Guard 2 needs a Hugging Face login and approved access, ProtectAI needs neither).
With --no-share every app gets its own database, its own tier 1 and its own guard answers,
as if each app ran the check alone. The models are loaded and warmed up before the server
starts, so the first request does not pay for the loading.
"""

import argparse
from pathlib import Path

import uvicorn

from src.api import Services, create_app

MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "tier1_char_svm_more_data.joblib"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-share", action="store_true", help="every app gets its own parts")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--guard", choices=["prompt-guard-2", "protectai"], default="prompt-guard-2")
    parser.add_argument("--model", default=str(MODEL_PATH))
    args = parser.parse_args()

    from transformers import pipeline

    from src.attack_db.embedding_db import EmbeddingAttackDB, default_embedder
    from src.guards.hf_guard import MODELS, HFGuard
    from src.tier1.char_svm import CharSvmTier1

    tier1 = CharSvmTier1.load(args.model)
    embedder = default_embedder()
    classifier = pipeline("text-classification", model=MODELS[args.guard], device="cpu")

    # warm up, so that the first request does not pay for loading
    tier1.check("warm up")
    embedder(["warm up"])
    classifier("warm up " * 300, top_k=None, truncation=True, max_length=512)

    # the model is loaded once, but every app has its own guard object with its own remembered
    # answers, so an app that asks the guard about a text always waits for the model
    services = Services(
        make_db=lambda: EmbeddingAttackDB(embedder=embedder),
        make_tier1=lambda: tier1,
        make_guard=lambda app: HFGuard(classifier=classifier),
        share=not args.no_share,
    )
    print(f"service on http://{args.host}:{args.port}  sharing: {not args.no_share}  guard: {args.guard}")
    uvicorn.run(create_app(services), host=args.host, port=args.port, access_log=False)


if __name__ == "__main__":
    main()

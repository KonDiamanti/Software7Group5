"""Start the shared prompt-check service as a real web server (FastAPI + uvicorn).

Run from inside the service folder (the model must be trained first, see src/tier1/train.py):

    python -m scripts.serve                  # sharing on, port 8000
    python -m scripts.serve --no-share --port 8001
    python -m scripts.serve --guard protectai
    python -m scripts.serve --no-quarantine  # a reported attack counts for all apps at once
    python -m scripts.serve --no-rules       # without the three blocking rules in front of tier 1
    python -m scripts.serve --db attacks.db  # keep the shared database in a file, so it survives a restart
    python -m scripts.serve --no-auth        # no login: for tests on your own machine only

Login: every call except /health needs an API key in the header X-API-Key, one key per application.
Make keys with scripts/manage_keys.py (they are kept, as hashes, in --keys FILE, default keys.json).
An application can only use its own name, and may call at most --rate-limit times a minute (default 60,
0 means no limit). Without keys nobody gets in. --no-auth switches the login off and prints a warning.

The server uses the embedding database, the three blocking rules and the trained tier 1 in front of a real guard model
(Prompt Guard 2 needs a Hugging Face login and approved access, ProtectAI needs neither).
With --no-share every app gets its own database, its own tier 1 and its own guard answers,
as if each app ran the check alone. The models are loaded and warmed up before the server
starts, so the first request does not pay for the loading.
A reported attack counts for the other apps only after a second app reported it (the quarantine);
--no-quarantine switches that off. Prompts longer than 512 tokens go to the guard in overlapping windows.
By default the database lives in memory and is empty after a restart; --db keeps it in a file
(only with sharing on, because without sharing every app needs its own database).
"""

import argparse
from pathlib import Path

import uvicorn

from src.api import Services, create_app
from src.auth import Auth, KeyStore, RateLimiter
from src.guards.hf_guard import MODELS, HFGuard

MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "tier1_char_svm_more_data.joblib"


def build_services(tier1, embedder, classifier, share=True, quarantine=True, rules=True, db_path=":memory:"):
    """The parts of the running service. The models are loaded once and used by every app, but every app has
    its own guard object with its own remembered answers, so an app that asks the guard about a text always
    waits for the model."""
    from src.attack_db.embedding_db import EmbeddingAttackDB
    from src.tier1.rules import RulesTier1

    return Services(
        make_db=lambda: EmbeddingAttackDB(path=db_path, embedder=embedder, quarantine=quarantine),
        make_tier1=(lambda: RulesTier1(tier1, policy="high", clean=True)) if rules else (lambda: tier1),
        make_guard=lambda app: HFGuard(classifier=classifier),
        share=share,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-share", action="store_true", help="every app gets its own parts")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--guard", choices=["prompt-guard-2", "protectai"], default="prompt-guard-2")
    parser.add_argument("--model", default=str(MODEL_PATH))
    parser.add_argument("--quarantine", action="store_true",
                        help="a reported attack counts for the other apps only after 2 apps reported it (the default)")
    parser.add_argument("--no-quarantine", action="store_true",
                        help="a reported attack counts for all apps at once")
    parser.add_argument("--no-rules", action="store_true", help="do not use the three blocking rules in front of tier 1")
    parser.add_argument("--db", default=None, help="file for the shared database (default: memory, lost at a restart)")
    parser.add_argument("--keys", default="keys.json", help="file with the API keys (default keys.json)")
    parser.add_argument("--no-auth", action="store_true", help="no login: anybody who can reach the server can use it")
    parser.add_argument("--rate-limit", type=int, default=60,
                        help="calls per minute for each application (default 60, 0 = no limit)")
    args = parser.parse_args()
    if args.quarantine and args.no_quarantine:
        parser.error("--quarantine and --no-quarantine cannot be used together")
    quarantine = not args.no_quarantine

    from transformers import pipeline

    from src.attack_db.embedding_db import default_embedder
    from src.tier1.char_svm import CharSvmTier1

    tier1 = CharSvmTier1.load(args.model)
    embedder = default_embedder()
    classifier = pipeline("text-classification", model=MODELS[args.guard], device="cpu")

    # warm up, so that the first request does not pay for loading
    tier1.check("warm up")
    embedder(["warm up"])
    classifier("warm up " * 300, top_k=None, truncation=True, max_length=512)

    if args.db and args.no_share:
        print("--db is ignored with --no-share: every app gets its own database in memory")
    db_path = args.db if (args.db and not args.no_share) else ":memory:"
    services = build_services(tier1, embedder, classifier, share=not args.no_share, quarantine=quarantine,
                              rules=not args.no_rules, db_path=db_path)
    if args.no_auth:
        auth, login = None, "OFF"
    else:
        auth = Auth(KeyStore(args.keys), RateLimiter(limit=args.rate_limit))
        login = f"on ({args.keys}, {auth.keys.count()} keys, {args.rate_limit or 'no'} calls/min per app)"
    print(f"service on http://{args.host}:{args.port}  sharing: {not args.no_share}  quarantine: {quarantine}  "
          f"rules: {not args.no_rules}  database: {db_path}  guard: {args.guard}  login: {login}")
    if auth is None:
        print("WARNING: login is off. Anybody who can reach this server can send prompts and reports. "
              "Do not expose it to the internet like this.")
    elif auth.keys.count() == 0:
        print(f"No keys yet, so every call is refused. Make one with: python -m scripts.manage_keys create APP "
              f"--keys {args.keys}")
    uvicorn.run(create_app(services, auth=auth), host=args.host, port=args.port, access_log=False)


if __name__ == "__main__":
    main()

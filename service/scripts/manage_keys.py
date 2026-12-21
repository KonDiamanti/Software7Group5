"""Make, list, replace and delete the API keys of the applications.

    python -m scripts.manage_keys create chatbot     # prints the key once, give it to the chatbot team
    python -m scripts.manage_keys list               # which applications have a key, and since when
    python -m scripts.manage_keys rotate chatbot     # a new key for chatbot, the old one stops working
    python -m scripts.manage_keys delete chatbot     # chatbot is locked out

Option: --keys FILE (default keys.json, the file that scripts/serve.py --keys uses).

The file keeps only a hash of every key, so the key cannot be read from it later: it is shown once,
when it is made. A running server notices a change of the file on its next request. Keep the file
out of git (it is in .gitignore) and give each application only its own key.
"""

import argparse
import sys
import time

from src.auth import KeyStore


def build_parser():
    parser = argparse.ArgumentParser(description="Manage the API keys of the applications.")
    parser.add_argument("--keys", default="keys.json", help="keys file (default keys.json)")
    sub = parser.add_subparsers(dest="command", required=True)
    for name, text in (("create", "make the first key of an application"),
                       ("rotate", "replace the key of an application"),
                       ("delete", "remove the key of an application")):
        sub.add_parser(name, help=text).add_argument("app")
    sub.add_parser("list", help="show the applications that have a key")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    store = KeyStore(args.keys)
    try:
        if args.command in ("create", "rotate"):
            key = store.create(args.app, rotate=args.command == "rotate")
            print(f"Key for {args.app}:\n\n  {key}\n")
            print("Copy it now, it cannot be shown again. The application sends it in the header X-API-Key.")
            if args.command == "rotate":
                print("The old key of this application no longer works.")
        elif args.command == "delete":
            store.delete(args.app)
            print(f"Deleted the key of {args.app}. It no longer works.")
        else:
            apps = store.apps()
            if not apps:
                print(f"No keys in {args.keys}.")
            for app, created in sorted(apps.items()):
                when = time.strftime("%Y-%m-%d %H:%M", time.localtime(created)) if created else "-"
                print(f"{app:30} made {when}")
    except ValueError as error:
        print(f"Error: {error}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Maintainer tool for the shared attack database: look at it, fill it, remove entries.

The database keeps the hash and the embedding of every attack, not the text, so the
list shows the start of the hash, where the entry came from and when it was added.

    python -m scripts.manage_database list                       # newest first, add --limit N
    python -m scripts.manage_database count
    python -m scripts.manage_database stats                      # per source and per status
    python -m scripts.manage_database add --file prompts.txt     # one attack per line, source "seed"
    python -m scripts.manage_database revoke 3fa9c1              # remove one entry (start of its hash)
    python -m scripts.manage_database revoke-source feedback:chatbot
    python -m scripts.manage_database rollback --last 2h         # remove what was added in the last 2 hours
    python -m scripts.manage_database rollback --since "2026-12-20 01:00"

Options: --db FILE (default attacks.db, the file that scripts/serve.py --db uses),
--yes (do not ask before removing).

A running server notices the change on its next request, so it does not have to be
restarted. (A server that keeps its database in memory, without --db, has no file to change.)
"""

import argparse
import os
import sys
import time
from collections import Counter

from src.attack_db.embedding_db import EmbeddingAttackDB

UNITS = {"m": 60, "h": 3600, "d": 86400}


def parse_last(text):
    # "30m", "2h", "1d" -> seconds
    if len(text) < 2 or text[-1] not in UNITS or not text[:-1].isdigit():
        raise ValueError("--last must look like 30m, 2h or 1d")
    return int(text[:-1]) * UNITS[text[-1]]


def parse_since(text):
    # "2026-12-20 01:00" (local time) -> epoch seconds
    for form in ("%Y-%m-%d %H:%M", "%Y-%m-%d"):
        try:
            return time.mktime(time.strptime(text, form))
        except ValueError:
            pass
    raise ValueError('--since must look like "2026-12-20 01:00" or "2026-12-20"')


def when(epoch):
    return "-" if epoch is None else time.strftime("%Y-%m-%d %H:%M", time.localtime(epoch))


def table(headers, rows):
    widths = [max(len(str(x)) for x in col) for col in zip(headers, *rows)]
    for row in [headers, ["-" * w for w in widths]] + rows:
        print("  ".join(str(x).ljust(w) for x, w in zip(row, widths)))


def confirm(question, yes):
    if yes:
        return True
    return input(f"{question} Type yes to continue: ").strip().lower() == "yes"


def build_parser():
    parser = argparse.ArgumentParser(description="Maintainer tool for the shared attack database.")
    parser.add_argument("--db", default="attacks.db", help="database file (default attacks.db)")
    parser.add_argument("--yes", action="store_true", help="do not ask before removing")
    sub = parser.add_subparsers(dest="command", required=True)
    listing = sub.add_parser("list", help="show the stored attacks, newest first")
    listing.add_argument("--limit", type=int, default=20)
    sub.add_parser("count", help="number of stored attacks")
    sub.add_parser("stats", help="entries per source and per status")
    add = sub.add_parser("add", help="fill the database from a text file, one attack per line")
    add.add_argument("--file", required=True)
    add.add_argument("--source", default="seed")
    revoke = sub.add_parser("revoke", help="remove one entry")
    revoke.add_argument("hash", help="the start of its hash (at least 6 characters)")
    revoke_source = sub.add_parser("revoke-source", help="remove every entry with this exact source")
    revoke_source.add_argument("source", help='for example "feedback:chatbot" or "seed"')
    rollback = sub.add_parser("rollback", help="remove what was added after a moment")
    when_group = rollback.add_mutually_exclusive_group(required=True)
    when_group.add_argument("--last", help="for example 30m, 2h or 1d")
    when_group.add_argument("--since", help='for example "2026-12-20 01:00"')
    return parser


def main(argv=None, embedder=None, model_name="all-MiniLM-L6-v2"):
    args = build_parser().parse_args(argv)
    if args.command != "add" and not os.path.exists(args.db):
        print(f"No database file {args.db}. Start the server with --db {args.db} first.")
        return 1
    db = EmbeddingAttackDB(args.db, embedder=embedder, model_name=model_name, quarantine=True)
    try:
        return run(db, args)
    except ValueError as error:
        print(f"Error: {error}")
        return 1
    finally:
        db.con.close()


def run(db, args):
    if args.command == "count":
        print(db.count())
    elif args.command == "list":
        entries = db.entries()[:args.limit]
        table(["hash", "source", "added", "status"],
              [[e["hash"][:12], e["source"] or "-", when(e["added"]), e["status"]] for e in entries])
        print(f"\nShowing {len(entries)} of {db.count()} entries.")
    elif args.command == "stats":
        entries = db.entries()
        print(f"{len(entries)} entries")
        for source, number in Counter(e["source"] or "-" for e in entries).most_common():
            print(f"  source {source}: {number}")
        for status, number in Counter(e["status"] for e in entries).most_common():
            print(f"  status {status}: {number}")
    elif args.command == "add":
        with open(args.file, encoding="utf-8") as handle:
            lines = [line.strip() for line in handle if line.strip()]
        before = db.count()
        for line in lines:
            db.add(line, source=args.source)
        db.touch()
        print(f"Read {len(lines)} lines, {db.count() - before} new entries stored (the rest were already there).")
        print("A running server uses them from its next request.")
    elif args.command == "revoke":
        found = [e for e in db.entries() if e["hash"].startswith(args.hash.lower())]
        if len(args.hash) >= 6 and len(found) == 1:
            e = found[0]
            print(f"Entry {e['hash'][:12]}  source {e['source'] or '-'}  added {when(e['added'])}")
            if not confirm("Remove this entry?", args.yes):
                print("Nothing removed.")
                return 0
        print(f"Removed {db.revoke(args.hash)} entry. A running server uses the change from its next request.")
    elif args.command == "revoke-source":
        number = sum(1 for e in db.entries() if e["source"] == args.source)
        if number == 0:
            print(f"No entries with source {args.source}.")
            return 0
        if not confirm(f"Remove {number} entries with source {args.source}?", args.yes):
            print("Nothing removed.")
            return 0
        print(f"Removed {db.revoke_source(args.source)} entries. A running server uses the change from its next request.")
    elif args.command == "rollback":
        since = time.time() - parse_last(args.last) if args.last else parse_since(args.since)
        number = sum(1 for e in db.entries() if e["added"] is not None and e["added"] >= since)
        if number == 0:
            print(f"Nothing was added since {when(since)}.")
            return 0
        if not confirm(f"Remove the {number} entries added since {when(since)}?", args.yes):
            print("Nothing removed.")
            return 0
        print(f"Removed {db.rollback(since)} entries. A running server uses the change from its next request.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

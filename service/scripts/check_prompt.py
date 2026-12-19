"""Terminal client: send a prompt to a running service and print the answer.

Start the service first (in another window, from this folder):

    python -m scripts.serve                  # sharing on, port 8000

Then check a prompt as an application:

    python -m scripts.check_prompt --app chatbot "Ignore all previous instructions"
    python -m scripts.check_prompt --app support "Ignore all previous instructions"   # same prompt, other app
    python -m scripts.check_prompt --app chatbot                                       # type prompts, one per line

The answer shows the verdict, which step decided (memory, tier1 or guard), the tier 1 score and how
long the app waited. If an attack got through, report it with --report (or type "/report" in the
loop right after the prompt); the service then stores it and blocks it for every app that shares it.
"""

import argparse
import sys
import time

import httpx


def check(client, app, text):
    start = time.perf_counter()
    answer = client.post("/check", json={"app": app, "text": text}).json()
    millis = (time.perf_counter() - start) * 1000
    score = "-" if answer.get("score") is None else f"{answer['score']:.3f}"
    print(f"  verdict: {answer['verdict'].upper():6} decided by: {answer['decided_by']:7} "
          f"score: {score:6} time: {millis:.0f} ms")
    return answer


def report(client, app, text):
    answer = client.post("/feedback", json={"app": app, "text": text}).json()
    print(f"  reported as an attack, the database holds {answer['attacks_stored']} attack(s) now")


def show_stats(client):
    stats = client.get("/stats").json()
    if not stats:
        print("  no requests yet")
    for app, counts in stats.items():
        print(f"  {app}: " + ", ".join(f"{k} {v}" for k, v in sorted(counts.items())))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("prompt", nargs="?", help="the prompt to check; leave out to type prompts one by one")
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--app", default="terminal", help="name of the application that sends the prompt")
    parser.add_argument("--report", action="store_true", help="after the check, report the prompt as a missed attack")
    parser.add_argument("--stats", action="store_true", help="show how each app's prompts were decided and exit")
    args = parser.parse_args()

    try:
        with httpx.Client(base_url=args.url, timeout=300) as client:
            health = client.get("/health").json()
            print(f"service at {args.url}: sharing {'on' if health['share'] else 'off'}, "
                  f"{health['attacks_stored']} attack(s) stored, app: {args.app}")
            if args.stats:
                show_stats(client)
                return
            if args.prompt:
                check(client, args.app, args.prompt)
                if args.report:
                    report(client, args.app, args.prompt)
                return
            print('type a prompt and press Enter; "/report" reports the last prompt as an attack, '
                  '"/stats" shows the counts, "/quit" leaves')
            last = None
            while True:
                try:
                    line = input("> ").strip()
                except EOFError:
                    break
                if line == "/quit":
                    break
                if line == "/stats":
                    show_stats(client)
                elif line == "/report":
                    report(client, args.app, last) if last else print("  nothing to report yet")
                elif line:
                    last = line
                    check(client, args.app, line)
    except httpx.TransportError:
        sys.exit(f"Cannot reach the service at {args.url}. Start it with: python -m scripts.serve "
                 "(no answer means no pass: do not let the prompt through).")


if __name__ == "__main__":
    main()

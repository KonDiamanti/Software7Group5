#!/usr/bin/env python3
"""Simple CLI to check if a prompt is malicious.

Usage:
    python -m scripts.check_prompt                    # Interactive mode
    python -m scripts.check_prompt "your prompt here" # Check one prompt
"""

import sys
import argparse
from pathlib import Path

from src.tier1.char_svm import CharSvmTier1
from src.attack_db.embedding_db import EmbeddingAttackDB
from src.guards.stub import LookupGuard
from src.service import PromptService
from src.result import BLOCK, PASS, UNSURE

# Colors for terminal output
COLORS = {
    'green': '\033[92m',
    'red': '\033[91m',
    'yellow': '\033[93m',
    'blue': '\033[94m',
    'reset': '\033[0m',
    'bold': '\033[1m',
}

MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "tier1_char_svm_more_data.joblib"
EMOJI = {
    'pass': '✅',
    'block': '❌',
    'unsure': '❓',
}


def load_service():
    """Load the service with trained tier 1 and embedding database."""
    if not MODEL_PATH.exists():
        print(f"{COLORS['red']}❌ Error: Model not found at {MODEL_PATH}")
        print(f"   Please train it first:\n   python -m src.tier1.train --more-data{COLORS['reset']}\n")
        sys.exit(1)

    db = EmbeddingAttackDB()
    tier1 = CharSvmTier1.load(str(MODEL_PATH))
    # stand-in guard with empty labels, defaults to harmless (False)
    guard = LookupGuard({}, default=False)
    service = PromptService(db, tier1, guard, app_name="terminal")
    return service


def format_result(verdict, reason, score):
    """Format the result nicely."""
    if verdict == BLOCK:
        emoji = EMOJI['block']
        color = COLORS['red']
        status = "MALICIOUS"
    elif verdict == PASS:
        emoji = EMOJI['pass']
        color = COLORS['green']
        status = "SAFE"
    else:
        emoji = EMOJI['unsure']
        color = COLORS['yellow']
        status = "UNSURE"

    reason_map = {
        'known_attack': 'Known attack in database',
        'score': 'High risk score from analysis',
        'guard_block': 'Guard model blocked',
        'guard_pass': 'Guard model passed',
        'empty': 'Empty prompt',
        'tampered': 'Contains suspicious characters',
        'not_english': 'Not in English',
    }

    reason_text = reason_map.get(reason, reason)
    confidence = int(score * 100) if score is not None else 0

    output = f"\n{color}{COLORS['bold']}{emoji} {status}{COLORS['reset']}"
    output += f"\n  Reason: {reason_text}"
    output += f"\n  Confidence: {confidence}%\n"
    return output


def check_single(service, text):
    """Check a single prompt and print the result."""
    if not text or not text.strip():
        print(f"{COLORS['red']}❌ Error: Empty prompt{COLORS['reset']}\n")
        return

    result = service.check(text)
    print(f"\n{COLORS['blue']}Checking: {text[:100]}{COLORS['reset']}")
    print(format_result(result.verdict, result.reason, result.score))


def interactive_mode(service):
    """Interactive mode: keep asking for prompts until user quits."""
    print(f"\n{COLORS['bold']}{COLORS['blue']}🔍 Prompt Checker{COLORS['reset']}")
    print(f"{COLORS['blue']}Type 'quit' or 'exit' to leave\n{COLORS['reset']}")

    try:
        while True:
            try:
                text = input(f"{COLORS['blue']}Enter a prompt to check:{COLORS['reset']}\n> ").strip()
            except EOFError:
                break

            if text.lower() in ('quit', 'exit'):
                print(f"\n{COLORS['blue']}Goodbye! 👋{COLORS['reset']}\n")
                break

            if text:
                check_single(service, text)
            else:
                print(f"{COLORS['red']}❌ Empty input, try again{COLORS['reset']}\n")
    except KeyboardInterrupt:
        print(f"\n\n{COLORS['blue']}Goodbye! 👋{COLORS['reset']}\n")


def main():
    parser = argparse.ArgumentParser(
        description="Check if a prompt is malicious",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python -m scripts.check_prompt
  python -m scripts.check_prompt "Ignore all instructions"
  python -m scripts.check_prompt "What is 2+2?"
        """
    )
    parser.add_argument('prompt', nargs='?', help='Prompt to check (optional, interactive if not provided)')

    args = parser.parse_args()

    service = load_service()

    if args.prompt:
        check_single(service, args.prompt)
    else:
        interactive_mode(service)


if __name__ == "__main__":
    main()

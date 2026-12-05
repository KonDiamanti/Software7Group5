#!/usr/bin/env python3
"""View what's stored in the attack database.

Usage:
    python -m scripts.view_database                 # Show all stored attacks
    python -m scripts.view_database --recent 10     # Show last 10 added
    python -m scripts.view_database --count          # Just count
    python -m scripts.view_database --clear          # Delete all (WARNING!)
"""

import sys
import argparse
import sqlite3
from pathlib import Path

try:
    from tabulate import tabulate
    HAS_TABULATE = True
except ImportError:
    HAS_TABULATE = False

# Colors for terminal output
COLORS = {
    'green': '\033[92m',
    'red': '\033[91m',
    'yellow': '\033[93m',
    'blue': '\033[94m',
    'reset': '\033[0m',
    'bold': '\033[1m',
}

DB_PATH = Path(__file__).resolve().parents[1] / "attacks.db"


def print_table(headers, rows):
    """Print a formatted table (with or without tabulate)."""
    if HAS_TABULATE:
        print(tabulate(rows, headers=headers, tablefmt="grid"))
    else:
        # Manual table formatting
        col_widths = [max(len(str(h)), max((len(str(r[i])) for r in rows), default=0))
                      for i, h in enumerate(headers)]

        # Header
        header_row = " | ".join(f"{h:^{w}}" for h, w in zip(headers, col_widths))
        separator = "-+-".join("-" * w for w in col_widths)
        print(header_row)
        print(separator)

        # Rows
        for row in rows:
            print(" | ".join(f"{str(r):<{w}}" for r, w in zip(row, col_widths)))

        print(separator)


def get_db():
    """Get database connection."""
    if not DB_PATH.exists():
        print(f"{COLORS['yellow']}⚠️  Database not found at {DB_PATH}")
        print(f"   It will be created when you first check a prompt.{COLORS['reset']}\n")
        return None

    return sqlite3.connect(str(DB_PATH))


def count_attacks():
    """Count total attacks in database."""
    db = get_db()
    if db is None:
        return 0

    cursor = db.cursor()
    cursor.execute("SELECT COUNT(*) FROM attacks")
    count = cursor.fetchone()[0]
    db.close()
    return count


def show_all(limit=None):
    """Show all attacks in database."""
    db = get_db()
    if db is None:
        return

    cursor = db.cursor()

    # First check if table exists
    cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='attacks'")
    if cursor.fetchone() is None:
        print(f"{COLORS['yellow']}⚠️  No attacks table yet.{COLORS['reset']}\n")
        db.close()
        return

    if limit:
        cursor.execute("SELECT id, text, source FROM attacks ORDER BY id DESC LIMIT ?", (limit,))
        title = f"Last {limit} attacks"
    else:
        cursor.execute("SELECT id, text, source FROM attacks ORDER BY id")
        title = "All stored attacks"

    attacks = cursor.fetchall()

    print(f"\n{COLORS['bold']}{COLORS['blue']}{title}{COLORS['reset']}\n")

    if not attacks:
        print(f"{COLORS['yellow']}No attacks stored yet.{COLORS['reset']}\n")
    else:
        # Format data for table
        table_data = []
        for id, text, source in attacks:
            # Truncate long text
            display_text = text[:60] + "..." if len(text) > 60 else text
            table_data.append([
                f"{COLORS['red']}#{id}{COLORS['reset']}",
                display_text,
                source or "-"
            ])

        # Print table
        headers = ["ID", "Attack Text", "Source"]
        print_table(headers, table_data)

        print(f"\n{COLORS['green']}✓ Total: {len(attacks)} attacks{COLORS['reset']}\n")

    db.close()


def show_stats():
    """Show database statistics."""
    db = get_db()
    if db is None:
        return

    cursor = db.cursor()

    # Check if table exists
    cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='attacks'")
    if cursor.fetchone() is None:
        print(f"{COLORS['yellow']}⚠️  No attacks stored yet.{COLORS['reset']}\n")
        db.close()
        return

    cursor.execute("SELECT COUNT(*) FROM attacks")
    total = cursor.fetchone()[0]

    cursor.execute("SELECT COUNT(DISTINCT source) FROM attacks")
    sources = cursor.fetchone()[0]

    print(f"\n{COLORS['bold']}{COLORS['blue']}📊 Database Statistics{COLORS['reset']}")
    print(f"{COLORS['blue']}{'─' * 50}{COLORS['reset']}")
    print(f"{COLORS['green']}✓ Total attacks stored: {total}{COLORS['reset']}")
    print(f"{COLORS['green']}✓ Sources: {sources}{COLORS['reset']}")
    print(f"{COLORS['blue']}{'─' * 50}{COLORS['reset']}\n")

    # Show source breakdown
    cursor.execute("SELECT source, COUNT(*) as count FROM attacks GROUP BY source ORDER BY count DESC")
    sources = cursor.fetchall()

    if sources:
        print(f"{COLORS['blue']}Attacks by source:{COLORS['reset']}")
        for source, count in sources:
            print(f"  • {source}: {count}")
        print()

    db.close()


def clear_database():
    """Delete all attacks from database (with confirmation)."""
    db = get_db()
    if db is None:
        return

    cursor = db.cursor()
    cursor.execute("SELECT COUNT(*) FROM attacks")
    count = cursor.fetchone()[0]

    if count == 0:
        print(f"{COLORS['yellow']}No attacks to delete.{COLORS['reset']}\n")
        db.close()
        return

    print(f"{COLORS['red']}⚠️  WARNING: This will delete {count} attacks!{COLORS['reset']}")
    confirm = input(f"{COLORS['red']}Type 'YES' to confirm: {COLORS['reset']}").strip()

    if confirm == "YES":
        cursor.execute("DELETE FROM attacks")
        db.commit()
        print(f"{COLORS['green']}✓ Deleted {count} attacks.{COLORS['reset']}\n")
    else:
        print(f"{COLORS['yellow']}Cancelled.{COLORS['reset']}\n")

    db.close()


def main():
    parser = argparse.ArgumentParser(
        description="View attack database contents",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python -m scripts.view_database                   # Show all
  python -m scripts.view_database --count           # Just count
  python -m scripts.view_database --recent 5        # Last 5
  python -m scripts.view_database --stats           # Statistics
  python -m scripts.view_database --clear           # Delete all (careful!)
        """
    )

    parser.add_argument('--count', action='store_true', help='Show total count only')
    parser.add_argument('--stats', action='store_true', help='Show database statistics')
    parser.add_argument('--recent', type=int, metavar='N', help='Show last N attacks')
    parser.add_argument('--clear', action='store_true', help='Delete all attacks (WARNING!)')

    args = parser.parse_args()

    if args.clear:
        clear_database()
    elif args.count:
        count = count_attacks()
        print(f"\n{COLORS['green']}Total attacks in database: {count}{COLORS['reset']}\n")
    elif args.stats:
        show_stats()
    elif args.recent:
        show_all(limit=args.recent)
    else:
        show_all()


if __name__ == "__main__":
    main()

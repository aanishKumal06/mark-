"""
Main entry: run PDF watermark removal from the command line.

Uses watermark_core.py (copy both files into another repo).
Requires: pip install PyMuPDF

Usage:
  python main.py input.pdf
  python main.py input.pdf -o cleaned.pdf
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from watermark_core import remove_watermarks


def main() -> int:
    parser = argparse.ArgumentParser(description="Remove PDF watermarks (vector)")
    parser.add_argument("input", help="Input PDF path")
    parser.add_argument(
        "-o",
        "--output",
        default=None,
        help="Output PDF path (default: <name>_cleaned.pdf)",
    )
    args = parser.parse_args()

    src = Path(args.input)
    if not src.exists():
        print(f"Input not found: {src}", file=sys.stderr)
        return 1
    if src.suffix.lower() != ".pdf":
        print("Only PDF files are supported.", file=sys.stderr)
        return 1

    dst = Path(args.output) if args.output else src.with_name(f"{src.stem}_cleaned.pdf")
    result = remove_watermarks(src, dst)
    print("OK")
    for key, value in result.items():
        print(f"  {key}: {value}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

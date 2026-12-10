"""
CLI demo: clean a PDF with vector watermark removal.

Usage:
  python demo_clean_pdf.py
  python demo_clean_pdf.py path/to/file.pdf
  python demo_clean_pdf.py path/to/file.pdf -o media/outputs/cleaned.pdf
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from remover.watermark_remover import process_file  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Remove PDF watermarks (vector mode)")
    parser.add_argument(
        "input",
        nargs="?",
        default=str(ROOT / "9700_s26_ci_31.pdf"),
        help="Input PDF (default: 9700_s26_ci_31.pdf)",
    )
    parser.add_argument(
        "-o",
        "--output",
        default=None,
        help="Output path (default: <name>_cleaned.pdf next to input)",
    )
    args = parser.parse_args()

    src = Path(args.input)
    if not src.exists():
        print(f"Input not found: {src}", file=sys.stderr)
        return 1

    dst = Path(args.output) if args.output else src.with_name(f"{src.stem}_cleaned{src.suffix}")
    result = process_file(src, dst)
    print("OK")
    for k, v in result.items():
        print(f"  {k}: {v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

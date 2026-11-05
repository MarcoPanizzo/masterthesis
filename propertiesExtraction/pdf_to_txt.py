#!/usr/bin/env python3
"""
Convert every PDF in the current folder into a matching TXT file.

Usage:
    python3 propertiesExtraction/pdf_to_txt.py
    python3 propertiesExtraction/pdf_to_txt.py --overwrite
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path


def convert_with_pdftotext(pdf_path: Path, txt_path: Path) -> bool:
    """Convert a PDF using the Poppler pdftotext command-line tool."""
    result = subprocess.run(
        ["pdftotext", "-layout", "-enc", "UTF-8", str(pdf_path), str(txt_path)],
        check=False,
        capture_output=True,
        text=True,
    )

    if result.returncode == 0:
        return True

    message = result.stderr.strip() or result.stdout.strip() or "unknown error"
    print(f"Error converting {pdf_path.name}: {message}")
    return False


def convert_with_pdfplumber(pdf_path: Path, txt_path: Path) -> bool:
    """Convert a PDF using pdfplumber, if it is installed."""
    try:
        import pdfplumber
    except ImportError:
        print(
            "Error: neither the 'pdftotext' command nor the 'pdfplumber' "
            "Python package is available."
        )
        print("Install one of them, for example: sudo apt install poppler-utils")
        print("Or: python3 -m pip install pdfplumber")
        return False

    try:
        with pdfplumber.open(pdf_path) as pdf:
            pages = []
            for page in pdf.pages:
                pages.append(page.extract_text() or "")

        txt_path.write_text("\n\n".join(pages), encoding="utf-8")
        return True
    except Exception as exc:
        print(f"Error converting {pdf_path.name}: {exc}")
        return False


def convert_pdf(pdf_path: Path, txt_path: Path) -> bool:
    """Convert one PDF file to TXT using the best available backend."""
    if shutil.which("pdftotext"):
        return convert_with_pdftotext(pdf_path, txt_path)

    return convert_with_pdfplumber(pdf_path, txt_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert all PDF files in the current folder to TXT files."
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="replace TXT files that already exist",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    folder = Path.cwd()
    pdf_files = sorted(folder.glob("*.pdf"), key=lambda path: path.name.lower())

    if not pdf_files:
        print("No PDF files found in the current folder.")
        return 0

    print(f"Found {len(pdf_files)} PDF file(s).")

    converted = 0
    skipped = 0
    failed = 0

    for pdf_path in pdf_files:
        txt_path = pdf_path.with_suffix(".txt")

        if txt_path.exists() and not args.overwrite:
            print(f"Skipping {pdf_path.name}: {txt_path.name} already exists")
            skipped += 1
            continue

        print(f"Converting {pdf_path.name} -> {txt_path.name}")
        if convert_pdf(pdf_path, txt_path):
            converted += 1
        else:
            failed += 1

    print()
    print("Conversion complete.")
    print(f"Converted: {converted}")
    print(f"Skipped:   {skipped}")
    print(f"Failed:    {failed}")

    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

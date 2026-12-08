"""Writes the sample PDFs in examples/ used by the README demo.

Usage: python scripts/make_sample_pdfs.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tests.support.pdf_factory import HANDBOOK, PRODUCT_MANUAL, make_pdf  # noqa: E402


def main() -> None:
    target = ROOT / "examples"
    target.mkdir(exist_ok=True)
    for name, pages in (
        ("employee-handbook.pdf", HANDBOOK),
        ("inverter-x200-manual.pdf", PRODUCT_MANUAL),
    ):
        (target / name).write_bytes(make_pdf(pages))
        print(f"wrote examples/{name}")


if __name__ == "__main__":
    main()

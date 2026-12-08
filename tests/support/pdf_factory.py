"""Builds small but valid text PDFs for tests (no third-party dependency)."""

from __future__ import annotations

import textwrap


def _escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def make_pdf(pages: list[str]) -> bytes:
    """One page per string; lines are wrapped at 90 characters, paragraphs kept."""
    objects: list[bytes] = []
    page_count = len(pages)
    first_page_obj = 4
    kids = " ".join(f"{first_page_obj + 2 * i} 0 R" for i in range(page_count))
    objects.append(b"<< /Type /Catalog /Pages 2 0 R >>")
    objects.append(f"<< /Type /Pages /Kids [{kids}] /Count {page_count} >>".encode())
    objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    for index, text in enumerate(pages):
        lines: list[str] = []
        for paragraph in text.split("\n"):
            lines.extend(textwrap.wrap(paragraph, 90) or [""])
        operations = ["BT", "/F1 10 Tf", "14 TL", "40 800 Td"]
        operations += [f"({_escape(line)}) Tj T*" for line in lines]
        operations.append("ET")
        stream = "\n".join(operations).encode("latin-1", errors="replace")
        content_obj = first_page_obj + 2 * index + 1
        objects.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] "
            f"/Resources << /Font << /F1 3 0 R >> >> /Contents {content_obj} 0 R >>".encode()
        )
        objects.append(
            b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream + b"\nendstream"
        )

    output = bytearray(b"%PDF-1.4\n")
    offsets: list[int] = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(output))
        output += f"{number} 0 obj\n".encode() + body + b"\nendobj\n"
    xref = len(output)
    output += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    for offset in offsets:
        output += f"{offset:010d} 00000 n \n".encode()
    output += (
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n"
    ).encode()
    return bytes(output)


HANDBOOK = [
    "Employee Handbook\n"
    "Vacation policy: every full-time employee receives 25 vacation days per calendar year. "
    "Unused vacation days can be carried over until March 31 of the following year.",
    "Remote work\n"
    "Employees may work remotely up to three days per week with the approval of their manager. "
    "The company provides a monthly internet allowance of 40 euros for remote work.",
    "Security\n"
    "Laptops must use full-disk encryption. Passwords must be at least 14 characters long and "
    "must never be shared with colleagues or written down.",
]

PRODUCT_MANUAL = [
    "Solar Inverter X200 Manual\n"
    "The X200 inverter converts direct current from photovoltaic panels into alternating current. "
    "Its maximum efficiency is 97.6 percent at nominal load.",
    "Maintenance\n"
    "Clean the cooling fins every six months. Error code E17 indicates grid overvoltage; the "
    "inverter reconnects automatically when the grid voltage returns to normal.",
]

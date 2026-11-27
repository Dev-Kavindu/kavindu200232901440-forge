"""Render the concise FORGE technical report to a dependency-free text PDF."""

from __future__ import annotations

import argparse
import re
import sys
import textwrap
from dataclasses import dataclass
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = ROOT / "docs" / "TECHNICAL_REPORT.md"
DEFAULT_OUTPUT = ROOT / "docs" / "TECHNICAL_REPORT.pdf"
DEFAULT_MAX_PAGES = 40
PAGE_WIDTH = 595
PAGE_HEIGHT = 842
MARGIN_X = 52
MARGIN_TOP = 54
MARGIN_BOTTOM = 48
BODY_SIZE = 9.0
BODY_LEADING = 12.0


@dataclass(frozen=True)
class PdfLine:
    text: str
    size: float = BODY_SIZE
    bold: bool = False


def _plain_text(line: str) -> str:
    value = line.strip()
    value = re.sub(r"!\[([^\]]*)\]\([^)]*\)", r"\1", value)
    value = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", value)
    value = value.replace("**", "").replace("__", "").replace("`", "")
    value = value.replace("\\[", "").replace("\\]", "")
    value = value.replace("\\(", "").replace("\\)", "")
    value = value.replace("→", "->").replace("≥", ">=").replace("≤", "<=")
    value = value.replace("–", "-").replace("—", "-")
    value = value.replace("“", '"').replace("”", '"').replace("’", "'")
    return re.sub(r"\s+", " ", value).strip()


def markdown_to_lines(markdown: str) -> list[PdfLine]:
    """Convert report Markdown into wrapped, printable lines without dependencies."""

    output: list[PdfLine] = []
    in_code = False
    for raw in markdown.splitlines():
        stripped = raw.strip()
        if stripped.startswith("```"):
            in_code = not in_code
            continue
        if not stripped or stripped == "---":
            output.append(PdfLine("", size=5.0))
            continue
        if stripped.startswith("|"):
            cells = [cell.strip() for cell in stripped.strip("|").split("|")]
            if all(re.fullmatch(r":?-{3,}:?", cell or "") for cell in cells):
                continue
            text = " | ".join(_plain_text(cell) for cell in cells)
            size = 7.6
            bold = False
        else:
            heading = re.match(r"^(#{1,6})\s+(.*)$", stripped)
            if heading:
                text = _plain_text(heading.group(2)).upper()
                size = 13.0 if len(heading.group(1)) == 1 else 10.5
                bold = True
            else:
                text = _plain_text(stripped)
                size = BODY_SIZE
                bold = False
        width = max(35, int(104 * BODY_SIZE / size))
        wrapped = textwrap.wrap(
            text,
            width=width,
            break_long_words=False,
            break_on_hyphens=False,
            replace_whitespace=False,
        ) or [""]
        output.extend(PdfLine(part, size=size, bold=bold) for part in wrapped)
    return output


def paginate(lines: list[PdfLine]) -> list[list[PdfLine]]:
    usable_height = PAGE_HEIGHT - MARGIN_TOP - MARGIN_BOTTOM
    pages: list[list[PdfLine]] = []
    current: list[PdfLine] = []
    used = 0.0
    for line in lines:
        leading = max(6.0, line.size * (BODY_LEADING / BODY_SIZE))
        if current and used + leading > usable_height:
            pages.append(current)
            current = []
            used = 0.0
        current.append(line)
        used += leading
    if current:
        pages.append(current)
    return pages


def _pdf_text(value: str) -> str:
    replacements = {
        "\u00a0": " ",
        "\u2212": "-",
        "\u2260": "!=",
        "\u00d7": "x",
        "\u2022": "-",
    }
    for old, new in replacements.items():
        value = value.replace(old, new)
    value = value.encode("cp1252", errors="replace").decode("cp1252")
    return value.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def _page_content(lines: list[PdfLine]) -> bytes:
    commands = ["BT"]
    y = PAGE_HEIGHT - MARGIN_TOP
    for line in lines:
        font = "/F2" if line.bold else "/F1"
        commands.append(f"BT {font} {line.size:.2f} Tf 1 0 0 1 {MARGIN_X} {y:.2f} Tm ({_pdf_text(line.text)}) Tj ET")
        y -= max(6.0, line.size * (BODY_LEADING / BODY_SIZE))
    commands.append("ET")
    return ("\n".join(commands) + "\n").encode("cp1252", errors="replace")


def render_pdf(markdown: str) -> tuple[bytes, int]:
    pages = paginate(markdown_to_lines(markdown))
    objects: list[bytes | None] = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        None,
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>",
    ]
    page_ids: list[int] = []
    for _ in pages:
        page_id = len(objects) + 1
        content_id = page_id + 1
        page_ids.append(page_id)
        objects.append(None)
        objects.append(None)
        objects[page_id - 1] = (
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {PAGE_WIDTH} {PAGE_HEIGHT}] "
            f"/Resources << /Font << /F1 3 0 R /F2 4 0 R >> >> /Contents {content_id} 0 R >>"
        ).encode("ascii")
    for index, page in enumerate(pages):
        page_id = page_ids[index]
        content_id = page_id + 1
        stream = _page_content(page)
        objects[content_id - 1] = (
            f"<< /Length {len(stream)} >>\nstream\n".encode("ascii")
            + stream
            + b"endstream"
        )
    kids = " ".join(f"{page_id} 0 R" for page_id in page_ids)
    objects[1] = f"<< /Type /Pages /Kids [{kids}] /Count {len(pages)} >>".encode("ascii")

    document = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets = [0]
    for number, obj in enumerate(objects, start=1):
        if obj is None:
            raise RuntimeError(f"PDF object {number} was not populated")
        offsets.append(len(document))
        document.extend(f"{number} 0 obj\n".encode("ascii"))
        document.extend(obj)
        document.extend(b"\nendobj\n")
    xref_offset = len(document)
    document.extend(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
    document.extend(b"0000000000 65535 f \n")
    for offset in offsets[1:]:
        document.extend(f"{offset:010d} 00000 n \n".encode("ascii"))
    document.extend(
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_offset}\n%%EOF\n".encode("ascii")
    )
    return bytes(document), len(pages)


def pdf_page_count(document: bytes) -> int:
    return len(re.findall(rb"/Type\s*/Page\b", document))


def export_report(source: Path, output: Path, max_pages: int) -> int:
    markdown = source.read_text(encoding="utf-8")
    document, page_count = render_pdf(markdown)
    if page_count > max_pages:
        raise ValueError(f"Report renders to {page_count} pages; limit is {max_pages}")
    if pdf_page_count(document) != page_count:
        raise RuntimeError("Generated PDF page count does not match pagination")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(document)
    return page_count


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--max-pages", type=int, default=DEFAULT_MAX_PAGES)
    args = parser.parse_args(argv)
    try:
        pages = export_report(args.source, args.output, args.max_pages)
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"PDF export error: {exc}", file=sys.stderr)
        return 2
    print(f"Exported {args.output} ({pages} pages; limit {args.max_pages})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Page-budget and PDF-integrity checks for the formal technical report."""

from __future__ import annotations

from pathlib import Path

import pytest

from scripts.export_technical_report_pdf import (
    DEFAULT_MAX_PAGES,
    export_report,
    pdf_page_count,
    render_pdf,
)


REPORT = Path(__file__).resolve().parents[1] / "docs" / "TECHNICAL_REPORT.md"


def test_technical_report_renders_within_forty_page_limit(tmp_path: Path):
    output = tmp_path / "TECHNICAL_REPORT.pdf"

    pages = export_report(REPORT, output, DEFAULT_MAX_PAGES)
    document = output.read_bytes()

    assert 0 < pages <= 40
    assert document.startswith(b"%PDF-1.4")
    assert document.rstrip().endswith(b"%%EOF")
    assert pdf_page_count(document) == pages
    assert b"FORGE TECHNICAL REPORT" in document


def test_pdf_export_refuses_to_write_over_page_budget(tmp_path: Path):
    output = tmp_path / "too-long.pdf"

    with pytest.raises(ValueError, match="limit is 1"):
        export_report(REPORT, output, 1)

    assert not output.exists()


def test_pdf_page_counter_ignores_pages_tree_object():
    document, pages = render_pdf("# Short Report\n\nOne paragraph.\n")

    assert pages == 1
    assert pdf_page_count(document) == 1

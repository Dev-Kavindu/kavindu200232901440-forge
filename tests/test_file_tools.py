import base64
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from forge.context.engine import ArtifactToolSet, ReadArtifactInput, ToolOutputStore
from forge.policy.redactor import SecretRedactor
from forge.tools.file_tools import (
    EditInput,
    EditOperation,
    FileToolSet,
    MultiEditInput,
    ReadInput,
    WriteInput,
)


def test_read_rejects_invalid_line_range(tmp_path: Path):
    target = tmp_path / "sample.txt"
    target.write_text("one\ntwo\n", encoding="utf-8")

    result = FileToolSet(tmp_path).read(ReadInput(path="sample.txt", start_line=3, end_line=2))

    assert result.ok is False
    assert result.error_code == "INVALID_LINE_RANGE"


def test_read_image_returns_metadata_and_data_uri(tmp_path: Path):
    payload = b"\x89PNG\r\n\x1a\nnot-a-real-image-but-binary"
    (tmp_path / "pixel.png").write_bytes(payload)

    result = FileToolSet(tmp_path).read(ReadInput(path="pixel.png"))

    assert result.ok is True
    assert result.output["mime_type"] == "image/png"
    assert result.output["byte_size"] == len(payload)
    assert result.output["data_uri"] == "data:image/png;base64," + base64.b64encode(payload).decode("ascii")


def test_read_binary_without_reader_returns_structured_error(tmp_path: Path):
    (tmp_path / "blob.bin").write_bytes(b"\x00\xff\x10")

    result = FileToolSet(tmp_path).read(ReadInput(path="blob.bin"))

    assert result.ok is False
    assert result.error_code == "UNREADABLE_BINARY"


def test_read_notebook_summarizes_cells_and_truncates_outputs(tmp_path: Path):
    notebook = {
        "cells": [
            {"cell_type": "markdown", "source": ["# Title\n", "Notes"]},
            {
                "cell_type": "code",
                "source": "print('hello')",
                "execution_count": 1,
                "outputs": [{"output_type": "stream", "name": "stdout", "text": ["x" * 5000]}],
            },
        ]
    }
    (tmp_path / "sample.ipynb").write_text(json.dumps(notebook), encoding="utf-8")

    result = FileToolSet(tmp_path).read(ReadInput(path="sample.ipynb"))

    assert result.ok is True
    assert result.output["cell_count"] == 2
    assert result.output["cells"][0]["source"] == "# Title\nNotes"
    code_cell = result.output["cells"][1]
    assert code_cell["index"] == 1
    assert code_cell["execution_count"] == 1
    assert len(code_cell["outputs"][0]["text"]) == 4000
    assert code_cell["outputs"][0]["truncated"] is True


def test_read_pdf_extracts_page_structure(tmp_path: Path, monkeypatch):
    (tmp_path / "sample.pdf").write_bytes(b"%PDF-offline-fixture")
    pages = [SimpleNamespace(extract_text=lambda: "Page one"), SimpleNamespace(extract_text=lambda: "Page two")]
    monkeypatch.setitem(sys.modules, "pypdf", SimpleNamespace(PdfReader=lambda stream: SimpleNamespace(pages=pages)))

    result = FileToolSet(tmp_path).read(ReadInput(path="sample.pdf"))

    assert result.ok is True
    assert [page["text"] for page in result.output["pages"]] == ["Page one", "Page two"]
    assert "[Page 2]" in result.output["content"]


def test_read_docx_extracts_paragraph_structure(tmp_path: Path, monkeypatch):
    (tmp_path / "sample.docx").write_bytes(b"offline-docx-fixture")
    paragraphs = [SimpleNamespace(text="First", style=SimpleNamespace(name="Normal")), SimpleNamespace(text="Second", style=None)]
    monkeypatch.setitem(sys.modules, "docx", SimpleNamespace(Document=lambda stream: SimpleNamespace(paragraphs=paragraphs)))

    result = FileToolSet(tmp_path).read(ReadInput(path="sample.docx"))

    assert result.ok is True
    assert [item["text"] for item in result.output["paragraphs"]] == ["First", "Second"]
    assert result.output["paragraphs"][0]["style"] == "Normal"


@pytest.mark.parametrize("suffix,module", [(".pdf", "pypdf"), (".docx", "docx")])
def test_read_document_without_optional_dependency(tmp_path: Path, monkeypatch, suffix: str, module: str):
    (tmp_path / f"sample{suffix}").write_bytes(b"fixture")
    monkeypatch.setitem(sys.modules, module, None)

    result = FileToolSet(tmp_path).read(ReadInput(path=f"sample{suffix}"))

    assert result.ok is False
    assert result.error_code == "DOCUMENT_SUPPORT_UNAVAILABLE"


def test_read_with_line_ranges(tmp_path: Path):
    target = tmp_path / "sample.py"
    target.write_text("line1\nline2\nline3\nline4\n", encoding="utf-8")

    tools = FileToolSet(tmp_path)
    res = tools.read(ReadInput(path="sample.py", start_line=2, end_line=3))

    assert res.ok is True
    assert res.output["total_lines"] == 4
    assert res.output["content"] == "2: line2\n3: line3"


def test_read_with_offset_limit_returns_only_targeted_lines(tmp_path: Path):
    target = tmp_path / "sample.tsx"
    target.write_text("line1\nline2\nline3\nline4\nline5\n", encoding="utf-8")

    result = FileToolSet(tmp_path).read(ReadInput(path="sample.tsx", offset=1, limit=2))

    assert result.ok is True
    assert result.output["content"] == "2: line2\n3: line3"
    assert result.output["offset"] == 1
    assert result.output["limit"] == 2
    assert result.output["next_offset"] == 3


@pytest.mark.parametrize("line_args", [
    {"start_line": 2, "limit": 2},
    {"offset": 1, "end_line": 3},
    {"start_line": 2, "end_line": 3, "offset": 1, "limit": 2},
])
def test_read_line_range_aliases_are_compatible(tmp_path: Path, line_args: dict[str, int]):
    target = tmp_path / "sample.txt"
    target.write_text("one\ntwo\nthree\nfour\n", encoding="utf-8")

    result = FileToolSet(tmp_path).read(ReadInput(path="sample.txt", **line_args))

    assert result.ok is True
    assert result.output["content"] == "2: two\n3: three"


@pytest.mark.parametrize("line_args", [
    {"offset": 1, "start_line": 3},
    {"start_line": 2, "limit": 2, "end_line": 4},
])
def test_read_rejects_conflicting_line_range_aliases(tmp_path: Path, line_args: dict[str, int]):
    (tmp_path / "sample.txt").write_text("one\ntwo\nthree\nfour\n", encoding="utf-8")

    result = FileToolSet(tmp_path).read(ReadInput(path="sample.txt", **line_args))

    assert result.ok is False
    assert result.error_code == "INVALID_LINE_RANGE"


def test_repeated_identical_read_returns_short_cached_notice(tmp_path: Path):
    target = tmp_path / "large.tsx"
    target.write_text("\n".join(f"const line{i} = {i};" for i in range(200)), encoding="utf-8")
    tools = FileToolSet(tmp_path)

    first = tools.read(ReadInput(path="large.tsx"))
    second = tools.read(ReadInput(path="large.tsx"))

    assert first.ok is True
    assert "const line199 = 199;" in first.output["content"]
    assert second.ok is True
    assert second.output["cached"] is True
    assert "const line199 = 199;" not in second.output["content"]
    assert len(second.output["content"]) < 300
    assert "offset/limit" in second.next_action


def test_read_requires_exactly_one_path_or_artifact_id():
    with pytest.raises(ValidationError):
        ReadInput()
    with pytest.raises(ValidationError):
        ReadInput(path="sample.txt", artifact_id="artifact-1")


def test_read_routes_artifact_id_and_preserves_targeted_range(tmp_path: Path):
    store = ToolOutputStore(max_chars=8)
    full_output = "first\nsecond\nthird"
    _, artifact_id = store.process_output(full_output)
    assert artifact_id is not None
    artifact_tools = ArtifactToolSet(store)
    files = FileToolSet(tmp_path, artifact_reader=artifact_tools.read)

    first = files.read(ReadInput(
        artifact_id=f"{artifact_id}.txt",
        start_line=2,
        end_line=2,
    ))

    assert first.ok is True
    assert first.output["artifact_id"] == artifact_id
    assert first.output["content"] == "second"
    assert first.output["start_line"] == 2
    assert first.output["end_line"] == 2

    repeated = files.read(ReadInput(artifact_id=artifact_id, offset=1, limit=1))
    assert repeated.ok is True
    assert repeated.output["cached"] is True
    assert repeated.output["content"] != "second"
    assert "reuse prior output" in repeated.next_action.lower()


def test_targeted_read_ranges_are_cached_independently(tmp_path: Path):
    target = tmp_path / "sample.txt"
    target.write_text("line1\nline2\nline3\nline4\nline5\n", encoding="utf-8")
    tools = FileToolSet(tmp_path)

    first = tools.read(ReadInput(path="sample.txt", offset=0, limit=2))
    repeated = tools.read(ReadInput(path="sample.txt", offset=0, limit=2))
    next_range = tools.read(ReadInput(path="sample.txt", offset=2, limit=2))

    assert first.output["content"] == "1: line1\n2: line2"
    assert repeated.output["cached"] is True
    assert "line1" not in repeated.output["content"]
    assert next_range.output["content"] == "3: line3\n4: line4"
    assert not next_range.output.get("cached", False)


def test_edit_miss_recommends_targeted_line_read(tmp_path: Path):
    target = tmp_path / "sample.txt"
    target.write_text("one\ntwo\n", encoding="utf-8")
    tools = FileToolSet(tmp_path)
    tools.read(ReadInput(path="sample.txt"))

    result = tools.edit(EditInput(path="sample.txt", old_string="missing", new_string="new"))

    assert result.ok is False
    assert "offset/limit" in result.next_action


def test_tsx_read_redaction_preserves_exact_edit_match(tmp_path: Path):
    source = (
        "export function LinkRow({ link }) {\n"
        "  return <a key={link.href} data-key={link.name} href={link.href}>{link.label}</a>;\n"
        "}\n"
        "const SECRET_KEY = loadSecret();\n"
        "function selectToken(token = session.token) {}\n"
    )
    target = tmp_path / "link-row.tsx"
    target.write_text(source, encoding="utf-8")
    tools = FileToolSet(tmp_path)

    read_result = tools.read(ReadInput(path="link-row.tsx"))
    assert read_result.ok is True
    messages = [{"role": "tool", "content": json.dumps(read_result.model_dump())}]
    safe_messages = SecretRedactor().redact_messages(messages)
    safe_content = json.loads(safe_messages[0]["content"])["output"]["content"]

    old_string = "key={link.href}"
    assert old_string in safe_content
    assert "data-key={link.name}" in safe_content
    assert "const SECRET_KEY = loadSecret();" in safe_content
    assert "token = session.token" in safe_content
    assert "[REDACTED:ENV_SECRET]" not in safe_content

    edit_result = tools.edit(EditInput(path="link-row.tsx", old_string=old_string, new_string="key={link.id}"))

    assert edit_result.ok is True
    assert "key={link.id}" in target.read_text(encoding="utf-8")


def test_tsx_artifact_redaction_preserves_exact_edit_match(tmp_path: Path):
    source = (
        "export function Navbar({ link }) {\n"
        "  return <a key={link.href} data-key={link.name} href={link.href}>{link.label}</a>;\n"
        "}\n"
        "const SECRET_KEY = loadSecret();\n"
    )
    target = tmp_path / "navbar.txt"
    target.write_text(source, encoding="utf-8")
    store = ToolOutputStore(store_dir=tmp_path / "artifacts", max_chars=80)
    _, artifact_id = store.process_output(source)
    assert artifact_id is not None
    tools = FileToolSet(tmp_path)
    tools.read(ReadInput(path="navbar.txt", offset=0, limit=1))

    artifact_result = ArtifactToolSet(store).read(ReadArtifactInput(artifact_id=artifact_id))
    assert artifact_result.ok is True
    messages = [{"role": "tool", "content": json.dumps(artifact_result.model_dump())}]
    safe_messages = SecretRedactor().redact_messages(messages)
    safe_content = json.loads(safe_messages[0]["content"])["output"]["content"]

    old_string = "key={link.name}"
    assert "key={link.href}" in safe_content
    assert old_string in safe_content
    assert "const SECRET_KEY = loadSecret();" in safe_content
    assert "[REDACTED:ENV_SECRET]" not in safe_content

    edit_result = tools.edit(EditInput(path="navbar.txt", old_string=old_string, new_string="key={link.id}"))

    assert edit_result.ok is True
    assert "key={link.id}" in target.read_text(encoding="utf-8")


def test_write_new_file_and_refuse_unread_existing_file(tmp_path: Path):
    tools = FileToolSet(tmp_path)

    # Creating a brand-new file is allowed
    create_res = tools.write(WriteInput(path="new.txt", content="hello"))
    assert create_res.ok is True

    # Overwriting an existing file that was NOT read in this session is refused
    existing = tmp_path / "other.txt"
    existing.write_text("original", encoding="utf-8")
    refuse_res = tools.write(WriteInput(path="other.txt", content="overwrite"))

    assert refuse_res.ok is False
    assert refuse_res.error_code == "UNREAD_FILE"
    assert "Read" in refuse_res.next_action


def test_stale_write_protection_detects_disk_change(tmp_path: Path):
    target = tmp_path / "app.py"
    target.write_text("x = 1\n", encoding="utf-8")

    tools = FileToolSet(tmp_path)
    assert tools.read(ReadInput(path="app.py")).ok is True

    # Simulate external modification on disk
    target.write_text("x = 2\n", encoding="utf-8")

    edit_res = tools.edit(EditInput(path="app.py", old_string="x = 1", new_string="x = 99"))
    assert edit_res.ok is False
    assert edit_res.error_code == "STALE_FILE"


def test_edit_refuses_non_unique_match(tmp_path: Path):
    target = tmp_path / "dup.py"
    target.write_text("val = 1\nval = 1\n", encoding="utf-8")

    tools = FileToolSet(tmp_path)
    tools.read(ReadInput(path="dup.py"))

    res = tools.edit(EditInput(path="dup.py", old_string="val = 1", new_string="val = 2"))
    assert res.ok is False
    assert res.error_code == "NON_UNIQUE_MATCH"


def test_multi_edit_is_atomic_on_failure(tmp_path: Path):
    target = tmp_path / "atomic.py"
    target.write_text("a = 1\nb = 2\n", encoding="utf-8")

    tools = FileToolSet(tmp_path)
    tools.read(ReadInput(path="atomic.py"))

    # Second edit fails -> first edit must NOT be persisted
    res = tools.multi_edit(
        MultiEditInput(
            path="atomic.py",
            edits=[
                EditOperation(old_string="a = 1", new_string="a = 10"),
                EditOperation(old_string="does_not_exist", new_string="z = 0"),
            ],
        )
    )
    assert res.ok is False
    assert res.error_code == "STRING_NOT_FOUND"
    assert target.read_text(encoding="utf-8") == "a = 1\nb = 2\n"


def test_multi_edit_success(tmp_path: Path):
    target = tmp_path / "atomic.py"
    target.write_text("a = 1\nb = 2\n", encoding="utf-8")

    tools = FileToolSet(tmp_path)
    tools.read(ReadInput(path="atomic.py"))

    res = tools.multi_edit(
        MultiEditInput(
            path="atomic.py",
            edits=[
                EditOperation(old_string="a = 1", new_string="a = 10"),
                EditOperation(old_string="b = 2", new_string="b = 20"),
            ],
        )
    )
    assert res.ok is True
    assert target.read_text(encoding="utf-8") == "a = 10\nb = 20\n"
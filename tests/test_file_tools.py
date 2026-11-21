from pathlib import Path
from forge.tools.file_tools import (
    EditInput,
    EditOperation,
    FileToolSet,
    MultiEditInput,
    ReadInput,
    WriteInput,
)


def test_read_with_line_ranges(tmp_path: Path):
    target = tmp_path / "sample.py"
    target.write_text("line1\nline2\nline3\nline4\n", encoding="utf-8")

    tools = FileToolSet(tmp_path)
    res = tools.read(ReadInput(path="sample.py", start_line=2, end_line=3))

    assert res.ok is True
    assert res.output["total_lines"] == 4
    assert res.output["content"] == "2: line2\n3: line3"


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
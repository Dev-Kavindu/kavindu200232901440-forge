import base64
import hashlib
import io
import json
import os
import threading
from pathlib import Path, PureWindowsPath
from typing import Any, Callable, Optional
from pydantic import BaseModel, Field
from .base import StaleWriteTracker, ToolResult, atomic_write_text


IMAGE_MIME_TYPES = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".gif": "image/gif",
}
MAX_IMAGE_BYTES = 8 * 1024 * 1024
MAX_NOTEBOOK_OUTPUT_CHARS = 4_000
MAX_DOCUMENT_CHARS = 200_000


def _error(code: str, message: str, next_action: str) -> ToolResult:
    return ToolResult(ok=False, error_code=code, error_message=message, next_action=next_action)


class ReadInput(BaseModel):
    path: str = Field(..., description="Path to the file to read.")
    start_line: Optional[int] = Field(None, ge=1, description="1-based start line (inclusive); alternative to offset.")
    end_line: Optional[int] = Field(None, ge=1, description="1-based end line (inclusive); alternative to limit.")
    offset: Optional[int] = Field(None, ge=0, description="Zero-based line offset for a targeted read.")
    limit: Optional[int] = Field(None, ge=1, description="Maximum lines to return from offset or start_line.")
    force_refresh: bool = Field(False, description="Force re-reading the requested line range even if unchanged.")


class WriteInput(BaseModel):
    path: str = Field(..., description="Path to the file to write.")
    content: str = Field(..., description="Full text content to write.")


class EditInput(BaseModel):
    path: str = Field(..., description="Path to the file to edit.")
    old_string: str = Field(..., min_length=1, description="Exact unique string to replace.")
    new_string: str = Field(..., description="Replacement string.")


class EditOperation(BaseModel):
    old_string: str = Field(..., min_length=1, description="Exact unique string to replace.")
    new_string: str = Field(..., description="Replacement string.")


class MultiEditInput(BaseModel):
    path: str = Field(..., description="Path to the file to edit atomically.")
    edits: list[EditOperation] = Field(..., min_length=1, description="Ordered list of exact edits.")


class FileToolSet:
    """Core file tools with JSON-Schema inputs and stale-write protection."""

    def __init__(
        self,
        workspace_root: Path,
        tracker: Optional[StaleWriteTracker] = None,
        on_change: Optional[Callable[[str], None]] = None,
    ) -> None:
        self.workspace_root = workspace_root.resolve()
        self.tracker = tracker or StaleWriteTracker()
        self.on_change = on_change
        self._read_cache: dict[tuple[Path, int, int], str] = {}
        self._read_cache_lock = threading.Lock()

    def _notify_change(self, path: Path) -> None:
        if self.on_change is not None:
            self.on_change(path.relative_to(self.workspace_root).as_posix())

    def _invalidate_read_cache(self, path: Path) -> None:
        with self._read_cache_lock:
            stale_keys = [key for key in self._read_cache if key[0] == path]
            for key in stale_keys:
                del self._read_cache[key]

    def _resolve_path(self, raw_path: str) -> Path:
        if os.name != "nt" and (PureWindowsPath(raw_path).drive or raw_path.startswith("\\")):
            raise PermissionError(f"Path is outside workspace: {raw_path}")
        p = Path(raw_path)
        resolved = p.resolve(strict=False) if p.is_absolute() else (self.workspace_root / p).resolve(strict=False)
        try:
            resolved.relative_to(self.workspace_root)
        except ValueError:
            raise PermissionError(f"Path is outside workspace: {raw_path}")
        return resolved

    def _outside_workspace_result(self, raw_path: str) -> ToolResult:
        return ToolResult(
            ok=False,
            error_code="PATH_OUTSIDE_WORKSPACE",
            error_message=f"Refused path outside workspace: {raw_path}",
            next_action="Use a path contained within the workspace root.",
        )

    def read(self, params: ReadInput) -> ToolResult:
        start_line = params.start_line
        end_line = params.end_line
        if params.offset is not None:
            offset_line = params.offset + 1
            if start_line is not None and start_line != offset_line:
                return _error(
                    "INVALID_LINE_RANGE",
                    f"offset ({params.offset}) conflicts with start_line ({start_line}).",
                    "Use either offset or start_line, or make both select the same line.",
                )
            start_line = offset_line
        if params.limit is not None:
            limited_end = (start_line or 1) + params.limit - 1
            if end_line is not None and end_line != limited_end:
                return _error(
                    "INVALID_LINE_RANGE",
                    f"limit ({params.limit}) conflicts with end_line ({end_line}).",
                    "Use either limit or end_line, or make both select the same range.",
                )
            end_line = limited_end
        if start_line is not None and end_line is not None and end_line < start_line:
            return _error(
                "INVALID_LINE_RANGE",
                f"end_line ({end_line}) must be greater than or equal to start_line ({start_line}).",
                "Provide a valid 1-based inclusive line range.",
            )
        try:
            path = self._resolve_path(params.path)
        except PermissionError:
            return self._outside_workspace_result(params.path)
        except OSError as err:
            return _error("FILE_READ_ERROR", f"Could not resolve '{params.path}': {err}", "Check the path and retry.")
        if not path.is_file():
            return ToolResult(
                ok=False,
                error_code="FILE_NOT_FOUND",
                error_message=f"File not found: {params.path}",
                next_action="Use Glob to locate the correct file path.",
            )

        suffix = path.suffix.lower()
        try:
            data = path.read_bytes()
            self.tracker.record_read(path)
        except OSError as err:
            return _error("FILE_READ_ERROR", f"Could not read '{params.path}': {err}", "Check file permissions and retry.")

        if suffix in IMAGE_MIME_TYPES:
            return self._read_image(params.path, data, suffix)
        if suffix == ".ipynb":
            return self._read_notebook(params.path, data)
        if suffix == ".pdf":
            return self._read_pdf(params.path, data)
        if suffix == ".docx":
            return self._read_docx(params.path, data)

        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError:
            return _error(
                "UNREADABLE_BINARY",
                f"'{params.path}' is binary or not UTF-8 encoded and has no supported document reader.",
                "Use an appropriate format-specific tool or convert the file to text.",
            )
        lines = text.splitlines()

        start = (start_line - 1) if start_line else 0
        end = end_line if end_line else len(lines)
        selected = lines[start:end]
        range_metadata = {
            "offset": start,
            "limit": params.limit,
            "start_line": start + 1,
            "end_line": min(end, len(lines)),
            "next_offset": end if end < len(lines) else None,
        }

        digest = hashlib.sha256(data).hexdigest()[:12]
        cache_key = (path, start, end)
        with self._read_cache_lock:
            if not params.force_refresh and self._read_cache.get(cache_key) == digest:
                return ToolResult(
                    ok=True,
                    output={
                        "path": params.path,
                        "total_lines": len(lines),
                        "cached": True,
                        "content": (
                            f"[Cached] '{params.path}' is unchanged since last read (sha256:{digest}). "
                            "Refer to the earlier read, use offset/limit for another range, or pass force_refresh=true."
                        ),
                        **range_metadata,
                    },
                    next_action=(
                        "Reuse the earlier content; if it is no longer in context, read only the needed "
                        "offset/limit range instead of the full file."
                    ),
                )
            self._read_cache[cache_key] = digest

        numbered = [f"{i}: {line}" for i, line in enumerate(selected, start=start + 1)]
        return ToolResult(
            ok=True,
            output={
                "path": params.path,
                "total_lines": len(lines),
                "content": "\n".join(numbered),
                **range_metadata,
            },
        )

    def _read_image(self, raw_path: str, data: bytes, suffix: str) -> ToolResult:
        if len(data) > MAX_IMAGE_BYTES:
            return _error(
                "FILE_TOO_LARGE",
                f"Image '{raw_path}' is {len(data)} bytes; the limit is {MAX_IMAGE_BYTES} bytes.",
                "Use a smaller image or an external image-processing tool.",
            )
        mime_type = IMAGE_MIME_TYPES[suffix]
        encoded = base64.b64encode(data).decode("ascii")
        return ToolResult(
            ok=True,
            output={
                "path": raw_path,
                "kind": "image",
                "mime_type": mime_type,
                "byte_size": len(data),
                "sha256": hashlib.sha256(data).hexdigest(),
                "data_uri": f"data:{mime_type};base64,{encoded}",
                "content": f"Image '{raw_path}' ({mime_type}, {len(data)} bytes).",
            },
        )

    def _read_notebook(self, raw_path: str, data: bytes) -> ToolResult:
        try:
            notebook = json.loads(data.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as err:
            return _error("INVALID_NOTEBOOK", f"Could not parse notebook '{raw_path}': {err}", "Fix the notebook JSON and retry.")
        if not isinstance(notebook, dict) or not isinstance(notebook.get("cells"), list):
            return _error("INVALID_NOTEBOOK", f"Notebook '{raw_path}' has no valid cells array.", "Provide a valid .ipynb document.")

        cells: list[dict[str, Any]] = []
        for index, cell in enumerate(notebook["cells"]):
            if not isinstance(cell, dict):
                return _error("INVALID_NOTEBOOK", f"Notebook cell {index} is not an object.", "Fix the notebook cell structure.")
            source = cell.get("source", "")
            if isinstance(source, list):
                source = "".join(str(part) for part in source)
            outputs = []
            raw_outputs = cell.get("outputs", [])
            if isinstance(raw_outputs, list):
                for output in raw_outputs[:50]:
                    if not isinstance(output, dict):
                        continue
                    if "text" in output:
                        text = "".join(str(part) for part in output["text"]) if isinstance(output["text"], list) else str(output["text"])
                    elif "traceback" in output:
                        text = "\n".join(str(line) for line in output["traceback"])
                    elif isinstance(output.get("data"), dict):
                        text_data = output["data"].get("text/plain", "")
                        text = "".join(str(part) for part in text_data) if isinstance(text_data, list) else str(text_data)
                    else:
                        text = json.dumps(output, ensure_ascii=False)
                    outputs.append({
                        "output_type": output.get("output_type", "unknown"),
                        "text": text[:MAX_NOTEBOOK_OUTPUT_CHARS],
                        "truncated": len(text) > MAX_NOTEBOOK_OUTPUT_CHARS,
                    })
            cells.append({
                "index": index,
                "cell_type": cell.get("cell_type", "unknown"),
                "source": str(source),
                "execution_count": cell.get("execution_count"),
                "outputs": outputs,
                "outputs_truncated": len(raw_outputs) > 50 if isinstance(raw_outputs, list) else False,
            })
        return ToolResult(
            ok=True,
            output={
                "path": raw_path,
                "kind": "notebook",
                "cell_count": len(cells),
                "cells": cells,
                "content": f"Notebook '{raw_path}' with {len(cells)} cell(s).",
            },
        )

    def _read_pdf(self, raw_path: str, data: bytes) -> ToolResult:
        try:
            from pypdf import PdfReader
        except ImportError:
            return _error(
                "DOCUMENT_SUPPORT_UNAVAILABLE",
                "PDF reading requires the optional 'pypdf' package.",
                "Install FORGE with the 'documents' extra and retry.",
            )
        try:
            reader = PdfReader(io.BytesIO(data))
            pages = []
            remaining = MAX_DOCUMENT_CHARS
            for index, page in enumerate(reader.pages, start=1):
                text = page.extract_text() or ""
                truncated = len(text) > remaining
                pages.append({"page": index, "text": text[:remaining], "truncated": truncated})
                remaining -= min(len(text), remaining)
                if remaining <= 0:
                    break
        except Exception as err:
            return _error("DOCUMENT_EXTRACTION_ERROR", f"Could not extract PDF '{raw_path}': {err}", "Check that the PDF is valid and retry.")
        content = "\n\n".join(f"[Page {page['page']}]\n{page['text']}" for page in pages)
        return ToolResult(ok=True, output={"path": raw_path, "kind": "pdf", "pages": pages, "content": content})

    def _read_docx(self, raw_path: str, data: bytes) -> ToolResult:
        try:
            from docx import Document
        except ImportError:
            return _error(
                "DOCUMENT_SUPPORT_UNAVAILABLE",
                "DOCX reading requires the optional 'python-docx' package.",
                "Install FORGE with the 'documents' extra and retry.",
            )
        try:
            document = Document(io.BytesIO(data))
            paragraphs = []
            remaining = MAX_DOCUMENT_CHARS
            for index, paragraph in enumerate(document.paragraphs, start=1):
                if not paragraph.text:
                    continue
                truncated = len(paragraph.text) > remaining
                paragraphs.append({
                    "paragraph": index,
                    "style": paragraph.style.name if paragraph.style else "",
                    "text": paragraph.text[:remaining],
                    "truncated": truncated,
                })
                remaining -= min(len(paragraph.text), remaining)
                if remaining <= 0:
                    break
        except Exception as err:
            return _error("DOCUMENT_EXTRACTION_ERROR", f"Could not extract DOCX '{raw_path}': {err}", "Check that the DOCX is valid and retry.")
        content = "\n\n".join(f"[Paragraph {item['paragraph']}]\n{item['text']}" for item in paragraphs)
        return ToolResult(ok=True, output={"path": raw_path, "kind": "docx", "paragraphs": paragraphs, "content": content})

    def write(self, params: WriteInput) -> ToolResult:
        try:
            path = self._resolve_path(params.path)
        except PermissionError:
            return self._outside_workspace_result(params.path)
        if path.exists():
            stale_err = self.tracker.verify_fresh(path)
            if stale_err:
                return stale_err

        atomic_write_text(path, params.content)
        self.tracker.record_read(path)
        self._invalidate_read_cache(path)
        self._notify_change(path)
        return ToolResult(
            ok=True,
            output={"path": params.path, "bytes_written": len(params.content.encode("utf-8"))},
        )

    def edit(self, params: EditInput) -> ToolResult:
        try:
            path = self._resolve_path(params.path)
        except PermissionError:
            return self._outside_workspace_result(params.path)
        stale_err = self.tracker.verify_fresh(path)
        if stale_err:
            return stale_err

        content = path.read_text(encoding="utf-8")
        count = content.count(params.old_string)

        if count == 0:
            return ToolResult(
                ok=False,
                error_code="STRING_NOT_FOUND",
                error_message=f"old_string was not found in '{params.path}'.",
                next_action="Read only the relevant line range with offset/limit and provide an exact old_string.",
            )
        if count > 1:
            return ToolResult(
                ok=False,
                error_code="NON_UNIQUE_MATCH",
                error_message=f"old_string matched {count} times in '{params.path}'. Exact match must be unique.",
                next_action="Include more surrounding lines in old_string so it matches exactly once.",
            )

        updated = content.replace(params.old_string, params.new_string, 1)
        atomic_write_text(path, updated)
        self.tracker.record_read(path)
        self._invalidate_read_cache(path)
        self._notify_change(path)
        return ToolResult(ok=True, output={"path": params.path, "replacements": 1})

    def multi_edit(self, params: MultiEditInput) -> ToolResult:
        try:
            path = self._resolve_path(params.path)
        except PermissionError:
            return self._outside_workspace_result(params.path)
        stale_err = self.tracker.verify_fresh(path)
        if stale_err:
            return stale_err

        working = path.read_text(encoding="utf-8")

        for idx, op in enumerate(params.edits):
            count = working.count(op.old_string)
            if count == 0:
                return ToolResult(
                    ok=False,
                    error_code="STRING_NOT_FOUND",
                    error_message=f"Edit #{idx + 1} failed: old_string not found in '{params.path}'. No changes written.",
                    next_action="Read only the relevant line ranges with offset/limit and verify every old_string.",
                )
            if count > 1:
                return ToolResult(
                    ok=False,
                    error_code="NON_UNIQUE_MATCH",
                    error_message=f"Edit #{idx + 1} failed: old_string matched {count} times. No changes written.",
                    next_action="Add more surrounding context to make every old_string unique.",
                )
            working = working.replace(op.old_string, op.new_string, 1)

        atomic_write_text(path, working)
        self.tracker.record_read(path)
        self._invalidate_read_cache(path)
        self._notify_change(path)
        return ToolResult(ok=True, output={"path": params.path, "edits_applied": len(params.edits)})
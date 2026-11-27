import hashlib
import json
import math
import re
import threading
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Literal
from pydantic import BaseModel, Field
import tree_sitter_python as tspython
from tree_sitter import Language, Parser

from forge.tools.base import ToolResult

PY_LANGUAGE = Language(tspython.language())
_PY_PARSER = Parser(PY_LANGUAGE)

DEFAULT_IGNORES = {
    ".git",
    ".venv",
    "venv",
    "node_modules",
    "__pycache__",
    ".pytest_cache",
    ".next",
    "dist",
    "build",
}
GENERIC_LANGUAGE_SUFFIXES = {".js", ".jsx", ".ts", ".tsx", ".go", ".java", ".rs"}
INDEXABLE_SUFFIXES = GENERIC_LANGUAGE_SUFFIXES | {".py", ".ipynb"}


@dataclass
class SymbolLocation:
    name: str
    kind: str  # "function" | "class" | "reference"
    file: str
    line: int


class SymbolSearchInput(BaseModel):
    query: str = Field(..., min_length=1, description="Symbol name or semantic search query.")
    mode: Literal["definition", "references", "semantic"] = Field(
        "definition",
        description="Search mode: 'definition', 'references', or 'semantic'.",
    )
    max_results: int = Field(20, ge=1, le=50)


def _tokenize_for_embedding(text: str) -> Counter:
    """Fast subtoken/identifier tokenizer for offline vector similarity."""
    tokens = re.findall(r"[A-Za-z_][A-Za-z0-9_]*", text.lower())
    return Counter(tokens)


def _cosine_similarity(a: Counter, b: Counter) -> float:
    if not a or not b:
        return 0.0
    common = set(a.keys()) & set(b.keys())
    dot = sum(a[k] * b[k] for k in common)
    norm_a = math.sqrt(sum(v * v for v in a.values()))
    norm_b = math.sqrt(sum(v * v for v in b.values()))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


class CodeIndex:
    """Tree-sitter symbol graph + lightweight embedding index with incremental updates (FR-09)."""

    def __init__(self, workspace_root: Path) -> None:
        self.workspace_root = workspace_root.resolve()
        self._file_hashes: dict[str, str] = {}
        self._definitions_by_file: dict[str, list[SymbolLocation]] = {}
        self._references_by_file: dict[str, list[SymbolLocation]] = {}
        self._embeddings_by_file: dict[str, Counter] = {}

        # Inverted indexes for O(1) lookups (< 300ms even on 100k+ LOC)
        self._def_index: dict[str, list[SymbolLocation]] = {}
        self._ref_index: dict[str, list[SymbolLocation]] = {}
        self._indexed = False
        self._lock = threading.RLock()

    def _is_ignored(self, path: Path) -> bool:
        try:
            parts = path.relative_to(self.workspace_root).parts
        except ValueError:
            parts = path.parts
        return any(p in DEFAULT_IGNORES for p in parts)

    def _remove_file_entries(self, rel_path: str) -> None:
        for loc in self._definitions_by_file.pop(rel_path, []):
            bucket = self._def_index.get(loc.name)
            if bucket:
                remaining = [x for x in bucket if x.file != rel_path]
                if remaining:
                    self._def_index[loc.name] = remaining
                else:
                    self._def_index.pop(loc.name, None)
        for loc in self._references_by_file.pop(rel_path, []):
            bucket = self._ref_index.get(loc.name)
            if bucket:
                remaining = [x for x in bucket if x.file != rel_path]
                if remaining:
                    self._ref_index[loc.name] = remaining
                else:
                    self._ref_index.pop(loc.name, None)
        self._embeddings_by_file.pop(rel_path, None)
        self._file_hashes.pop(rel_path, None)

    def update_file(self, rel_path: str) -> bool:
        """Incrementally index or re-index a single file if its content hash changed."""
        with self._lock:
            abs_path = (self.workspace_root / rel_path.replace("\\", "/")).resolve()
            try:
                norm_rel = abs_path.relative_to(self.workspace_root).as_posix()
            except ValueError:
                raise PermissionError(f"Index path is outside workspace: {rel_path}")

            if not abs_path.is_file():
                existed = norm_rel in self._file_hashes
                self._remove_file_entries(norm_rel)
                return existed

            if abs_path.suffix.lower() not in INDEXABLE_SUFFIXES:
                existed = norm_rel in self._file_hashes
                self._remove_file_entries(norm_rel)
                return existed

            raw_bytes = abs_path.read_bytes()
            digest = hashlib.sha256(raw_bytes).hexdigest()
            if self._file_hashes.get(norm_rel) == digest:
                return False  # Unchanged, skip re-parsing

            self._remove_file_entries(norm_rel)
            self._file_hashes[norm_rel] = digest

            text = raw_bytes.decode("utf-8", errors="replace")
            if abs_path.suffix.lower() == ".ipynb":
                try:
                    notebook = json.loads(text)
                    text = "\n".join(
                        "".join(str(part) for part in cell.get("source", []))
                        if isinstance(cell.get("source", []), list)
                        else str(cell.get("source", ""))
                        for cell in notebook.get("cells", [])
                        if isinstance(cell, dict)
                    )
                except (json.JSONDecodeError, AttributeError):
                    pass
            self._embeddings_by_file[norm_rel] = _tokenize_for_embedding(text)

            if abs_path.suffix.lower() == ".py":
                self._parse_python(norm_rel, raw_bytes)
            elif abs_path.suffix.lower() in GENERIC_LANGUAGE_SUFFIXES:
                self._parse_generic(norm_rel, raw_bytes)
            return True

    def _parse_generic(self, rel_path: str, source: bytes) -> None:
        text = source.decode("utf-8", errors="replace")
        patterns = (
            re.compile(r"(?m)^\s*(?:export\s+)?(?:async\s+)?(?:function|func|class|interface|struct|enum|def)\s+([A-Za-z_][A-Za-z0-9_]*)"),
            re.compile(r"(?m)^\s*(?:public\s+|private\s+|protected\s+)?(?:class|struct|enum|interface)\s+([A-Za-z_][A-Za-z0-9_]*)"),
        )
        defs: list[SymbolLocation] = []
        seen_names: set[tuple[str, int]] = set()
        for pattern in patterns:
            for match in pattern.finditer(text):
                name = match.group(1)
                line = text.count("\n", 0, match.start()) + 1
                key = (name, line)
                if key in seen_names:
                    continue
                seen_names.add(key)
                loc = SymbolLocation(name=name, kind="definition", file=rel_path, line=line)
                defs.append(loc)
                self._def_index.setdefault(name, []).append(loc)
        self._definitions_by_file[rel_path] = defs

        refs: list[SymbolLocation] = []
        for match in re.finditer(r"\b[A-Za-z_][A-Za-z0-9_]*\b", text):
            name = match.group(0)
            line = text.count("\n", 0, match.start()) + 1
            loc = SymbolLocation(name=name, kind="reference", file=rel_path, line=line)
            refs.append(loc)
            self._ref_index.setdefault(name, []).append(loc)
        self._references_by_file[rel_path] = refs

    def _parse_python(self, rel_path: str, source: bytes) -> None:
        tree = _PY_PARSER.parse(source)
        defs: list[SymbolLocation] = []
        refs: list[SymbolLocation] = []

        def walk(node) -> None:
            ntype = node.type
            if ntype in ("function_definition", "class_definition"):
                name_node = node.child_by_field_name("name")
                if name_node is not None:
                    name = source[name_node.start_byte : name_node.end_byte].decode("utf-8", errors="replace")
                    kind = "function" if ntype == "function_definition" else "class"
                    loc = SymbolLocation(
                        name=name,
                        kind=kind,
                        file=rel_path,
                        line=name_node.start_point[0] + 1,
                    )
                    defs.append(loc)
                    self._def_index.setdefault(name, []).append(loc)
            elif ntype == "identifier":
                name = source[node.start_byte : node.end_byte].decode("utf-8", errors="replace")
                loc = SymbolLocation(
                    name=name,
                    kind="reference",
                    file=rel_path,
                    line=node.start_point[0] + 1,
                )
                refs.append(loc)
                self._ref_index.setdefault(name, []).append(loc)

            for child in node.children:
                walk(child)

        walk(tree.root_node)
        self._definitions_by_file[rel_path] = defs
        self._references_by_file[rel_path] = refs

    def index_workspace(self) -> int:
        """Explicitly refresh the index and prune source files that were deleted."""
        with self._lock:
            updated = 0
            patterns = ["*.py", "*.ipynb", *[f"*{suffix}" for suffix in sorted(GENERIC_LANGUAGE_SUFFIXES)]]
            seen: set[str] = set()
            for pattern in patterns:
                for source_file in sorted(self.workspace_root.rglob(pattern)):
                    if self._is_ignored(source_file):
                        continue
                    rel = source_file.relative_to(self.workspace_root).as_posix()
                    if rel in seen:
                        continue
                    seen.add(rel)
                    if self.update_file(rel):
                        updated += 1
            for deleted in set(self._file_hashes).difference(seen):
                self._remove_file_entries(deleted)
                updated += 1
            self._indexed = True
            return updated

    def _ensure_indexed(self) -> None:
        with self._lock:
            if not self._indexed:
                self.index_workspace()

    def find_definition(self, symbol: str) -> list[SymbolLocation]:
        with self._lock:
            return list(self._def_index.get(symbol, []))

    def find_references(self, symbol: str) -> list[SymbolLocation]:
        with self._lock:
            return list(self._ref_index.get(symbol, []))

    def semantic_search(self, query: str, top_k: int = 5) -> list[tuple[str, float]]:
        q_vec = _tokenize_for_embedding(query)
        with self._lock:
            scored = [
                (rel_path, _cosine_similarity(q_vec, vec))
                for rel_path, vec in self._embeddings_by_file.items()
            ]
            scored = [item for item in scored if item[1] > 0.0]
            scored.sort(key=lambda x: x[1], reverse=True)
            return scored[:top_k]

    def search_tool(self, params: SymbolSearchInput) -> ToolResult:
        """Search the cached index, initializing it once on the first query."""
        self._ensure_indexed()
        if params.mode == "semantic":
            hits = self.semantic_search(params.query, top_k=params.max_results)
            return ToolResult(
                ok=True,
                output={
                    "mode": "semantic",
                    "query": params.query,
                    "results": [{"file": path, "score": round(score, 4)} for path, score in hits],
                    "count": len(hits),
                },
            )

        locs = (
            self.find_definition(params.query)
            if params.mode == "definition"
            else self.find_references(params.query)
        )
        truncated = len(locs) > params.max_results
        sliced = locs[: params.max_results]
        payload = {
            "mode": params.mode,
            "query": params.query,
            "results": [
                {"name": loc.name, "kind": loc.kind, "file": loc.file, "line": loc.line}
                for loc in sliced
            ],
            "count": len(sliced),
            "truncated": truncated,
        }
        if truncated:
            payload["total_matches"] = len(locs)
        return ToolResult(ok=True, output=payload)
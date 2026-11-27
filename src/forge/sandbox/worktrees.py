import difflib
import os
import shutil
import subprocess
import tempfile
import threading
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


@dataclass
class WorktreeInfo:
    agent_id: str
    branch_name: str
    path: Path
    task_id: Optional[str] = None


@dataclass
class MergeResult:
    ok: bool
    branch_name: str
    conflicts: list[str] = field(default_factory=list)
    message: str = ""
    details: str = ""


class _UnsafeMergeConflict(RuntimeError):
    """Raised when a textual conflict cannot be resolved without semantic judgment."""


class GitWorktreeManager:
    """Manages isolated git worktrees for parallel Implementer subagents (FR-07)."""

    def __init__(self, repo_root: Path, worktrees_base: Optional[Path] = None) -> None:
        self.repo_root = repo_root.resolve()
        self.worktrees_base = (worktrees_base or (self.repo_root / ".forge" / "worktrees")).resolve()
        self._active: dict[str, WorktreeInfo] = {}
        self._merge_lock = threading.Lock()

    def _git(self, args: list[str], cwd: Optional[Path] = None) -> subprocess.CompletedProcess:
        command = ["git"]
        if args and args[0] == "merge" and "--abort" not in args:
            command.extend(["-c", "merge.conflictStyle=diff3"])
        return subprocess.run(
            [*command, *args],
            cwd=str(cwd or self.repo_root),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )

    def _git_bytes(self, args: list[str], cwd: Optional[Path] = None) -> subprocess.CompletedProcess:
        return subprocess.run(
            ["git", *args],
            cwd=str(cwd or self.repo_root),
            capture_output=True,
            text=False,
        )

    def _unmerged_entries(self) -> dict[str, dict[int, tuple[str, str]]]:
        proc = self._git_bytes(["ls-files", "-u", "-z"])
        if proc.returncode != 0:
            raise _UnsafeMergeConflict("Could not inspect unmerged Git index stages.")
        entries: dict[str, dict[int, tuple[str, str]]] = {}
        for record in proc.stdout.split(b"\0"):
            if not record:
                continue
            try:
                metadata, raw_path = record.split(b"\t", 1)
                mode, oid, stage_text = metadata.decode("ascii").split(" ", 2)
                stage = int(stage_text)
            except (UnicodeDecodeError, ValueError) as err:
                raise _UnsafeMergeConflict("Git returned malformed unmerged index metadata.") from err
            rel = os.fsdecode(raw_path)
            entries.setdefault(rel, {})[stage] = (mode, oid)
        return entries

    def _read_blob(self, oid: str) -> bytes:
        proc = self._git_bytes(["cat-file", "blob", oid])
        if proc.returncode != 0:
            raise _UnsafeMergeConflict("Could not read a Git merge-stage blob.")
        return proc.stdout

    @staticmethod
    def _atomic_write(path: Path, data: bytes, mode: int) -> None:
        fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=".forge_merge_")
        try:
            with os.fdopen(fd, "wb") as stream:
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())
            os.chmod(tmp_name, mode)
            os.replace(tmp_name, path)
        except Exception:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise

    def _prepare_resolutions(self) -> tuple[list[tuple[Path, bytes, bytes, int, str]], list[str]]:
        entries = self._unmerged_entries()
        if not entries:
            raise _UnsafeMergeConflict("Git reported a failed merge without unmerged file stages.")
        prepared: list[tuple[Path, bytes, bytes, int, str]] = []
        details: list[str] = []
        for rel in sorted(entries):
            stages = entries[rel]
            if set(stages) != {1, 2, 3}:
                raise _UnsafeMergeConflict(f"{rel}: add/delete or rename conflict requires user judgment")
            modes = {stages[stage][0] for stage in (1, 2, 3)}
            if len(modes) != 1 or next(iter(modes)) not in {"100644", "100755"}:
                raise _UnsafeMergeConflict(f"{rel}: file mode or file-type conflict requires user judgment")
            raw_path = self.repo_root / rel
            if raw_path.is_symlink():
                raise _UnsafeMergeConflict(f"{rel}: conflicted path is a symlink")
            path = raw_path.resolve()
            try:
                path.relative_to(self.repo_root)
            except ValueError as err:
                raise _UnsafeMergeConflict(f"{rel}: conflicted path escapes the repository") from err
            if path.is_symlink() or not path.is_file():
                raise _UnsafeMergeConflict(f"{rel}: conflicted path is not a regular workspace file")
            base = self._read_blob(stages[1][1])
            ours = self._read_blob(stages[2][1])
            theirs = self._read_blob(stages[3][1])
            if any(b"\0" in blob for blob in (base, ours, theirs)):
                raise _UnsafeMergeConflict(f"{rel}: binary conflict requires user judgment")
            try:
                conflicted = path.read_bytes()
            except OSError as err:
                raise _UnsafeMergeConflict(f"{rel}: could not read conflicted workspace content") from err
            resolved, reason = self._resolve_markers(conflicted, ours, base, theirs)
            mode = int(next(iter(modes))[-3:], 8)
            prepared.append((path, conflicted, resolved, mode, rel))
            details.append(f"{rel}: {reason}")
        return prepared, details

    @staticmethod
    def _merge_nonoverlapping_hunk(base: bytes, ours: bytes, theirs: bytes) -> tuple[bytes, str]:
        """Combine line edits from both sides only when their base ranges do not overlap."""
        base_lines = base.splitlines(keepends=True)

        def edits(side: bytes) -> list[tuple[int, int, bytes]]:
            side_lines = side.splitlines(keepends=True)
            matcher = difflib.SequenceMatcher(None, base_lines, side_lines, autojunk=False)
            return [
                (start, end, b"".join(side_lines[new_start:new_end]))
                for tag, start, end, new_start, new_end in matcher.get_opcodes()
                if tag != "equal"
            ]

        def overlaps(left: tuple[int, int, bytes], right: tuple[int, int, bytes]) -> bool:
            left_start, left_end, _ = left
            right_start, right_end, _ = right
            left_insert = left_start == left_end
            right_insert = right_start == right_end
            if left_insert and right_insert:
                return left_start == right_start
            if left_insert:
                return right_start < left_start < right_end
            if right_insert:
                return left_start < right_start < left_end
            return max(left_start, right_start) < min(left_end, right_end)

        ours_edits = edits(ours)
        theirs_edits = [edit for edit in edits(theirs) if edit not in ours_edits]
        combined = [*ours_edits, *theirs_edits]
        for index, left in enumerate(combined):
            for right in combined[index + 1:]:
                if overlaps(left, right):
                    raise _UnsafeMergeConflict("both sides changed overlapping content differently")
        combined.sort(key=lambda edit: (edit[0], edit[0] != edit[1], edit[1]))
        output: list[bytes] = []
        cursor = 0
        for start, end, replacement in combined:
            if start < cursor:
                raise _UnsafeMergeConflict("changes could not be ordered deterministically")
            output.append(b"".join(base_lines[cursor:start]))
            output.append(replacement)
            cursor = end
        output.append(b"".join(base_lines[cursor:]))
        if not ours_edits:
            reason = "kept theirs because ours matched the merge base"
        elif not edits(theirs):
            reason = "kept ours because theirs matched the merge base"
        elif len(combined) == len(ours_edits):
            reason = "had identical changes on both sides"
        else:
            reason = "combined non-overlapping changes from both sides"
        return b"".join(output), reason

    @staticmethod
    def _resolve_markers(merged: bytes, ours: bytes, base: bytes, theirs: bytes) -> tuple[bytes, str]:
        """Resolve every conflict hunk only when a three-way comparison proves it trivial."""
        output: list[bytes] = []
        state = "text"
        hunk = 0
        ours_lines: list[bytes] = []
        base_lines: list[bytes] = []
        theirs_lines: list[bytes] = []
        saw_base = False
        reasons: list[str] = []
        markers = (b"<<<<<<<", b"|||||||", b"=======", b">>>>>>>")

        def finish_hunk() -> None:
            nonlocal hunk
            hunk += 1
            for segment in (ours_lines, base_lines, theirs_lines):
                if any(line.startswith(markers) for line in segment):
                    raise _UnsafeMergeConflict(f"conflict hunk {hunk} contains nested or ambiguous markers")
            ours_part = b"".join(ours_lines)
            base_part = b"".join(base_lines)
            theirs_part = b"".join(theirs_lines)
            if ours_part == theirs_part:
                output.append(ours_part)
                reasons.append(f"conflict hunk {hunk} had identical changes on both sides")
                return
            if not saw_base:
                raise _UnsafeMergeConflict(
                    f"conflict hunk {hunk} has no merge-base section for a safe comparison"
                )
            try:
                resolved, reason = GitWorktreeManager._merge_nonoverlapping_hunk(
                    base_part, ours_part, theirs_part
                )
            except _UnsafeMergeConflict as err:
                raise _UnsafeMergeConflict(f"conflict hunk {hunk}: {err}") from err
            output.append(resolved)
            reasons.append(f"conflict hunk {hunk} {reason}")

        for line in merged.splitlines(keepends=True):
            if state == "text":
                if line.startswith(b"<<<<<<<"):
                    state = "ours"
                    ours_lines, base_lines, theirs_lines = [], [], []
                    saw_base = False
                else:
                    output.append(line)
            elif state == "ours":
                if line.startswith(b"|||||||"):
                    state = "base"
                    saw_base = True
                elif line.startswith(b"======="):
                    state = "theirs"
                elif line.startswith((b"<<<<<<<", b">>>>>>>")):
                    raise _UnsafeMergeConflict(f"conflict hunk {hunk + 1} has malformed markers")
                else:
                    ours_lines.append(line)
            elif state == "base":
                if line.startswith(b"======="):
                    state = "theirs"
                elif line.startswith((b"<<<<<<<", b"|||||||", b">>>>>>>")):
                    raise _UnsafeMergeConflict(f"conflict hunk {hunk + 1} has malformed markers")
                else:
                    base_lines.append(line)
            else:
                if line.startswith(b">>>>>>>"):
                    finish_hunk()
                    state = "text"
                elif line.startswith((b"<<<<<<<", b"|||||||", b"=======")):
                    raise _UnsafeMergeConflict(f"conflict hunk {hunk + 1} has malformed markers")
                else:
                    theirs_lines.append(line)
        if state != "text" or hunk == 0:
            raise _UnsafeMergeConflict("conflict markers are incomplete or absent")
        return b"".join(output), "; ".join(reasons)

    def create_worktree(self, agent_id: str, base_ref: str = "HEAD") -> WorktreeInfo:
        """Create an isolated branch and git worktree for a subagent."""
        self.worktrees_base.mkdir(parents=True, exist_ok=True)
        suffix = uuid.uuid4().hex[:6]
        branch_name = f"forge/{agent_id}-{suffix}"
        wt_path = self.worktrees_base / f"{agent_id}-{suffix}"

        proc = self._git(["worktree", "add", "-b", branch_name, str(wt_path), base_ref])
        if proc.returncode != 0:
            raise RuntimeError(f"Failed to create git worktree: {proc.stderr.strip()}")

        info = WorktreeInfo(
            agent_id=agent_id,
            branch_name=branch_name,
            path=wt_path,
            task_id=agent_id,
        )
        self._active[info.task_id or info.branch_name] = info
        return info

    def commit_worktree(self, info: WorktreeInfo, message: str) -> bool:
        """Stage and commit all changes inside a subagent's worktree. Returns False if nothing to commit."""
        status = self._git(["status", "--porcelain"], cwd=info.path)
        if not status.stdout.strip():
            return False

        add_proc = self._git(["add", "-A"], cwd=info.path)
        if add_proc.returncode != 0:
            raise RuntimeError(f"git add failed: {add_proc.stderr.strip()}")

        commit_proc = self._git(["commit", "-m", message], cwd=info.path)
        if commit_proc.returncode != 0:
            raise RuntimeError(f"git commit failed: {commit_proc.stderr.strip()}")
        return True

    def merge_worktree(self, info: WorktreeInfo) -> MergeResult:
        """Merge a branch, resolving only conflicts proved trivial by Git's three stages."""
        with self._merge_lock:
            merge_head = self._git(["rev-parse", "--verify", "--quiet", "MERGE_HEAD"])
            if merge_head.returncode == 0:
                existing = self._git(["diff", "--name-only", "-z", "--diff-filter=U"])
                existing_conflicts = [path for path in existing.stdout.split("\0") if path]
                return MergeResult(
                    ok=False,
                    branch_name=info.branch_name,
                    conflicts=existing_conflicts,
                    message="Merge blocked: repository already has an unresolved merge.",
                    details="The existing merge state was inspected and left untouched.",
                )

            proc = self._git([
                "merge", "--no-ff",
                "-m", f"Merge {info.branch_name}", info.branch_name,
            ])
            if proc.returncode == 0:
                return MergeResult(
                    ok=True,
                    branch_name=info.branch_name,
                    message=f"Merged {info.branch_name} cleanly.",
                )

            diff_proc = self._git(["diff", "--name-only", "-z", "--diff-filter=U"])
            if diff_proc.returncode != 0:
                return MergeResult(
                    ok=False,
                    branch_name=info.branch_name,
                    message=f"Merge failed for {info.branch_name}: could not inspect conflicts.",
                    details="\n".join(
                        text.strip()
                        for text in (proc.stdout, proc.stderr, diff_proc.stdout, diff_proc.stderr)
                        if text.strip()
                    ),
                )
            conflicts = [path for path in diff_proc.stdout.split("\0") if path]
            if not conflicts:
                merge_head = self._git(["rev-parse", "--verify", "--quiet", "MERGE_HEAD"])
                if merge_head.returncode != 0:
                    return MergeResult(
                        ok=False,
                        branch_name=info.branch_name,
                        message=f"Merge failed for {info.branch_name}; no conflict files were produced.",
                        details="\n".join(
                            text.strip() for text in (proc.stdout, proc.stderr) if text.strip()
                        ),
                    )
            resolution_error = ""
            try:
                prepared, resolution_details = self._prepare_resolutions()
                for path, original, _, _, _ in prepared:
                    if path.read_bytes() != original:
                        raise _UnsafeMergeConflict(
                            f"{path.name}: workspace content changed during conflict inspection"
                        )
                for path, _, resolved, mode, _ in prepared:
                    self._atomic_write(path, resolved, mode)
                for _, _, _, _, rel in prepared:
                    add_proc = self._git(["add", "--", rel])
                    if add_proc.returncode != 0:
                        raise _UnsafeMergeConflict(f"{rel}: could not stage the deterministic resolution")
                if self._unmerged_entries():
                    raise _UnsafeMergeConflict("Git still reports unmerged stages after resolution")
                commit_proc = self._git(["commit", "--no-edit"])
                if commit_proc.returncode != 0:
                    raise _UnsafeMergeConflict("Git could not commit the deterministic resolution")
                return MergeResult(
                    ok=True,
                    branch_name=info.branch_name,
                    message=(
                        f"Merged {info.branch_name} after resolving "
                        f"{len(prepared)} trivial conflict file(s)."
                    ),
                    details="\n".join(resolution_details),
                )
            except Exception as err:
                resolution_error = f"{type(err).__name__}: {err}"

            abort_proc = self._git(["merge", "--abort"])
            details = "\n".join(
                text.strip()
                for text in (
                    proc.stdout,
                    proc.stderr,
                    resolution_error,
                    abort_proc.stdout,
                    abort_proc.stderr,
                )
                if text.strip()
            )
            conflict_summary = ", ".join(conflicts) if conflicts else "unknown files"
            return MergeResult(
                ok=False,
                branch_name=info.branch_name,
                conflicts=conflicts,
                message=f"Merge conflict in {info.branch_name}: {conflict_summary}",
                details=details,
            )

    def cleanup_worktree(self, info: WorktreeInfo, delete_branch: bool = True) -> None:
        """Remove a worktree directory and optionally delete its temporary branch."""
        self._git(["worktree", "remove", "--force", str(info.path)])
        if info.path.exists():
            shutil.rmtree(info.path, ignore_errors=True)
        if delete_branch:
            self._git(["branch", "-D", info.branch_name])
        self._active.pop(info.task_id or info.branch_name, None)
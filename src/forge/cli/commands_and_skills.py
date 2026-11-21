from dataclasses import dataclass
from pathlib import Path
from typing import Optional
import yaml


@dataclass
class SkillMetadata:
    name: str
    description: str
    triggers: list[str]
    path: Path


class SlashCommandManager:
    """Loads custom slash commands from .forge/commands/*.md and expands $ARGUMENTS (FR-16)."""

    def __init__(self, commands_dir: Path) -> None:
        self.commands_dir = commands_dir.resolve()

    def list_commands(self) -> list[str]:
        if not self.commands_dir.is_dir():
            return []
        return sorted(p.stem for p in self.commands_dir.glob("*.md"))

    def expand(self, user_input: str) -> Optional[str]:
        """
        If `user_input` starts with `/<command_name>`, load the matching Markdown template
        and substitute `$ARGUMENTS`. Returns None if not a registered slash command.
        """
        stripped = user_input.strip()
        if not stripped.startswith("/"):
            return None

        parts = stripped[1:].split(maxsplit=1)
        cmd_name = parts[0]
        arguments = parts[1].strip() if len(parts) > 1 else ""

        cmd_file = self.commands_dir / f"{cmd_name}.md"
        if not cmd_file.is_file():
            return None

        template = cmd_file.read_text(encoding="utf-8")
        return template.replace("$ARGUMENTS", arguments).strip()


class LazySkillRegistry:
    """Indexes skill metadata upfront and lazily loads full skill bodies on demand (FR-16)."""

    def __init__(self, skills_dir: Path) -> None:
        self.skills_dir = skills_dir.resolve()
        self._index: dict[str, SkillMetadata] = {}
        self._loaded_bodies: dict[str, str] = {}
        self.refresh()

    def refresh(self) -> None:
        self._index.clear()
        if not self.skills_dir.is_dir():
            return

        for md_file in sorted(self.skills_dir.glob("*.md")):
            raw = md_file.read_text(encoding="utf-8")
            if not raw.startswith("---"):
                continue
            parts = raw.split("---", 2)
            if len(parts) < 3:
                continue
            meta = yaml.safe_load(parts[1]) or {}
            name = meta.get("name", md_file.stem)
            self._index[name] = SkillMetadata(
                name=name,
                description=meta.get("description", ""),
                triggers=[str(t).lower() for t in meta.get("triggers", [])],
                path=md_file,
            )

    def get_index_prompt(self) -> str:
        """Return a compact metadata-only index for the system prompt (no bodies loaded)."""
        if not self._index:
            return ""
        lines = ["Available Skills (load on demand):"]
        for meta in self._index.values():
            lines.append(f"- {meta.name}: {meta.description}")
        return "\n".join(lines)

    def is_loaded(self, skill_name: str) -> bool:
        return skill_name in self._loaded_bodies

    def match_triggers(self, query: str) -> list[str]:
        q_lower = query.lower()
        return [
            meta.name
            for meta in self._index.values()
            if any(trig in q_lower for trig in meta.triggers)
        ]

    def load_skill(self, skill_name: str) -> str:
        """Lazily read and cache the full Markdown body of a skill."""
        if skill_name in self._loaded_bodies:
            return self._loaded_bodies[skill_name]

        meta = self._index.get(skill_name)
        if meta is None:
            raise KeyError(f"Unknown skill: '{skill_name}'")

        raw = meta.path.read_text(encoding="utf-8")
        parts = raw.split("---", 2)
        body = parts[2].strip() if len(parts) >= 3 else raw.strip()
        self._loaded_bodies[skill_name] = body
        return body
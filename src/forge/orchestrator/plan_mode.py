import json
import os
import re
import tempfile
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Literal, Optional

from pydantic import BaseModel, Field, model_validator

from forge.policy.permissions import PermissionEngine, PermissionMode
from forge.tools.search_tools import SearchAndTodoToolSet, TodoItem, TodoWriteInput


PhaseStatus = Literal["pending", "in_progress", "completed"]


def _phase_header(line: str) -> Optional[tuple[int, str]]:
    normalized = re.sub(
        r"^\s*(?:[-*+]\s+|\d+[.)]\s+)?(?:#{1,6}\s*)?",
        "",
        line,
    ).strip().strip("*").strip()
    match = re.match(
        r"^Phase\s+(\d+)\b\s*(?:[:\-–—]\s*(.*))?$",
        normalized,
        flags=re.IGNORECASE,
    )
    if match is None:
        return None
    number = int(match.group(1))
    title = (match.group(2) or "").strip().strip("*").strip()
    return number, title or f"Phase {number}"


def _split_phase_labeled_steps(steps: list["PlanStep"]) -> Optional[list["PlanPhase"]]:
    grouped: dict[int, dict[str, Any]] = {}
    current_number: Optional[int] = None
    preamble_steps: list[str] = []
    for step in steps:
        for line in step.description.splitlines() or [step.description]:
            header = _phase_header(line)
            if header is not None:
                current_number, title = header
                entry = grouped.setdefault(
                    current_number,
                    {"title": title, "steps": []},
                )
                if title != f"Phase {current_number}":
                    entry["title"] = title
                continue
            description = re.sub(r"^\s*(?:[-*+]\s+|\d+[.)]\s+)", "", line).strip()
            if not description or description.casefold() in {"steps", "steps:"}:
                continue
            if current_number is None:
                preamble_steps.append(description)
            else:
                grouped[current_number]["steps"].append(description)

    if not grouped:
        return None
    first_phase = min(grouped)
    grouped[first_phase]["steps"][:0] = preamble_steps
    phases = []
    for number, entry in sorted(grouped.items()):
        phase_steps = entry["steps"] or [entry["title"]]
        phases.append(
            PlanPhase(
                id=str(number),
                number=number,
                title=entry["title"],
                steps=[
                    PlanStep(id=str(index), description=description)
                    for index, description in enumerate(phase_steps, start=1)
                ],
            )
        )
    return phases


class PlanAction(str, Enum):
    APPROVE = "approve"
    EDIT = "edit"
    REJECT = "reject"


class PlanStep(BaseModel):
    id: str = ""
    description: str

    @model_validator(mode="before")
    @classmethod
    def normalize_step(cls, value: Any) -> Any:
        if isinstance(value, str):
            return {"description": value}
        if isinstance(value, dict):
            normalized = dict(value)
            if not normalized.get("id"):
                normalized["id"] = normalized.get("number", "")
            description = str(
                normalized.get("description")
                or normalized.get("task")
                or normalized.get("text")
                or normalized.get("title")
                or ""
            )
            phase_heading = _phase_header(str(normalized.get("title") or ""))
            phase_id_match = re.fullmatch(
                r"phase[\s_-]*(\d+)",
                str(normalized.get("id") or ""),
                flags=re.IGNORECASE,
            )
            if phase_heading is None and phase_id_match is not None:
                number = int(phase_id_match.group(1))
                title = str(normalized.get("title") or "").strip()
                phase_heading = (number, title or f"Phase {number}")
            if phase_heading is not None and _phase_header(description.splitlines()[0]) is None:
                number, title = phase_heading
                description = f"Phase {number}: {title}\n{description}".rstrip()
            normalized["description"] = description
            return normalized
        return value


class PlanPhase(BaseModel):
    id: str = ""
    number: Optional[int] = None
    title: str = ""
    steps: list[PlanStep] = Field(..., min_length=1)

    @model_validator(mode="before")
    @classmethod
    def normalize_phase(cls, value: Any) -> Any:
        if not isinstance(value, dict):
            return value
        normalized = dict(value)
        identifier = normalized.get("id", normalized.get("number", ""))
        normalized["id"] = str(identifier) if identifier != "" else ""
        if normalized.get("number") is None and str(identifier).isdigit():
            normalized["number"] = int(identifier)
        if not normalized.get("title"):
            normalized["title"] = f"Phase {identifier}" if identifier != "" else ""
        return normalized

    @model_validator(mode="after")
    def assign_step_ids(self) -> "PlanPhase":
        for index, step in enumerate(self.steps, start=1):
            if not step.id:
                step.id = str(index)
        return self


class ExecutionPlan(BaseModel):
    goal: str
    summary: str
    steps: list[PlanStep] = Field(default_factory=list)
    phases: list[PlanPhase] = Field(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def normalize_plan(cls, value: Any) -> Any:
        if not isinstance(value, dict):
            return value
        normalized = dict(value)
        normalized.setdefault("goal", normalized.get("objective") or "Execute the proposed plan")
        normalized.setdefault("summary", normalized.get("description") or normalized["goal"])
        if "steps" not in normalized and "tasks" in normalized:
            normalized["steps"] = normalized["tasks"]
        return normalized

    @model_validator(mode="after")
    def normalize_phases_and_steps(self) -> "ExecutionPlan":
        explicit_phases = bool(self.phases)
        split_phases = False
        if not self.phases:
            if not self.steps:
                raise ValueError("An execution plan must include steps or phases.")
            parsed_phases = _split_phase_labeled_steps(self.steps)
            if parsed_phases:
                self.phases = parsed_phases
                split_phases = True
            else:
                self.phases = [
                    PlanPhase(id="1", number=1, title="Plan", steps=self.steps)
                ]
        elif len(self.phases) == 1:
            parsed_phases = _split_phase_labeled_steps(self.phases[0].steps)
            if parsed_phases:
                self.phases = parsed_phases
                split_phases = True
        for index, phase in enumerate(self.phases, start=1):
            if not phase.id:
                phase.id = str(phase.number or index)
            if phase.number is None and phase.id.isdigit():
                phase.number = int(phase.id)
            if not phase.title:
                phase.title = f"Phase {phase.number or index}"
        if not self.steps or explicit_phases or split_phases:
            self.steps = [
                PlanStep(
                    id=f"{phase.id}.{step.id}",
                    description=step.description,
                )
                for phase in self.phases
                for step in phase.steps
            ]
        if not self.steps:
            raise ValueError("An execution plan must include at least one step.")
        return self


class PlanReviewResult(BaseModel):
    action: PlanAction
    edited_plan: Optional[ExecutionPlan] = None
    reason: Optional[str] = None


class PlanModeController:
    """Manages read-only exploration, plan approval/edit/reject, and live to-do conversion (FR-05)."""

    def __init__(
        self,
        policy_engine: PermissionEngine,
        todo_tools: SearchAndTodoToolSet,
        execution_mode: PermissionMode = PermissionMode.ASK,
    ) -> None:
        self.policy_engine = policy_engine
        self.todo_tools = todo_tools
        self.execution_mode = execution_mode
        self.active_plan: Optional[ExecutionPlan] = None
        self.phase_statuses: dict[str, PhaseStatus] = {}
        self.state_path: Optional[Path] = None

    def set_state_path(self, path: Path) -> None:
        self.state_path = path
        self.active_plan = None
        self.phase_statuses = {}
        if not path.is_file():
            return
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            self._load_state_payload(payload)
        except (AttributeError, KeyError, OSError, TypeError, ValueError, json.JSONDecodeError) as error:
            raise ValueError(f"Unable to load saved execution plan from {path}: {error}") from error

    def _load_state_payload(self, payload: Any) -> None:
        if not isinstance(payload, dict):
            raise ValueError("Saved plan state must be a JSON object.")
        self.active_plan = None
        self.phase_statuses = {}
        if payload.get("plan") is None:
            return
        self.active_plan = ExecutionPlan.model_validate(payload["plan"])
        statuses = payload.get("phase_statuses", {})
        if not isinstance(statuses, dict):
            raise ValueError("Saved phase statuses must be a JSON object.")
        valid_ids = {phase.id for phase in self.active_plan.phases}
        self.phase_statuses = {
            phase_id: status
            for phase_id, status in statuses.items()
            if phase_id in valid_ids
            and status in {"pending", "in_progress", "completed"}
        }
        for phase in self.active_plan.phases:
            self.phase_statuses.setdefault(phase.id, "pending")

    def checkpoint_state(self) -> dict[str, Any]:
        return {
            "plan": self.active_plan.model_dump(mode="json") if self.active_plan else None,
            "phase_statuses": dict(self.phase_statuses),
            "todos": [todo.model_dump(mode="json") for todo in self.todo_tools.get_todos()],
        }

    def restore_checkpoint_state(self, payload: Optional[dict[str, Any]]) -> None:
        state = payload or {"plan": None, "phase_statuses": {}, "todos": []}
        try:
            self._load_state_payload(state)
            saved_todos = state.get("todos", [])
            if not isinstance(saved_todos, list):
                raise ValueError("Saved plan todos must be a JSON array.")
            todos = [TodoItem.model_validate(todo) for todo in saved_todos]
        except (AttributeError, KeyError, TypeError, ValueError) as error:
            raise ValueError(f"Unable to restore checkpoint plan state: {error}") from error
        self.todo_tools.todo_write(TodoWriteInput(todos=todos))
        self._save_state()

    def _save_state(self) -> None:
        if self.state_path is None:
            return
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "plan": self.active_plan.model_dump(mode="json") if self.active_plan else None,
            "phase_statuses": self.phase_statuses,
        }
        fd, tmp_path = tempfile.mkstemp(
            dir=self.state_path.parent,
            prefix=".forge_plan_",
            text=True,
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
                json.dump(payload, handle, ensure_ascii=False, indent=2)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_path, self.state_path)
        except Exception:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)
            raise

    def enter_plan_mode(self) -> None:
        """Lock the permission engine into read-only plan mode."""
        self.policy_engine.mode = PermissionMode.PLAN

    def submit_plan(
        self,
        plan: ExecutionPlan,
        review_callback: Callable[[ExecutionPlan], PlanReviewResult],
    ) -> PlanReviewResult:
        """Present the plan to the user for approve / edit / reject before any writes occur."""
        review = review_callback(plan)

        if review.action == PlanAction.REJECT:
            self.active_plan = None
            self.phase_statuses = {}
            if self.todo_tools.get_todos():
                self.todo_tools.todo_write(TodoWriteInput(todos=[]))
            self._save_state()
            return review

        final_plan = review.edited_plan if (review.action == PlanAction.EDIT and review.edited_plan) else plan
        self.active_plan = final_plan
        self.phase_statuses = {
            phase.id: "pending" for phase in final_plan.phases
        }

        todos = [
            TodoItem(id=step.id, content=step.description, status="pending")
            for step in final_plan.steps
        ]
        self.todo_tools.todo_write(TodoWriteInput(todos=todos))
        self._save_state()

        self.policy_engine.mode = self.execution_mode
        return PlanReviewResult(action=review.action, edited_plan=final_plan)

    def phase_status(self, phase_id: str) -> PhaseStatus:
        return self.phase_statuses.get(phase_id, "pending")

    def set_phase_status(self, phase_id: str, status: PhaseStatus) -> None:
        if self.active_plan is None or phase_id not in {
            phase.id for phase in self.active_plan.phases
        }:
            raise ValueError(f"Unknown plan phase '{phase_id}'.")
        self.phase_statuses[phase_id] = status
        phase = next(
            phase for phase in self.active_plan.phases if phase.id == phase_id
        )
        flat_step_ids = {step.id for step in self.active_plan.steps}
        phase_todo_ids = {
            f"{phase.id}.{step.id}"
            if f"{phase.id}.{step.id}" in flat_step_ids
            else step.id
            for step in phase.steps
        }
        todo_status = "completed" if status == "completed" else status
        todos = [
            todo.model_copy(update={"status": todo_status})
            if todo.id in phase_todo_ids
            else todo
            for todo in self.todo_tools.get_todos()
        ]
        self.todo_tools.todo_write(TodoWriteInput(todos=todos))
        self._save_state()

    def mark_all_completed(self) -> bool:
        """Mark active plan phases and any pending/in_progress todos as completed."""
        changed = False
        if self.active_plan is not None:
            for phase in self.active_plan.phases:
                if self.phase_statuses.get(phase.id) != "completed":
                    self.phase_statuses[phase.id] = "completed"
                    changed = True
            if changed:
                self._save_state()

        existing_todos = self.todo_tools.get_todos()
        if any(todo.status != "completed" for todo in existing_todos):
            updated = [
                todo.model_copy(update={"status": "completed"})
                if todo.status != "completed"
                else todo
                for todo in existing_todos
            ]
            self.todo_tools.todo_write(TodoWriteInput(todos=updated))
            changed = True
        return changed
from enum import Enum
from typing import Callable, Optional
from pydantic import BaseModel, Field
from forge.policy.permissions import PermissionEngine, PermissionMode
from forge.tools.search_tools import SearchAndTodoToolSet, TodoItem, TodoWriteInput


class PlanAction(str, Enum):
    APPROVE = "approve"
    EDIT = "edit"
    REJECT = "reject"


class PlanStep(BaseModel):
    id: str
    description: str


class ExecutionPlan(BaseModel):
    goal: str
    summary: str
    steps: list[PlanStep] = Field(..., min_length=1)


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
            return review

        final_plan = review.edited_plan if (review.action == PlanAction.EDIT and review.edited_plan) else plan
        self.active_plan = final_plan

        # Convert approved plan into a tracked live to-do list
        todos = [
            TodoItem(id=step.id, content=step.description, status="pending")
            for step in final_plan.steps
        ]
        self.todo_tools.todo_write(TodoWriteInput(todos=todos))

        # Unlock execution permission mode
        self.policy_engine.mode = self.execution_mode
        return PlanReviewResult(action=review.action, edited_plan=final_plan)
from __future__ import annotations

import json
import warnings
from dataclasses import asdict
from functools import partial
from typing import TYPE_CHECKING, Any, Callable, Mapping, Optional

warnings.filterwarnings("ignore", category=DeprecationWarning, module=r"^crewai\.")

from crewai import Agent, BaseLLM, Crew, Flow, Process, Task
from crewai.crews.crew_output import CrewOutput
from crewai.flow.dsl import listen, start
from crewai.tasks.task_output import TaskOutput
from crewai.types.usage_metrics import UsageMetrics
from pydantic import PrivateAttr

if TYPE_CHECKING:
    from forge.orchestrator.loop import LoopLimits, LoopRunResult
    from forge.runtime import ForgeRuntime


class ForgeManagedLLM(BaseLLM):
    """Fail-closed CrewAI model handle; FORGE's ModelRouter owns every real call."""

    model: str = "forge-managed"
    llm_type: str = "forge-managed"
    provider: str = "forge"

    def call(self, messages: Any, **kwargs: Any) -> str:
        raise RuntimeError(
            "Direct CrewAI model execution is disabled. "
            "Use ForgeRuntime so ModelRouter, permissions, and budgets remain authoritative."
        )

    async def acall(self, messages: Any, **kwargs: Any) -> str:
        raise RuntimeError(
            "Direct CrewAI model execution is disabled. "
            "Use ForgeRuntime so ModelRouter, permissions, and budgets remain authoritative."
        )


class ForgeCrew(Crew):
    """CrewAI Crew whose kickoff boundary delegates to a FORGE-owned phase executor."""

    _phase_executor: Callable[[dict[str, Any]], Any] = PrivateAttr()
    phase_name: str = "execute"

    def __init__(
        self,
        *,
        phase_executor: Callable[[dict[str, Any]], Any],
        **data: Any,
    ) -> None:
        super().__init__(**data)
        self._phase_executor = phase_executor

    def kickoff(
        self,
        inputs: Optional[dict[str, Any]] = None,
        input_files: Optional[dict[str, Any]] = None,
        from_checkpoint: Any = None,
    ) -> CrewOutput:
        if input_files:
            raise ValueError("FORGE-managed Crews do not accept CrewAI input files.")
        if from_checkpoint is not None:
            raise ValueError("FORGE checkpoints must be resumed through ForgeRuntime.resume().")
        value = self._phase_executor(dict(inputs or {}))
        if isinstance(value, LoopRunResult):
            payload = asdict(value)
            raw = value.final_message
            total_tokens = value.total_tokens
            successful_requests = value.turns_used
        elif isinstance(value, dict):
            payload = dict(value)
            raw = json.dumps(payload, sort_keys=True, default=str)
            total_tokens = int(payload.get("total_tokens", 0) or 0)
            successful_requests = int(payload.get("turns_used", 0) or 0)
        else:
            raise TypeError("FORGE phase executors must return LoopRunResult or dict values.")
        task_outputs = [
            TaskOutput(
                description=task.description,
                name=task.name,
                expected_output=task.expected_output,
                raw=raw,
                json_dict=payload,
                agent=task.agent.role if task.agent is not None else "FORGE",
            )
            for task in self.tasks
        ]
        return CrewOutput(
            raw=raw,
            json_dict=payload,
            tasks_output=task_outputs,
            token_usage=UsageMetrics(
                total_tokens=total_tokens,
                successful_requests=successful_requests,
            ),
        )

    async def kickoff_async(
        self,
        inputs: Optional[dict[str, Any]] = None,
        input_files: Optional[dict[str, Any]] = None,
        from_checkpoint: Any = None,
    ) -> CrewOutput:
        return self.kickoff(
            inputs=inputs,
            input_files=input_files,
            from_checkpoint=from_checkpoint,
        )


class CrewAIBackbone:
    """Build and run CrewAI phase metadata without replacing FORGE's execution engine."""

    PHASES = ("prepare", "execute", "verify")

    def __init__(
        self,
        runtime: ForgeRuntime,
        phase_executors: Optional[Mapping[str, Callable[[dict[str, Any]], Any]]] = None,
    ) -> None:
        self.runtime = runtime
        self.phase_executors = dict(phase_executors or {})

    @staticmethod
    def kickoff_inputs(
        goal: str,
        limits: Optional[LoopLimits] = None,
        resume_session_id: Optional[str] = None,
        auto_verify: Optional[bool] = None,
        initial_messages: Optional[list[dict[str, Any]]] = None,
    ) -> dict[str, Any]:
        return {
            "goal": goal,
            "limits": limits.model_dump() if limits is not None else None,
            "resume_session_id": resume_session_id,
            "auto_verify": auto_verify,
            "initial_messages": list(initial_messages or []),
        }

    def build_crew(self, phase: str, goal: str) -> ForgeCrew:
        if phase not in self.PHASES:
            raise ValueError(f"Unknown CrewAI phase '{phase}'. Expected one of {self.PHASES}.")
        managed_llm = ForgeManagedLLM(model="forge-managed", provider="forge")
        coordinator = Agent(
            role=f"FORGE {phase.title()} Coordinator",
            goal=f"Coordinate the {phase} phase for: {goal}",
            backstory="Defines phase boundaries and delegates no external actions.",
            llm=managed_llm,
            tools=[],
            allow_delegation=False,
            memory=False,
            max_iter=1,
        )
        specialist = Agent(
            role=f"FORGE {phase.title()} Specialist",
            goal=f"Supply phase-specific engineering metadata for: {goal}",
            backstory="Operates only through the FORGE runtime and its policy engine.",
            llm=managed_llm,
            tools=[],
            allow_delegation=False,
            memory=False,
            max_iter=1,
        )
        analysis = Task(
            name=f"{phase}_analysis",
            description=f"Describe the {phase} phase objective and safety boundary.",
            expected_output="A concise phase plan with explicit FORGE ownership.",
            agent=coordinator,
            tools=[],
        )
        delivery = Task(
            name=f"{phase}_delivery",
            description=f"Record the {phase} phase outcome through the FORGE executor.",
            expected_output="A structured, evidence-backed phase result.",
            agent=specialist,
            context=[analysis],
            tools=[],
        )
        return ForgeCrew(
            name=f"forge-{phase}",
            agents=[coordinator, specialist],
            tasks=[analysis, delivery],
            process=Process.sequential,
            memory=False,
            planning=False,
            cache=False,
            share_crew=False,
            output_log_file=False,
            tracing=False,
            phase_name=phase,
            phase_executor=partial(self._run_phase, phase),
        )

    def build_flow(self) -> ForgeFlow:
        return ForgeFlow(self)

    def run(
        self,
        goal: str,
        limits: Optional[LoopLimits] = None,
        resume_session_id: Optional[str] = None,
        auto_verify: Optional[bool] = None,
        initial_messages: Optional[list[dict[str, Any]]] = None,
    ) -> dict[str, Any]:
        return self.build_flow().kickoff(
            inputs=self.kickoff_inputs(
                goal,
                limits,
                resume_session_id,
                auto_verify,
                initial_messages,
            )
        )

    def _run_phase(self, phase: str, inputs: dict[str, Any]) -> Any:
        with self.runtime.telemetry.start_span(
            "crewai.crew",
            {"phase": phase, "backbone": "crewai", "executor": "forge"},
        ):
            executor = self.phase_executors.get(phase)
            if executor is not None:
                return executor(inputs)
            if phase == "prepare":
                return self._prepare(inputs)
            if phase == "execute":
                return self._execute(inputs)
            return self._verify(inputs)

    def _prepare(self, inputs: dict[str, Any]) -> dict[str, Any]:
        goal = self._goal(inputs)
        self.runtime._active_goal = goal
        self.runtime.transcript.record(
            "crewai_phase",
            {"phase": "prepare", "goal": goal, "session_id": self.runtime.session_id},
        )
        return {"status": "prepared", "goal": goal, "session_id": self.runtime.session_id}

    def _execute(self, inputs: dict[str, Any]) -> LoopRunResult:
        from forge.orchestrator.loop import LoopLimits

        goal = self._goal(inputs)
        raw_limits = inputs.get("limits")
        limits = LoopLimits.model_validate(raw_limits) if raw_limits else None
        return self.runtime.run(
            goal,
            limits=limits,
            resume_session_id=inputs.get("resume_session_id"),
            auto_verify=inputs.get("auto_verify"),
            initial_messages=inputs.get("initial_messages") or None,
        )

    def _verify(self, inputs: dict[str, Any]) -> dict[str, Any]:
        report = self.runtime.last_verification_report
        if report is None:
            return {"status": "not_run", "passed": None, "evidence": None}
        return {
            "status": "passed" if report.passed else "failed",
            "passed": report.passed,
            "iterations": report.iterations,
            "evidence": report.format_evidence_report(),
            "outcomes": asdict(report),
        }

    @staticmethod
    def _goal(inputs: dict[str, Any]) -> str:
        goal = str(inputs.get("goal") or "").strip()
        if not goal:
            raise ValueError("CrewAI flow requires a non-empty goal.")
        return goal


class ForgeFlow(Flow):
    """CrewAI Flow sequencing prepare, execute, and verify around one FORGE run."""

    _backbone: CrewAIBackbone = PrivateAttr()

    def __init__(self, backbone: CrewAIBackbone) -> None:
        super().__init__(
            name="forge-crewai-backbone",
            initial_state={
                "goal": "",
                "phase_order": list(CrewAIBackbone.PHASES),
                "phase_results": {},
                "result": None,
                "verification": None,
                "status": "pending",
                "limits": None,
                "resume_session_id": None,
                "auto_verify": None,
                "initial_messages": [],
            },
            tracing=False,
            suppress_flow_events=True,
        )
        self._backbone = backbone

    def _kickoff_phase(self, phase: str) -> dict[str, Any]:
        goal = CrewAIBackbone._goal(self.state)
        crew = self._backbone.build_crew(phase, goal)
        inputs = {
            key: self.state.get(key)
            for key in (
                "goal",
                "limits",
                "resume_session_id",
                "auto_verify",
                "initial_messages",
            )
        }
        output = crew.kickoff(inputs=inputs)
        payload = dict(output.json_dict or {})
        self.state["phase_results"][phase] = payload
        return payload

    @start()
    def prepare(self) -> dict[str, Any]:
        payload = self._kickoff_phase("prepare")
        self.state["status"] = payload["status"]
        return payload

    @listen(prepare)
    def execute(self) -> dict[str, Any]:
        payload = self._kickoff_phase("execute")
        self.state["result"] = payload
        self.state["status"] = payload["status"]
        return payload

    @listen(execute)
    def verify(self) -> dict[str, Any]:
        payload = self._kickoff_phase("verify")
        self.state["verification"] = payload
        result = self.state["result"] or {}
        if result.get("status") == "completed" and payload.get("status") == "failed":
            self.state["status"] = "verification_failed"
        else:
            self.state["status"] = str(result.get("status") or payload["status"])
        return dict(self.state)


# Imported after class definitions to keep runtime annotations lazy at module import.
from forge.orchestrator.loop import LoopRunResult  # noqa: E402

__all__ = ["CrewAIBackbone", "ForgeCrew", "ForgeFlow", "ForgeManagedLLM"]

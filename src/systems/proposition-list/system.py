"""Database proposition learning with immediate verification and revision."""

from __future__ import annotations

from dataclasses import asdict
from datetime import datetime
import json
from pathlib import Path
from typing import Any
from uuid import uuid4

from pydantic import BaseModel

from ...interface import (
    ContinualLearningSystem,
    Observation,
    Query,
    Response,
    observation_marks_instance_complete,
)
from ...registry import register_system
from ...tasks.database_exploration.task import DatabaseAction
from ...usage import UsageEvent
from ..utils import (
    completion_with_structured_output,
    count_tokens,
    get_structured_output_evidence,
    resolve_context_token_limit,
)
from ..utils.local_trace import (
    _build_local_trace_response,
    _infer_task_name,
    _json_safe,
    _local_trace_scope_and_prefix,
    _safe_path_segment,
    _write_pretty_local_trace_files,
)
from .models import (
    AddProposal,
    ExperienceRecord,
    NoopProposal,
    PendingVerification,
    ProposerPlan,
    ReviewProposal,
    ValidatorBatch,
)
from .prompts import build_system_prompts
from ..utils.sql_guard import validate_read_only_sql
from .stores import PropositionStore, StoreGuardError


@register_system("proposition-list")
class PropositionListSystem(ContinualLearningSystem):
    """Immediate proposition editing with raw history and ephemeral evidence."""

    supported_tasks = ("database_exploration",)
    supports_baseline = True
    parallel_safe = True

    def __init__(
        self,
        model: str = "openai/gpt-5",
        proposer_model: str = "",
        validator_model: str = "",
        context_token_limit: int | None = 120_000,
        max_tokens: int = 40_000,
        system_prompt: str = "",
        name: str = "proposition-list",
        reserve_tokens: int = 1000,
        max_claim_mutations: int = 5,
        max_history_instances: int = 30,
        reasoning_effort: str = "medium",
        save_local_traces: bool = True,
        local_trace_dir: str = "scratchpad/proposition_list_traces",
    ) -> None:
        if max_tokens <= 0:
            raise ValueError("max_tokens must be positive")
        if reserve_tokens < 0:
            raise ValueError("reserve_tokens must be non-negative")
        if not 1 <= max_claim_mutations <= 5:
            raise ValueError("max_claim_mutations must be between 1 and 5")
        if max_history_instances < 0:
            raise ValueError("max_history_instances must be non-negative")
        self.model = model
        self.proposer_model = proposer_model or model
        self.validator_model = validator_model or model
        self.context_token_limit = resolve_context_token_limit(
            model, context_token_limit
        )
        if self.context_token_limit <= max_tokens + reserve_tokens:
            raise ValueError(
                "context_token_limit must exceed max_tokens + reserve_tokens"
            )
        self.max_tokens = int(max_tokens)
        self.reserve_tokens = int(reserve_tokens)
        self.system_prompt = system_prompt
        self._role_prompts = build_system_prompts()
        self._name = name
        self.max_claim_mutations = int(max_claim_mutations)
        self.max_history_instances = max_history_instances
        self.reasoning_effort = reasoning_effort
        self.save_local_traces = save_local_traces
        self.local_trace_dir = Path(local_trace_dir)
        self.proposition_store = PropositionStore()
        self.reset()

    def reset(self) -> None:
        self.proposition_store.reset()
        self.experiences: list[ExperienceRecord] = []
        self._active_experience: ExperienceRecord | None = None
        self._active_plan: ProposerPlan | None = None
        self._temporary_evidence: dict[str, dict[str, Any]] = {}
        self._pending_verification: PendingVerification | None = None
        self._proposer_done = False
        self._validator_done = False
        self._evidence_counter = 0
        self._last_action: dict[str, Any] | None = None
        self._last_query: Query | None = None
        self.interaction_count = 0
        self.evicted_experience_count = 0
        self.context_eviction_count = 0
        self.stage_failures: list[dict[str, Any]] = []
        self.plan_rejections: list[dict[str, Any]] = []
        self.usage_call_counts = {"proposer": 0, "validator": 0, "solver": 0}
        self._usage_events = []
        self._local_trace_run_id = self._new_local_trace_run_id()
        self._local_trace_task_name: str | None = None
        self._local_trace_event_counter = 0
        self._local_trace_dir: Path | None = None
        self._memory_file: Path | None = None
        self._local_trace_scope_dir = "manual"
        self._local_trace_file_prefix = ""

    @property
    def name(self) -> str:
        return self._name

    def respond(self, query: Query) -> Response:
        if query.response_schema is not DatabaseAction:
            raise ValueError("proposition-list supports only DatabaseAction queries")
        if query.instance_id is None:
            raise ValueError("proposition-list requires query.instance_id")
        self.interaction_count += 1
        self._last_query = query
        if self._local_trace_task_name is None:
            self._local_trace_task_name = _infer_task_name(
                query, "database_exploration"
            )
        if (
            self._active_experience is None
            or self._active_experience.instance_id != str(query.instance_id)
        ):
            self._start_instance(query)
        if not self._proposer_done:
            self._run_proposer(query)
        if self._pending_verification is not None:
            action = DatabaseAction(
                action="QUERY", content=self._pending_verification.sql
            )
            self._record_action(stage="verification", action=action)
            return Response(
                action=action, metadata=self._response_metadata(query, "verification")
            )
        if not self._validator_done:
            self._run_validator(query)
        action = self._solve(query)
        self._record_action(stage="solver", action=action)
        return Response(
            action=action, metadata=self._response_metadata(query, "solver")
        )

    def _start_instance(self, query: Query) -> None:
        if self._active_experience is not None:
            raise RuntimeError(
                "proposition-list received a new instance before completion"
            )
        self._clear_learning_batch()
        self._active_experience = ExperienceRecord(
            instance_id=str(query.instance_id),
            instance_index=query.instance_index,
            question=query.prompt,
        )
        self._proposer_done = False
        self._validator_done = False

    def observe(
        self, observation: Observation, next_query: Query | None = None
    ) -> None:
        if self._active_experience is None or self._last_action is None:
            return
        action = self._last_action
        self._last_action = None
        complete = observation_marks_instance_complete(observation)
        self._active_experience.trajectory.append(
            {
                "type": "observation",
                "stage": action["stage"],
                "content": observation.content,
                "instance_complete": complete,
            }
        )
        if action["stage"] == "verification":
            pending = self._pending_verification
            assert pending is not None and self._active_plan is not None
            self._temporary_evidence[pending.evidence_id] = self._evidence_record(
                pending.evidence_id,
                self._active_experience,
                action,
                observation.content,
            )
            actions = [
                item.model_copy(
                    update={"evidence_id": pending.evidence_id, "verification": None}
                )
                if item.mutation_id == pending.mutation_id
                else item
                for item in self._active_plan.actions
            ]
            self._active_plan = ProposerPlan(
                actions=actions, rationale=self._active_plan.rationale
            )
            self._pending_verification = None
            self._run_validator(self._last_query)
        if complete:
            self._active_experience.final_feedback = observation.content
            self._finish_instance()
        if next_query is not None:
            self._last_query = next_query

    def _clear_learning_batch(self) -> None:
        self._temporary_evidence.clear()
        self._active_plan = None
        self._pending_verification = None

    def _run_proposer(self, query: Query) -> None:
        histories = self._history_experiences(self.max_history_instances)
        evidence = self._historical_evidence(histories)
        payload = {
            "current_question": query.prompt,
            "queries_used": (query.metadata or {}).get("queries_used", 0),
            "query_budget": (query.metadata or {}).get("query_budget", 15),
            "maximum_claim_mutations": self.max_claim_mutations,
            "maximum_active_hypotheses": 1,
            "propositions": self.proposition_store.context(),
            "historical_evidence": evidence,
            "current_trajectory": self._current_trajectory(),
        }
        messages = self._messages_with_history(
            model=self.proposer_model,
            system_prompt=self._role_prompts["proposer"],
            payload=payload,
            max_history_instances=self.max_history_instances,
        )
        # Only provider-visible records may be cited, including after token eviction.
        visible = json.loads(messages[-1]["content"])["historical_evidence"]
        self._temporary_evidence = {item["evidence_id"]: item for item in visible}
        try:
            result = self._call_llm(
                stage="proposer",
                model=self.proposer_model,
                messages=messages,
                response_schema=ProposerPlan,
                query=query,
            )
            assert isinstance(result, ProposerPlan)
            self._active_plan = self._guard_plan(result, query)
        except Exception as exc:
            self.stage_failures.append(_failure_record("proposer", exc, query))
            self._clear_learning_batch()
            self._validator_done = True
        self._proposer_done = True
        if self._active_plan is None:
            return
        if isinstance(self._active_plan.actions[0], NoopProposal):
            self._clear_learning_batch()
            self._validator_done = True
            return
        # Release unused evidence immediately; only attachments survive this call.
        cited = {
            getattr(item, "evidence_id", None) for item in self._active_plan.actions
        }
        self._temporary_evidence = {
            key: value
            for key, value in self._temporary_evidence.items()
            if key in cited
        }
        for item in self._active_plan.actions:
            verification = getattr(item, "verification", None)
            if verification is not None:
                self._pending_verification = PendingVerification(
                    mutation_id=item.mutation_id,
                    evidence_id=self._next_evidence_id(),
                    sql=verification.sql,
                )

    def _guard_plan(self, plan: ProposerPlan, query: Query) -> ProposerPlan:
        if len(plan.actions) > self.max_claim_mutations:
            raise StoreGuardError("proposer exceeded max_claim_mutations")
        active = [
            item
            for item in plan.actions
            if getattr(item, "verification", None) is not None
        ]
        if len(active) > 1:
            raise StoreGuardError("proposer exceeded max_active_hypotheses")
        self.proposition_store.validate_targets(plan)
        for item in plan.actions:
            evidence_id = getattr(item, "evidence_id", None)
            if evidence_id is not None and evidence_id not in self._temporary_evidence:
                raise StoreGuardError(
                    "proposer cited evidence absent from its visible history"
                )
        if active:
            item = active[0]
            try:
                if _remaining_query_budget(query) <= 0:
                    raise ValueError("no query budget remained for active verification")
                safe_sql = validate_read_only_sql(item.verification.sql)
            except ValueError as exc:
                self.plan_rejections.append(
                    {"mutation_id": item.mutation_id, "reason": str(exc)}
                )
                return _without_mutation(plan, item.mutation_id)
            replacement = item.model_copy(
                update={
                    "verification": item.verification.model_copy(
                        update={"sql": safe_sql}
                    )
                }
            )
            return ProposerPlan(
                actions=[
                    replacement if other.mutation_id == item.mutation_id else other
                    for other in plan.actions
                ],
                rationale=plan.rationale,
            )
        return plan

    def _run_validator(self, query: Query | None) -> None:
        assert self._active_plan is not None
        try:
            submissions = []
            for item in self._active_plan.actions:
                if isinstance(item, NoopProposal):
                    continue
                existing = (
                    self.proposition_store.propositions[item.target_id]
                    if isinstance(item, ReviewProposal)
                    else None
                )
                submissions.append(
                    {
                        "mutation_id": item.mutation_id,
                        "action": item.action,
                        "proposition": item.proposition.model_dump()
                        if isinstance(item, AddProposal)
                        else None,
                        "existing_proposition": asdict(existing) if existing else None,
                        "rationale": item.rationale,
                        "evidence": self._temporary_evidence[item.evidence_id],
                    }
                )
            if submissions:
                messages = [
                    {"role": "system", "content": self._role_prompts["validator"]},
                    {
                        "role": "user",
                        "content": json.dumps(
                            {
                                "proposals": submissions,
                                "existing_propositions": self.proposition_store.context(),
                            },
                            ensure_ascii=False,
                            indent=2,
                        ),
                    },
                ]
                result = self._call_llm(
                    stage="validator",
                    model=self.validator_model,
                    messages=messages,
                    response_schema=ValidatorBatch,
                    query=query,
                )
                assert isinstance(result, ValidatorBatch)
                self.proposition_store.apply_batch(self._active_plan, result)
        except Exception as exc:
            self.stage_failures.append(_failure_record("validator", exc, query))
        finally:
            self._validator_done = True
            self._clear_learning_batch()
        self._write_memory_snapshot()

    def _solve(self, query: Query) -> DatabaseAction:
        payload = {
            "current_question": query.prompt,
            "queries_used": (query.metadata or {}).get("queries_used", 0),
            "query_budget": (query.metadata or {}).get("query_budget", 15),
            "remaining_query_budget": _remaining_query_budget(query),
            "propositions": self.proposition_store.context(),
            "current_trajectory": self._current_trajectory(),
        }
        prompt = self._role_prompts["solver"]
        if self.system_prompt.strip():
            prompt += "\n\n" + self.system_prompt.strip()
        messages = self._messages_with_history(
            model=self.model,
            system_prompt=prompt,
            payload=payload,
            max_history_instances=self.max_history_instances,
        )
        try:
            result = self._call_llm(
                stage="solver",
                model=self.model,
                messages=messages,
                response_schema=DatabaseAction,
                query=query,
            )
        except Exception as exc:
            self.stage_failures.append(_failure_record("solver", exc, query))
            raise RuntimeError(f"solver LLM call failed: {exc}") from exc
        assert isinstance(result, DatabaseAction)
        return result

    def _record_action(self, *, stage: str, action: DatabaseAction) -> None:
        assert self._active_experience is not None
        record = {
            "type": "action",
            "stage": stage,
            "action": action.action.strip().upper(),
            "content": action.content,
            "interaction_index": self.interaction_count,
        }
        self._active_experience.trajectory.append(record)
        self._last_action = record

    def _current_trajectory(self) -> list[dict[str, Any]]:
        assert self._active_experience is not None
        return [dict(item) for item in self._active_experience.trajectory]

    def _finish_instance(self) -> None:
        assert self._active_experience is not None
        self.experiences.append(self._active_experience)
        retained = self.max_history_instances
        while len(self.experiences) > retained:
            self.experiences.pop(0)
            self.evicted_experience_count += 1
        self._active_experience = None
        self._clear_learning_batch()
        self._proposer_done = False
        self._validator_done = False
        self._write_memory_snapshot()

    def _history_experiences(self, limit: int) -> list[ExperienceRecord]:
        return self.experiences[-limit:] if limit else []

    def _historical_evidence(
        self, histories: list[ExperienceRecord]
    ) -> list[dict[str, Any]]:
        records = []
        for experience in histories:
            if experience.final_feedback is None:
                continue
            for action, observation in zip(
                experience.trajectory, experience.trajectory[1:]
            ):
                if (
                    action.get("type") == "action"
                    and action.get("action") == "QUERY"
                    and observation.get("type") == "observation"
                ):
                    records.append(
                        self._evidence_record(
                            self._next_evidence_id(),
                            experience,
                            action,
                            observation["content"],
                        )
                    )
        return records

    @staticmethod
    def _evidence_record(
        evidence_id: str,
        experience: ExperienceRecord,
        action: dict[str, Any],
        feedback: str,
    ) -> dict[str, Any]:
        successful, error_kind = _classify_query_result(feedback)
        return {
            "evidence_id": evidence_id,
            "instance_id": experience.instance_id,
            "instance_index": experience.instance_index,
            "interaction_index": action["interaction_index"],
            "stage": action["stage"],
            "sql": action["content"],
            "query_feedback": feedback,
            "successful": successful,
            "error_kind": error_kind,
            "result_truncated": "showing first 50 rows" in feedback.lower(),
        }

    def _messages_with_history(
        self,
        *,
        model: str,
        system_prompt: str,
        payload: dict[str, Any],
        max_history_instances: int,
    ) -> list[dict[str, str]]:
        experiences = self._history_experiences(max_history_instances)
        histories = []
        for item in experiences:
            raw = asdict(item)
            raw.pop("instance_id")
            histories.append(raw)
        ids = [item.instance_id for item in experiences]
        bounded = dict(payload)
        evidence = list(payload.get("historical_evidence", []))
        while True:
            if "historical_evidence" in bounded:
                bounded["historical_evidence"] = evidence
            messages = [
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": json.dumps(
                        {"past_complete_experiences": histories, **bounded},
                        ensure_ascii=False,
                        indent=2,
                    ),
                },
            ]
            if (
                _count_message_tokens(model, messages)
                + self.reserve_tokens
                + self.max_tokens
                <= self.context_token_limit
            ):
                return messages
            if not histories:
                return messages
            histories.pop(0)
            evicted_id = ids.pop(0)
            evidence = [item for item in evidence if item["instance_id"] != evicted_id]
            self.context_eviction_count += 1

    def get_run_artifacts(self) -> dict[str, Any]:
        self._write_memory_snapshot()
        return {
            "artifact_type": "proposition_list_proposition_memory",
            "system_type": "proposition-list",
            "model": self.model,
            "proposer_model": self.proposer_model,
            "validator_model": self.validator_model,
            "max_tokens": self.max_tokens,
            "context_token_limit": self.context_token_limit,
            "reserve_tokens": self.reserve_tokens,
            "reasoning_effort": self.reasoning_effort,
            "max_claim_mutations": self.max_claim_mutations,
            "max_active_hypotheses": 1,
            "max_history_instances": self.max_history_instances,
            "max_proposer_history_instances": self.max_history_instances,
            "max_solver_history_instances": self.max_history_instances,
            "propositions": self.proposition_store.context(),
            "proposition_count": len(self.proposition_store.propositions),
            "experiences": [asdict(item) for item in self.experiences],
            "experience_count": len(self.experiences),
            "active_experience": asdict(self._active_experience)
            if self._active_experience
            else None,
            "interaction_count": self.interaction_count,
            "evicted_experience_count": self.evicted_experience_count,
            "context_eviction_count": self.context_eviction_count,
            "stage_failures": list(self.stage_failures),
            "plan_rejections": list(self.plan_rejections),
            "usage_call_counts": dict(self.usage_call_counts),
            "local_trace_dir": self._local_trace_dir.as_posix()
            if self._local_trace_dir
            else None,
            "memory_file": self._memory_file.as_posix() if self._memory_file else None,
        }

    def _response_metadata(self, query: Query, stage: str) -> dict[str, Any]:
        return {
            "system_type": "proposition-list",
            "stage": stage,
            "model": self.model,
            "proposer_model": self.proposer_model,
            "validator_model": self.validator_model,
            "max_proposer_history_instances": self.max_history_instances,
            "max_solver_history_instances": self.max_history_instances,
            "interaction_count": self.interaction_count,
            "queries_used": (query.metadata or {}).get("queries_used", 0),
            "query_budget": (query.metadata or {}).get("query_budget", 15),
            "proposition_count": len(self.proposition_store.propositions),
            "pending_verification": self._pending_verification is not None,
        }

    def _write_memory_snapshot(self) -> None:
        if not self.save_local_traces:
            return
        if self._memory_file is None:
            filename = (
                f"{self._local_trace_file_prefix}_proposition_memory.json"
                if self._local_trace_file_prefix
                else "proposition_memory.json"
            )
            self._memory_file = self._ensure_local_trace_dir() / filename
        self._memory_file.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "updated_at": datetime.now().isoformat(),
            "propositions": self.proposition_store.context(),
            "experiences": [asdict(item) for item in self.experiences],
        }
        self._memory_file.write_text(
            json.dumps(_json_safe(payload), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    def configure_local_trace_context(
        self,
        *,
        task_name: str,
        run_group_id: str,
        phase: str,
        run_index: int | None = None,
        instance_index: int | None = None,
    ) -> None:
        self._local_trace_task_name = task_name
        self._local_trace_run_id = run_group_id
        self._local_trace_event_counter = 0
        self._local_trace_dir = None
        self._memory_file = None
        self._local_trace_scope_dir, self._local_trace_file_prefix = (
            _local_trace_scope_and_prefix(
                phase=phase,
                run_index=run_index,
                instance_index=instance_index,
            )
        )

    def _call_llm(
        self,
        *,
        stage: str,
        model: str,
        messages: list[dict[str, Any]],
        response_schema: type[BaseModel],
        query: Query | None,
    ) -> BaseModel:
        stage_events: list[UsageEvent] = []

        def record_attempt(event: UsageEvent) -> None:
            metadata = dict(event.metadata or {})
            metadata.update(
                {
                    "system_type": "proposition-list",
                    "stage": stage,
                    "instance_id": query.instance_id if query else None,
                    "instance_index": query.instance_index if query else None,
                }
            )
            event.metadata = metadata
            self.record_usage_event(event)
            self.usage_call_counts[stage] += 1
            stage_events.append(event)

        try:
            result, final_usage = completion_with_structured_output(
                model=model,
                messages=messages,
                response_schema=response_schema,
                max_tokens=self.max_tokens,
                reasoning_effort=self.reasoning_effort,
                usage_callback=record_attempt,
            )
        except Exception as exc:
            self._write_local_llm_event(
                stage=stage,
                model=model,
                messages=messages,
                query=query,
                response_schema=response_schema,
                usage_events=stage_events,
                error_type=getattr(exc, "original_error_type", type(exc).__name__),
                error_message=str(exc),
                error_evidence=get_structured_output_evidence(exc),
            )
            raise
        if not stage_events:
            record_attempt(final_usage)
        self._write_local_llm_event(
            stage=stage,
            model=model,
            messages=messages,
            query=query,
            response_schema=response_schema,
            usage_events=stage_events,
            response_json=result.model_dump_json(),
        )
        return result

    def _next_evidence_id(self) -> str:
        self._evidence_counter += 1
        return f"e{self._evidence_counter:06d}"

    def _write_local_llm_event(
        self,
        *,
        stage: str,
        model: str,
        messages: list[dict[str, Any]],
        query: Query | None,
        response_schema: type[BaseModel],
        usage_events: list[UsageEvent],
        response_json: str | None = None,
        error_type: str | None = None,
        error_message: str | None = None,
        error_evidence: dict[str, Any] | None = None,
    ) -> None:
        if not self.save_local_traces:
            return
        self._local_trace_event_counter += 1
        payload = {
            "event_index": self._local_trace_event_counter,
            "stage": stage,
            "model": model,
            "instance_id": query.instance_id if query else None,
            "instance_index": query.instance_index if query else None,
            "response_schema": response_schema.__name__,
            "messages": _json_safe(messages),
            "response": _build_local_trace_response(
                response_json=response_json,
                error_type=error_type,
                error_message=error_message,
                error_evidence=error_evidence,
            ),
            "usage_events": [event.to_dict() for event in usage_events],
        }
        trace_dir = self._ensure_local_trace_dir()
        trace_dir.mkdir(parents=True, exist_ok=True)
        _write_pretty_local_trace_files(
            trace_dir, self._local_trace_file_prefix, payload
        )

    def _ensure_local_trace_dir(self) -> Path:
        if self._local_trace_dir is None:
            task_name = self._local_trace_task_name or "database_exploration"
            self._local_trace_dir = (
                self.local_trace_dir
                / _safe_path_segment(task_name)
                / _safe_path_segment(self._local_trace_run_id)
                / _safe_path_segment(self._local_trace_scope_dir)
            )
        return self._local_trace_dir

    @staticmethod
    def _new_local_trace_run_id() -> str:
        return f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid4().hex[:8]}"


def _remaining_query_budget(query: Query) -> int:
    metadata = query.metadata or {}
    try:
        budget = int(metadata.get("query_budget", 15))
        used = int(metadata.get("queries_used", 0))
    except (TypeError, ValueError):
        return 0
    return max(0, budget - used)


def _classify_query_result(content: str) -> tuple[bool, str | None]:
    lowered = content.lower()
    if "query budget exceeded" in lowered:
        return False, "budget"
    if (
        "system response failed" in lowered
        or "database connection not available" in lowered
    ):
        return False, "system"
    if "timeout" in lowered or "timed out" in lowered:
        return False, "timeout"
    result = content.split("\n\n", 1)[-1].lstrip()
    if result.upper().startswith("ERROR:"):
        return False, "sql_error"
    return True, None


def _count_message_tokens(model: str, messages: list[dict[str, str]]) -> int:
    return (
        sum(
            4
            + count_tokens(model, message["role"])
            + count_tokens(model, message["content"])
            for message in messages
        )
        + 2
    )


def _failure_record(
    stage: str,
    exc: Exception,
    query: Query | None,
) -> dict[str, Any]:
    return {
        "stage": stage,
        "instance_id": query.instance_id if query else None,
        "instance_index": query.instance_index if query else None,
        "error_type": getattr(exc, "original_error_type", type(exc).__name__),
        "error_message": str(exc),
    }


def _without_mutation(plan: ProposerPlan, mutation_id: str) -> ProposerPlan:
    actions = [item for item in plan.actions if item.mutation_id != mutation_id]
    if not actions:
        actions = [
            NoopProposal(
                action="noop",
                mutation_id="noop",
                reason="active verification rejected by runtime guard",
            )
        ]
    return ProposerPlan(actions=actions, rationale=plan.rationale)

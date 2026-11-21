"""Shared proposer, validator and solver lifecycle for evidence-based memory."""

from __future__ import annotations

import json
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from pydantic import BaseModel

from ...interface import (
    ContinualLearningSystem,
    Query,
    Response,
)
from ...registry import register_system
from ...usage import UsageEvent
from ..utils import (
    completion_with_structured_output,
    get_structured_output_evidence,
)
from ..utils.local_trace import (
    _build_local_trace_response,
    _json_safe,
    _local_trace_scope_and_prefix,
    _safe_path_segment,
    _write_pretty_local_trace_files,
)
from .database_models import EvidenceRecord as DatabaseEvidence
from .poker_models import EvidenceRecord as PokerEvidence
from .stores import EvidenceStore, ProposerPlan
from .models import ValidatorBatch


DEFAULT_HISTORY_INSTANCES = 20


@register_system("ebm")
class EBMSystem(ContinualLearningSystem):
    """Run one proposal batch per instance and apply evidence-validated memory."""

    default_task = "database_exploration"
    supported_tasks = ("database_exploration", "exploitable_poker")

    @classmethod
    def for_task(cls, task_name: str) -> type[EBMSystem]:
        from .database import DatabaseEBM
        from .poker import PokerEBM

        return {"database_exploration": DatabaseEBM, "exploitable_poker": PokerEBM}[
            task_name
        ]

    enable_validator = True
    proposer_api_base = ""
    validator_api_base = ""
    _pending_verification = None

    def respond(self, query: Query) -> Response:
        self._validate_query(query)
        self.interaction_count += 1
        self._last_query = query
        self._begin_turn(query)
        if not self._proposer_done:
            self._run_proposer(query)
        if self._pending_verification is not None:
            return self._verification_response(query)
        if not self._validator_done:
            self._run_validator(query)
        return self._solver_response(query)

    history_indent = None
    allow_oversized_current_input = False

    @staticmethod
    def _history_window(records: list, size: int) -> list:
        return records[-size:] if size else []

    def _messages_with_history(
        self,
        *,
        model: str,
        system_prompt: str,
        payload: dict[str, Any],
        history_records: list,
        evidence_key: str = "historical_evidence",
        required_refs: set[str] | None = None,
        include_history: bool = True,
    ) -> list[dict[str, str]]:
        histories = [self._model_experience(item) for item in history_records]
        history_refs = [
            getattr(item, self.evidence_history_key) for item in history_records
        ]
        required_refs = required_refs or set()
        bounded_payload = dict(payload)
        historical_evidence = list(payload.get(evidence_key, []))
        while True:
            if evidence_key in bounded_payload:
                bounded_payload[evidence_key] = historical_evidence
            user_payload = (
                {self.history_payload_key: histories, **bounded_payload}
                if include_history
                else bounded_payload
            )
            messages = [
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": json.dumps(
                        user_payload, ensure_ascii=False, indent=self.history_indent
                    ),
                },
            ]
            if (
                self._history_tokens(model, messages)
                + self.reserve_tokens
                + self.max_tokens
                <= self.context_token_limit
            ):
                return messages
            removable_index = next(
                (
                    index
                    for index, history_ref in enumerate(history_refs)
                    if history_ref not in required_refs
                ),
                None,
            )
            if removable_index is None:
                if self.allow_oversized_current_input:
                    return messages
                raise ValueError("ebm required context exceeds context_token_limit")
            histories.pop(removable_index)
            evicted_ref = history_refs.pop(removable_index)
            historical_evidence = [
                item
                for item in historical_evidence
                if item.get(self.evidence_history_key) != evicted_ref
            ]
            self.context_eviction_count += 1

    def _audit_identity(self) -> dict[str, Any]:
        experience = self._active_experience
        identity = {
            "instance_id": experience.instance_id,
            "instance_index": experience.instance_index,
        }
        if hasattr(experience, "hand_ref"):
            identity["hand_ref"] = experience.hand_ref
        return identity

    def _run_proposer(self, query: Query) -> None:
        proposed = None
        try:
            proposed = self._call_llm(
                stage="proposer",
                model=self.proposer_model,
                messages=self._proposer_messages(query),
                response_schema=self.plan_schema,
                query=query,
            )
            plan = self._guard_plan(proposed, query)
        except Exception as exc:
            self.stage_failures.append(_failure_record("proposer", exc, query))
            plan = self._noop("proposer failed or returned an unsafe plan")

        self._active_plan = plan
        self._active_experience.proposer_plan = plan.model_dump(mode="json")
        self.proposal_log.append(
            {
                **self._audit_identity(),
                "proposed": proposed.model_dump(mode="json")
                if proposed is not None
                else None,
                "plan": self._active_experience.proposer_plan,
            }
        )
        self._proposer_done = True
        self._validator_done = plan.actions[0].action == "noop"
        self._prepare_verification(plan)

    def _prepare_verification(self, plan: ProposerPlan) -> None:
        """Only adapters with active probes need an intermediate task action."""

    def _run_validator(self, query: Query | None) -> None:
        if self._validator_done:
            return
        plan = self._active_plan
        actions = [action for action in plan.actions if action.action != "noop"]
        if not actions:
            self._validator_done = True
            return
        validation = None
        applied = []
        try:
            if self.enable_validator:
                validation = self._call_llm(
                    stage="validator",
                    model=self.validator_model,
                    messages=self._validator_messages(actions),
                    response_schema=self.validation_schema,
                    query=query,
                )
            else:
                validation = self._direct_validation(plan)
            assert isinstance(validation, ValidatorBatch)
            applied = self.claim_store.apply_batch(
                plan=plan,
                validation=validation,
                evidence_store=self.evidence_store,
                instance_id=self._active_experience.instance_id,
            )
            self._current_claim_ids.update(applied)
        except Exception as exc:
            stage = "validator" if self.enable_validator else "direct_claim_install"
            self.stage_failures.append(_failure_record(stage, exc, query))
        self.validation_log.append(
            {
                **self._audit_identity(),
                "mutations": [a.model_dump(mode="json") for a in actions],
                "validation": validation.model_dump(mode="json")
                if validation is not None
                else None,
                "applied_claim_ids": applied,
            }
        )
        self._validator_done = True
        self._write_memory_snapshot()

    def get_run_artifacts(self) -> dict[str, Any]:
        self._write_memory_snapshot()
        return {
            "task_name": self.task_name,
            "system_type": "ebm",
            "model": self.model,
            "proposer_model": self.proposer_model,
            "validator_model": self.validator_model,
            "max_claim_mutations": self.max_claim_mutations,
            "max_history_instances": self.max_history_instances,
            "max_proposer_history_instances": self.max_proposer_history_instances,
            "max_solver_history_instances": self.max_solver_history_instances,
            "claim_count": len(self.claim_store.claims),
            "evidence": self.evidence_store.serialize(),
            "evidence_count": len(self.evidence_store.records),
            "experiences": [asdict(item) for item in self.experiences],
            "experience_count": len(self.experiences),
            "interaction_count": self.interaction_count,
            "evicted_experience_count": self.evicted_experience_count,
            "context_eviction_count": self.context_eviction_count,
            "stage_failures": list(self.stage_failures),
            "plan_rejections": list(self.plan_rejections),
            "proposal_log": list(self.proposal_log),
            "validation_log": list(self.validation_log),
            "guard_rejections": list(self.claim_store.guard_rejections),
            "usage_call_counts": dict(self.usage_call_counts),
            "local_trace_dir": self._local_trace_dir.as_posix()
            if self._local_trace_dir
            else None,
            "memory_file": self._memory_file.as_posix() if self._memory_file else None,
            **self._domain_artifacts(),
        }

    def _archive_instance(self, history_limit: int) -> None:
        assert self._active_experience is not None
        self.experiences.append(self._active_experience)
        while len(self.experiences) > history_limit:
            self.experiences.pop(0)
            self.evicted_experience_count += 1
        self._active_experience = None
        self._active_plan = None
        self._current_claim_ids = set()
        self._proposer_done = False
        self._validator_done = False
        self._pending_verification = None
        self._write_memory_snapshot()

    def reset(self) -> None:
        self.claim_store.reset()
        self.evidence_store = EvidenceStore()
        self.experiences = []
        self._active_experience = None
        self._active_plan = None
        self._current_claim_ids = set()
        self._pending_verification = None
        self._proposer_done = False
        self._validator_done = False
        self._evidence_counter = 0
        self._last_action = None
        self._last_query = None
        self.interaction_count = 0
        self.evicted_experience_count = 0
        self.context_eviction_count = 0
        self.stage_failures = []
        self.plan_rejections = []
        self.proposal_log = []
        self.validation_log = []
        self.usage_call_counts = dict.fromkeys(self.usage_call_counts, 0)
        self._usage_events = []
        self._local_trace_run_id = self._new_local_trace_run_id()
        self._local_trace_task_name = None
        self._local_trace_event_counter = 0
        self._local_trace_dir = None
        self._local_trace_scope_dir = "manual"
        self._local_trace_file_prefix = ""
        self._memory_file = None
        self._reset_task_state()

    @property
    def name(self) -> str:
        return self._name

    @property
    def claims(self) -> dict[str, Any]:
        """Expose claim records for inspection and focused tests."""
        return self.claim_store.claims

    @property
    def evidence(self) -> dict[str, DatabaseEvidence | PokerEvidence]:
        """Expose evidence records for inspection and focused tests."""
        return self.evidence_store.records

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

    @staticmethod
    def _new_local_trace_run_id() -> str:
        return f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid4().hex[:8]}"

    def _ensure_local_trace_dir(self) -> Path:
        if self._local_trace_dir is None:
            task_name = self._local_trace_task_name or self.task_name
            self._local_trace_dir = (
                self.local_trace_dir
                / _safe_path_segment(task_name)
                / _safe_path_segment(self._local_trace_run_id)
                / _safe_path_segment(self._local_trace_scope_dir)
            )
        return self._local_trace_dir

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
                    "system_type": "ebm",
                    "stage": stage,
                    "instance_id": query.instance_id if query else None,
                    "instance_index": query.instance_index if query else None,
                }
            )
            if hasattr(self._active_experience, "hand_ref"):
                metadata["hand_ref"] = self._active_experience.hand_ref
            event.metadata = metadata
            self.record_usage_event(event)
            self.usage_call_counts[stage] += 1
            stage_events.append(event)

        api_base = {
            "proposer": self.proposer_api_base,
            "validator": self.validator_api_base,
        }.get(stage)
        endpoint_kwargs = {"api_base": api_base} if api_base else {}
        if self.temperature is not None:
            endpoint_kwargs["temperature"] = self.temperature
        try:
            result, final_usage = completion_with_structured_output(
                model=model,
                messages=messages,
                response_schema=response_schema,
                max_tokens=self.max_tokens,
                reasoning_effort=self.reasoning_effort,
                usage_callback=record_attempt,
                **endpoint_kwargs,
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

    def configure_local_trace_context(
        self,
        *,
        task_name: str,
        run_group_id: str,
        phase: str,
        run_index: int | None = None,
        instance_index: int | None = None,
    ) -> None:
        self._configured_task_name = task_name
        self._phase = phase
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

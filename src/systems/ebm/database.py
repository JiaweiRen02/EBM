"""Database evidence, SQL verification and solver adapter for EBM."""

from __future__ import annotations

from dataclasses import asdict
from copy import deepcopy
from datetime import datetime
import json
from pathlib import Path
from typing import Any


from ...interface import (
    Observation,
    Query,
    Response,
    observation_marks_instance_complete,
)
from ...tasks.database_exploration.task import DatabaseAction
from ..utils import (
    count_tokens,
    resolve_context_token_limit,
)
from ..utils.local_trace import (
    _infer_task_name,
    _json_safe,
)
from .database_models import (
    AddMutation,
    ClaimStatus,
    CurrentValidatorBatch,
    EvidenceRecord,
    ExperienceRecord,
    NoopMutation,
    PendingVerification,
    ProposerPlan,
    ReviseMutation,
    RevisionMode,
    ValidatorBatch,
    ValidatorDecision,
    ValidatorVerdict,
)
from .database_prompts import build_system_prompts, without_solver_status_policy
from ..utils.sql_guard import validate_read_only_sql
from .system import DEFAULT_HISTORY_INSTANCES, EBMSystem, _failure_record
from .stores import ClaimStore, StoreGuardError


_DIRECT_PROPOSER_NOTE = """\
VALIDATOR-DISABLED MODE:
Claims have no status and there is no validator call. Every mutation accepted by
the runtime guards is written directly to claim memory after its evidence is
available. Do not infer or emit claim statuses.
"""


def solver_visible_claims(
    claims: list[dict[str, Any]], *, hide_status: bool
) -> list[dict[str, Any]]:
    """Copy solver claims, optionally omitting only their status labels."""
    visible = deepcopy(claims)
    if hide_status:
        for claim in visible:
            claim.pop("status", None)
    return visible


class DatabaseEBM(EBMSystem):
    """Batch evidence distillation plus guarded claim memory."""

    history_payload_key = "past_complete_experiences"
    evidence_history_key = "instance_id"
    history_indent = 2
    allow_oversized_current_input = True
    plan_schema = ProposerPlan
    task_name = "database_exploration"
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
        name: str = "ebm",
        reserve_tokens: int = 1000,
        max_claim_mutations: int = 5,
        max_active_hypotheses: int = 1,
        max_history_instances: int = DEFAULT_HISTORY_INSTANCES,
        max_proposer_history_instances: int | None = None,
        max_solver_history_instances: int | None = None,
        reasoning_effort: str = "medium",
        save_local_traces: bool = True,
        local_trace_dir: str = "scratchpad/ebm_traces",
        enable_validator: bool = True,
        enable_claim_history: bool = True,
        enable_proposer_claim_history: bool | None = None,
        enable_solver_claim_history: bool | None = None,
        enable_stale: bool = True,
        hide_solver_status: bool = False,
        enable_hypothesis: bool = True,
        proposer_api_base: str = "",
        validator_api_base: str = "",
        temperature: float | None = None,
    ) -> None:
        if not isinstance(hide_solver_status, bool) or not isinstance(
            enable_hypothesis, bool
        ):
            raise ValueError("hide_solver_status and enable_hypothesis must be bools")
        if not enable_hypothesis and not enable_validator:
            raise ValueError("enable_hypothesis=False requires enable_validator=True")
        self.hide_solver_status = hide_solver_status
        self.enable_hypothesis = enable_hypothesis
        if not isinstance(enable_stale, bool):
            raise ValueError("enable_stale must be a bool")
        if max_tokens <= 0:
            raise ValueError("max_tokens must be positive")
        if reserve_tokens < 0:
            raise ValueError("reserve_tokens must be non-negative")
        if not 1 <= max_claim_mutations <= 5:
            raise ValueError("max_claim_mutations must be between 1 and 5")
        if not 0 <= max_active_hypotheses <= 1:
            raise ValueError("max_active_hypotheses must be 0 or 1")
        if max_history_instances < 0:
            raise ValueError("max_history_instances must be non-negative")
        if (
            max_proposer_history_instances is not None
            and max_proposer_history_instances < 0
        ):
            raise ValueError("max_proposer_history_instances must be non-negative")
        if (
            max_solver_history_instances is not None
            and max_solver_history_instances < 0
        ):
            raise ValueError("max_solver_history_instances must be non-negative")

        self.proposer_api_base = proposer_api_base
        self.validator_api_base = validator_api_base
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
        self.system_prompt = system_prompt
        self.enable_stale = enable_stale
        self._role_prompts = build_system_prompts(enable_stale=enable_stale)
        self._name = name
        self.reserve_tokens = int(reserve_tokens)
        self.max_claim_mutations = int(max_claim_mutations)
        self.max_active_hypotheses = int(max_active_hypotheses)
        self.max_history_instances = int(max_history_instances)
        self.max_proposer_history_instances = int(
            max_history_instances
            if max_proposer_history_instances is None
            else max_proposer_history_instances
        )
        self.max_solver_history_instances = int(
            max_history_instances
            if max_solver_history_instances is None
            else max_solver_history_instances
        )
        self.enable_validator = enable_validator
        self.enable_claim_history = enable_claim_history
        self.enable_proposer_claim_history = (
            enable_claim_history
            if enable_proposer_claim_history is None
            else enable_proposer_claim_history
        )
        self.enable_solver_claim_history = (
            enable_claim_history
            if enable_solver_claim_history is None
            else enable_solver_claim_history
        )
        self.reasoning_effort = reasoning_effort
        self.temperature = temperature
        self.save_local_traces = save_local_traces
        self.local_trace_dir = Path(local_trace_dir)

        self._noop = _noop_plan
        self.validation_schema = (
            ValidatorBatch if enable_stale else CurrentValidatorBatch
        )
        self.claim_store = ClaimStore()
        self.usage_call_counts = {"proposer": 0, "validator": 0, "solver": 0}
        self.reset()

    @staticmethod
    def _history_tokens(model: str, messages: list[dict[str, str]]) -> int:
        return (
            sum(
                4
                + count_tokens(model, message["role"])
                + count_tokens(model, message["content"])
                for message in messages
            )
            + 2
        )

    def _begin_turn(self, query: Query) -> None:
        if self._local_trace_task_name is None:
            self._local_trace_task_name = _infer_task_name(
                query, "database_exploration"
            )
        if (
            self._active_experience is None
            or self._active_experience.instance_id != str(query.instance_id)
        ):
            self._start_instance(query)

    def _verification_response(self, query: Query) -> Response:
        pending = self._pending_verification
        action = DatabaseAction(action="QUERY", content=pending.sql)
        self._record_action(
            stage="verification",
            action=action,
            evidence_id=pending.evidence_id,
            mutation_id=pending.mutation_id,
        )
        return Response(
            action=action,
            metadata=self._response_metadata(query, "verification"),
        )

    def _solver_response(self, query: Query) -> Response:
        action = self._solve(query)
        evidence_id = self._next_evidence_id() if _is_query(action) else None
        self._record_action(stage="solver", action=action, evidence_id=evidence_id)
        return Response(
            action=action,
            metadata=self._response_metadata(query, "solver"),
        )

    def observe(
        self,
        observation: Observation,
        next_query: Query | None = None,
    ) -> None:
        if self._active_experience is None:
            return
        if self._last_action is None:
            if observation_marks_instance_complete(observation):
                self._active_experience.final_feedback = observation.content
                self.evidence_store.complete_instance(
                    self._active_experience.instance_id, observation.content
                )
                self._finish_instance()
            return
        action_record = self._last_action
        self._last_action = None
        self._active_experience.trajectory.append(
            {
                "type": "observation",
                "stage": action_record["stage"],
                "content": observation.content,
                "instance_complete": observation_marks_instance_complete(observation),
            }
        )

        if action_record["action"] == "QUERY":
            successful, error_kind = _classify_query_result(observation.content)
            evidence_id = str(action_record["evidence_id"])
            self.evidence_store.add(
                EvidenceRecord(
                    evidence_id=evidence_id,
                    instance_id=self._active_experience.instance_id,
                    instance_index=self._active_experience.instance_index,
                    interaction_index=int(action_record["interaction_index"]),
                    stage=str(action_record["stage"]),
                    sql=str(action_record["content"]),
                    query_feedback=observation.content,
                    successful=successful,
                    error_kind=error_kind,
                    result_truncated="showing first 50 rows"
                    in observation.content.lower(),
                )
            )
            if action_record["stage"] == "verification":
                self._resolve_active_hypothesis(evidence_id)
                self._pending_verification = None
                self._run_validator(self._last_query)

        if observation_marks_instance_complete(observation):
            self._active_experience.final_feedback = observation.content
            self.evidence_store.complete_instance(
                self._active_experience.instance_id, observation.content
            )
            self._finish_instance()

        if next_query is not None:
            self._last_query = next_query

    def _reset_task_state(self) -> None:
        self._drift_applied = False

    def _domain_artifacts(self) -> dict[str, Any]:
        return {
            "artifact_type": "ebm_schema_memory",
            "enable_validator": self.enable_validator,
            "enable_stale": self.enable_stale,
            "hide_solver_status": self.hide_solver_status,
            "enable_hypothesis": self.enable_hypothesis,
            "enable_claim_history": self.enable_claim_history,
            "enable_proposer_claim_history": self.enable_proposer_claim_history,
            "enable_solver_claim_history": self.enable_solver_claim_history,
            "max_active_hypotheses": self.max_active_hypotheses,
            "drift_applied": self._drift_applied,
            "claims": self._serialize_claims(),
            "active_experience": asdict(self._active_experience)
            if self._active_experience is not None
            else None,
        }

    def _validate_query(self, query: Query) -> None:
        if query.response_schema is not DatabaseAction:
            schema_name = getattr(query.response_schema, "__name__", "unknown")
            raise ValueError(
                f"ebm supports only DatabaseAction queries, got {schema_name}"
            )
        if query.instance_id is None:
            raise ValueError("ebm requires query.instance_id")

    def _start_instance(self, query: Query) -> None:
        if self._active_experience is not None:
            raise RuntimeError("ebm received a new instance before completion")
        instance_id = str(query.instance_id)
        if (
            self.enable_stale
            and (query.metadata or {}).get("environment_changed") is True
        ):
            if self.enable_validator:
                self.claim_store.mark_stale(instance_id=instance_id)
            self._drift_applied = True
        self._active_experience = ExperienceRecord(
            instance_id=instance_id,
            instance_index=query.instance_index,
            question=query.prompt,
        )
        self._active_plan = None
        self._current_claim_ids = set()
        self._pending_verification = None
        self._proposer_done = False
        self._validator_done = False

    def _proposer_messages(self, query: Query) -> list[dict[str, str]]:
        assert self._active_experience is not None
        payload = {
            "current_question": query.prompt,
            "existing_claims": self._proposer_claim_context(),
            "historical_evidence": (
                [
                    asdict(record)
                    for record in self.evidence_store.historical_context(
                        self._active_experience.instance_id,
                        allowed_instance_ids={
                            item.instance_id
                            for item in self._history_window(
                                self.experiences, self.max_proposer_history_instances
                            )
                        },
                    )
                ]
                if self.enable_proposer_claim_history
                else []
            ),
            "current_trajectory": self._trajectory_context(
                self._active_experience.trajectory,
            ),
        }
        proposer_prompt = self._role_prompts["proposer"]
        if not self.enable_validator:
            proposer_prompt = f"{proposer_prompt}\n\n{_DIRECT_PROPOSER_NOTE}"
        return self._messages_with_history(
            model=self.proposer_model,
            system_prompt=proposer_prompt,
            payload=payload,
            history_records=self._history_window(
                self.experiences, self.max_proposer_history_instances
            ),
        )

    def _prepare_verification(self, plan: ProposerPlan) -> None:
        verification_action = next(
            (
                action
                for action in plan.actions
                if getattr(action, "verification", None) is not None
            ),
            None,
        )
        if verification_action is not None:
            evidence_id = self._next_evidence_id()
            verification = verification_action.verification
            assert verification is not None
            self._pending_verification = PendingVerification(
                mutation_id=verification_action.mutation_id,
                evidence_id=evidence_id,
                sql=verification.sql,
            )

    def _guard_plan(self, plan: ProposerPlan, query: Query) -> ProposerPlan:
        assert self._active_experience is not None
        if len(plan.actions) > self.max_claim_mutations:
            raise StoreGuardError("proposer exceeded max_claim_mutations")
        active_actions = [
            action
            for action in plan.actions
            if getattr(action, "verification", None) is not None
        ]
        if len(active_actions) > self.max_active_hypotheses:
            raise StoreGuardError("proposer exceeded max_active_hypotheses")
        if self.enable_validator:
            self.claim_store.validate_plan_targets(plan)
        else:
            for action in plan.actions:
                if (
                    isinstance(action, ReviseMutation)
                    and action.target_claim_id not in self.claim_store.claims
                ):
                    raise StoreGuardError(
                        f"unknown revise target: {action.target_claim_id}"
                    )

        for action in plan.actions:
            evidence_id = getattr(action, "evidence_id", None)
            if evidence_id is not None:
                record = self.evidence_store.get(evidence_id)
                if (
                    record.instance_id == self._active_experience.instance_id
                    or record.final_feedback is None
                ):
                    raise StoreGuardError(
                        "historical mutations require evidence from a completed prior instance"
                    )

        if active_actions:
            active = active_actions[0]
            verification = active.verification
            assert verification is not None
            if _remaining_query_budget(query) <= 0:
                self.plan_rejections.append(
                    {
                        "mutation_id": active.mutation_id,
                        "reason": "no query budget remained for active hypothesis",
                    }
                )
                return _without_mutation(plan, active.mutation_id)
            try:
                safe_sql = validate_read_only_sql(verification.sql)
            except ValueError as exc:
                self.plan_rejections.append(
                    {"mutation_id": active.mutation_id, "reason": str(exc)}
                )
                return _without_mutation(plan, active.mutation_id)
            if safe_sql != verification.sql:
                safe_verification = verification.model_copy(update={"sql": safe_sql})
                safe_action = active.model_copy(
                    update={"verification": safe_verification}
                )
                actions = [
                    safe_action if item.mutation_id == active.mutation_id else item
                    for item in plan.actions
                ]
                return ProposerPlan(actions=actions, rationale=plan.rationale)
        return plan

    def _resolve_active_hypothesis(self, evidence_id: str) -> None:
        assert self._active_plan is not None
        assert self._pending_verification is not None
        actions = []
        for action in self._active_plan.actions:
            if action.mutation_id == self._pending_verification.mutation_id:
                action = action.model_copy(
                    update={"evidence_id": evidence_id, "verification": None}
                )
            actions.append(action)
        self._active_plan = ProposerPlan(
            actions=actions,
            rationale=self._active_plan.rationale,
        )
        if self._active_experience is not None:
            self._active_experience.proposer_plan = self._active_plan.model_dump(
                mode="json"
            )

    def _validator_messages(self, actions) -> list[dict[str, str]]:
        evidence_ids = [str(action.evidence_id) for action in actions]
        payload = {
            "mutations": [action.model_dump(mode="json") for action in actions],
            "existing_claims": self.claim_store.context(),
            "evidence": [
                asdict(self.evidence_store.get(evidence_id))
                for evidence_id in dict.fromkeys(evidence_ids)
            ],
        }
        return [
            {"role": "system", "content": self._role_prompts["validator"]},
            {
                "role": "user",
                "content": json.dumps(payload, ensure_ascii=False, indent=2),
            },
        ]

    def _direct_validation(self, plan: ProposerPlan) -> ValidatorBatch:
        """Build mechanical decisions for guarded direct claim installation."""
        decisions = []
        for action in plan.actions:
            if isinstance(action, NoopMutation):
                continue
            target_claim_id = getattr(action, "target_claim_id", None)
            if isinstance(action, AddMutation):
                verdict = ValidatorVerdict.INCONCLUSIVE
                resulting_status = ClaimStatus.HYPOTHESIS
            else:
                assert isinstance(action, ReviseMutation)
                if action.revision_mode is RevisionMode.INVALIDATE:
                    verdict = ValidatorVerdict.REFUTE
                    resulting_status = ClaimStatus.CONTRADICTED
                elif action.revision_mode is RevisionMode.REPLACE:
                    verdict = ValidatorVerdict.INCONCLUSIVE
                    resulting_status = ClaimStatus.HYPOTHESIS
                else:
                    verdict = ValidatorVerdict.INCONCLUSIVE
                    resulting_status = self.claim_store.claims[
                        action.target_claim_id
                    ].status
            decisions.append(
                ValidatorDecision(
                    mutation_id=action.mutation_id,
                    target_claim_id=target_claim_id,
                    verdict=verdict,
                    resulting_status=resulting_status,
                    apply_revision=True,
                    rationale="Installed directly because the validator is disabled.",
                )
            )
        return ValidatorBatch(decisions=decisions)

    def _proposer_claim_context(self) -> list[dict[str, Any]]:
        if not self.enable_proposer_claim_history:
            return []
        return self._claim_context(include_contradicted=True)

    def _solver_claim_context(self) -> list[dict[str, Any]]:
        claims = self._claim_context(include_contradicted=not self.enable_validator)
        if self.enable_solver_claim_history:
            return claims
        return [
            claim for claim in claims if claim["claim_id"] in self._current_claim_ids
        ]

    def _claim_context(self, *, include_contradicted: bool) -> list[dict[str, Any]]:
        if include_contradicted:
            claims = self.claim_store.context()
        else:
            claims = self.claim_store.solver_context()
        if not self.enable_validator:
            for claim in claims:
                claim.pop("status", None)
        return claims

    def _serialize_claims(self) -> list[dict[str, Any]]:
        claims = self.claim_store.serialize()
        if not self.enable_validator:
            for claim in claims:
                claim.pop("status", None)
                for revision in claim.get("revisions", []):
                    revision.pop("previous_status", None)
                    revision.pop("resulting_status", None)
        return claims

    def _trajectory_context(
        self,
        trajectory: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        context = [dict(item) for item in trajectory]
        for item in context:
            item.pop("evidence_id", None)
            item.pop("mutation_id", None)
        return context

    def _solve(self, query: Query) -> DatabaseAction:
        assert self._active_experience is not None
        payload = {
            "current_question": query.prompt,
            "schema_claims": solver_visible_claims(
                self._solver_claim_context(), hide_status=self.hide_solver_status
            ),
            "current_trajectory": self._trajectory_context(
                self._active_experience.trajectory,
            ),
        }
        solver_prompt = (
            self._role_prompts["solver"]
            if self.enable_validator
            else self._role_prompts["direct_solver"]
        )
        if self.system_prompt.strip():
            solver_prompt = f"{solver_prompt}\n\n{self.system_prompt.strip()}"
        if self.hide_solver_status:
            solver_prompt = without_solver_status_policy(solver_prompt)
        messages = self._messages_with_history(
            model=self.model,
            system_prompt=solver_prompt,
            payload=payload,
            history_records=self._history_window(
                self.experiences, self.max_solver_history_instances
            ),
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

    def _record_action(
        self,
        *,
        stage: str,
        action: DatabaseAction,
        evidence_id: str | None = None,
        mutation_id: str | None = None,
    ) -> None:
        assert self._active_experience is not None
        record = {
            "type": "action",
            "stage": stage,
            "action": action.action.strip().upper(),
            "content": action.content,
            "interaction_index": self.interaction_count,
        }
        if evidence_id is not None:
            record["evidence_id"] = evidence_id
        if mutation_id is not None:
            record["mutation_id"] = mutation_id
        self._active_experience.trajectory.append(record)
        self._last_action = record

    def _finish_instance(self) -> None:
        assert self._active_experience is not None
        # Hypotheses remain available to this instance's solver, but do not
        # enter the next instance's claim memory.
        if not self.enable_hypothesis:
            self.claim_store.claims = {
                claim_id: claim
                for claim_id, claim in self.claim_store.claims.items()
                if claim.status is not ClaimStatus.HYPOTHESIS
            }
        self._archive_instance(
            max(self.max_proposer_history_instances, self.max_solver_history_instances)
        )

    def _model_experience(self, experience: ExperienceRecord) -> dict[str, Any]:
        return {
            "instance_index": experience.instance_index,
            "question": experience.question,
            "trajectory": self._trajectory_context(experience.trajectory),
            "final_feedback": experience.final_feedback,
        }

    def _response_metadata(self, query: Query, stage: str) -> dict[str, Any]:
        metadata = query.metadata or {}
        return {
            "system_type": "ebm",
            "stage": stage,
            "model": self.model,
            "proposer_model": self.proposer_model,
            "validator_model": self.validator_model,
            "enable_validator": self.enable_validator,
            "enable_stale": self.enable_stale,
            "hide_solver_status": self.hide_solver_status,
            "enable_hypothesis": self.enable_hypothesis,
            "enable_claim_history": self.enable_claim_history,
            "enable_proposer_claim_history": self.enable_proposer_claim_history,
            "enable_solver_claim_history": self.enable_solver_claim_history,
            "max_proposer_history_instances": self.max_proposer_history_instances,
            "max_solver_history_instances": self.max_solver_history_instances,
            "interaction_count": self.interaction_count,
            "queries_used": metadata.get("queries_used", 0),
            "query_budget": metadata.get("query_budget", 15),
            "claim_count": len(self.claim_store.claims),
            "evidence_count": len(self.evidence_store.records),
            "pending_verification": self._pending_verification is not None,
            "drift_applied": self._drift_applied,
        }

    def _write_memory_snapshot(self) -> None:
        if not self.save_local_traces:
            return
        if self._memory_file is None:
            filename = (
                f"{self._local_trace_file_prefix}_schema_memory.json"
                if self._local_trace_file_prefix
                else "schema_memory.json"
            )
            self._memory_file = self._ensure_local_trace_dir() / filename
        self._memory_file.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "proposal_log": self.proposal_log,
            "validation_log": self.validation_log,
            "updated_at": datetime.now().isoformat(),
            "claims": self._serialize_claims(),
            "evidence": self.evidence_store.serialize(),
            "experiences": [asdict(item) for item in self.experiences],
        }
        self._memory_file.write_text(
            json.dumps(_json_safe(payload), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )


def _noop_plan(reason: str) -> ProposerPlan:
    return ProposerPlan(
        actions=[NoopMutation(action="noop", mutation_id="noop", reason=reason)]
    )


def _without_mutation(plan: ProposerPlan, mutation_id: str) -> ProposerPlan:
    actions = [action for action in plan.actions if action.mutation_id != mutation_id]
    if not actions:
        return _noop_plan("active hypothesis was rejected by the runtime guard")
    return ProposerPlan(actions=actions, rationale=plan.rationale)


def _is_query(action: DatabaseAction) -> bool:
    return action.action.strip().upper() == "QUERY"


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

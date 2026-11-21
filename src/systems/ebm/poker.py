"""Poker hand history, public action evidence and solver adapter for EBM."""

from __future__ import annotations

from dataclasses import asdict, replace
import json
from pathlib import Path
from typing import Any


from ...interface import (
    Observation,
    Query,
    Response,
    observation_marks_instance_complete,
)
from ...tasks.exploitable_poker.task import PokerAction
from ..utils import (
    count_tokens,
    resolve_context_token_limit,
)
from ..utils.local_trace import (
    _json_safe,
)
from .poker_models import (
    ClaimStatus,
    EvidenceRecord,
    ExperienceRecord,
    NoopMutation,
    PokerClaimStatus,
    PokerPosition,
    PokerStreet,
    PokerTrigger,
    ProposerPlan,
    ValidatorBatch,
)
from .poker_prompts import (
    build_system_prompts,
    ACTOR_SYSTEM_PROMPT,
    PROPOSER_SYSTEM_PROMPT,
    VALIDATOR_SYSTEM_PROMPT,
)
from .system import DEFAULT_HISTORY_INSTANCES, EBMSystem, _failure_record
from .stores import ClaimStore, StoreGuardError


_VISIBLE_METADATA_KEYS = frozenset(
    {
        "hand_num",
        "phase",
        "pot",
        "chips_to_call",
        "player_chips",
        "opponent_chips",
        "num_players",
        "position",
        "opponent_name",
        "opponent_actions_since_last_query",
    }
)
_OBSERVED_ACTIONS = frozenset({"FOLD", "CALL", "CHECK", "RAISE"})


class PokerEBM(EBMSystem):
    """Poker actor with one proposer-validator mutation batch per later hand."""

    history_payload_key = "past_complete_hands"
    evidence_history_key = "hand_ref"
    plan_schema = ProposerPlan
    task_name = "exploitable_poker"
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
        max_history_instances: int = DEFAULT_HISTORY_INSTANCES,
        reasoning_effort: str = "medium",
        save_local_traces: bool = True,
        local_trace_dir: str = "scratchpad/ebm_traces",
        validator_cited_evidence_only: bool = True,
        max_proposer_history_instances: int | None = None,
        max_validator_history_instances: int | None = None,
        max_solver_history_instances: int | None = None,
        temperature: float | None = None,
    ) -> None:
        if max_tokens <= 0:
            raise ValueError("max_tokens must be positive")
        if reserve_tokens < 0:
            raise ValueError("reserve_tokens must be non-negative")
        if not 1 <= max_claim_mutations <= 5:
            raise ValueError("max_claim_mutations must be between 1 and 5")
        if max_history_instances < 0:
            raise ValueError("max_history_instances must be non-negative")

        for role, window in (
            ("proposer", max_proposer_history_instances),
            ("validator", max_validator_history_instances),
            ("solver", max_solver_history_instances),
        ):
            if window is not None and window < 0:
                raise ValueError(f"max_{role}_history_instances must be non-negative")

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
        self.validator_cited_evidence_only = validator_cited_evidence_only
        self._role_prompts = build_system_prompts(
            validator_cited_evidence_only=validator_cited_evidence_only,
            windowed_history=any(
                window is not None
                for window in (
                    max_proposer_history_instances,
                    max_validator_history_instances,
                    max_solver_history_instances,
                )
            ),
        )
        self._name = name
        self.reserve_tokens = int(reserve_tokens)
        self.max_claim_mutations = int(max_claim_mutations)
        self.max_history_instances = int(max_history_instances)
        self.max_proposer_history_instances = (
            max_history_instances
            if max_proposer_history_instances is None
            else max_proposer_history_instances
        )
        self.max_validator_history_instances = (
            max_history_instances
            if max_validator_history_instances is None
            else max_validator_history_instances
        )
        self.max_solver_history_instances = (
            max_history_instances
            if max_solver_history_instances is None
            else max_solver_history_instances
        )
        self._retained_history_instances = max(
            self.max_history_instances,
            self.max_proposer_history_instances,
            self.max_validator_history_instances,
            self.max_solver_history_instances,
        )
        self.reasoning_effort = reasoning_effort
        self.temperature = temperature
        self.save_local_traces = save_local_traces
        self.local_trace_dir = Path(local_trace_dir)

        self._noop = _noop_plan
        self.validation_schema = ValidatorBatch
        self.claim_store = ClaimStore()
        self.usage_call_counts = {"proposer": 0, "validator": 0, "actor": 0}
        self.reset()

    @staticmethod
    def _history_tokens(model: str, messages: list[dict[str, str]]) -> int:
        total = 0
        for message in messages:
            total += count_tokens(model, message.get("content", "")) + 4
        return total + 2

    def _begin_turn(self, query: Query) -> None:
        if self._local_trace_task_name is None:
            self._local_trace_task_name = "exploitable_poker"

        instance_id = str(query.instance_id)
        starting_new_hand = self._active_experience is None
        if starting_new_hand:
            auto_hands = (query.metadata or {}).get("auto_resolved_hands", [])
            if auto_hands:
                self._archive_automatic_hands(auto_hands)
                # The task prepends their results for content-only systems.
                # The EBM history already contains those results under their own hand IDs.
                prefix_end = query.prompt.index(auto_hands[-1]["feedback"]) + len(
                    auto_hands[-1]["feedback"]
                )
                query = replace(query, prompt=query.prompt[prefix_end:].lstrip())
            self._start_instance(
                str(query.instance_id),
                query.instance_index,
                (query.metadata or {}).get("opponent_name", "Opponent"),
            )
        elif self._active_experience.instance_id != instance_id:
            raise RuntimeError(
                "ebm received a new hand before the active hand completed"
            )
        assert self._active_experience is not None

        self._turn = self._record_query_turn(query)
        if starting_new_hand and (self._phase == "baseline" or not self.experiences):
            self._proposer_done = True
            self._validator_done = True

    def _solver_response(self, query: Query) -> Response:
        action = self._act(query)
        self._record_actor_action(turn_id=str(self._turn["turn_id"]), action=action)
        return Response(
            action=action,
            metadata=self._response_metadata(stage="actor"),
        )

    def observe(
        self,
        observation: Observation,
        next_query: Query | None = None,
    ) -> None:
        """Record actor feedback and archive completed-hand evidence."""
        if self._active_experience is None:
            return
        complete = observation_marks_instance_complete(observation)
        action_record = self._last_action
        if action_record is None and not complete:
            return
        self._last_action = None
        # A failed respond has no committed action, but the runner can still
        # terminate the hand. Close that episode without inventing a move.
        turn_id = (
            action_record["turn_id"]
            if action_record is not None
            else next(
                item["turn_id"]
                for item in reversed(self._active_experience.trajectory)
                if item.get("type") == "query"
            )
        )
        metadata = observation.metadata or {}
        feedback = metadata.get("primary_feedback", observation.content)
        observation_record = {
            "type": "observation",
            "stage": "actor",
            "turn_id": turn_id,
            "content": feedback,
            "instance_complete": complete,
        }
        self._active_experience.trajectory.append(observation_record)

        if complete:
            terminal_ids = (
                self._extract_terminal_evidence(
                    observation,
                    turn_id=str(turn_id),
                    previous_action=str(action_record["action"]),
                )
                if action_record is not None
                and not (observation.metadata or {}).get("system_error")
                else []
            )
            if terminal_ids:
                observation_record["evidence_ids"] = terminal_ids
            instance_id = self._active_experience.instance_id
            self._active_experience.final_feedback = feedback
            self.evidence_store.complete_instance(instance_id, feedback)
            self._finish_instance()
            self._archive_automatic_hands(metadata.get("auto_resolved_hands", []))

        if next_query is not None:
            self._last_query = next_query

    def _reset_task_state(self) -> None:
        self._hand_counter = 0
        self._configured_task_name = None
        self._phase = "rollout"

    def _domain_artifacts(self) -> dict[str, Any]:
        return {
            "artifact_type": "ebm_memory",
            "max_validator_history_instances": self.max_validator_history_instances,
            "validator_cited_evidence_only": self.validator_cited_evidence_only,
            "claims": self.claim_store.serialize(),
            "active_hand": asdict(self._active_experience)
            if self._active_experience is not None
            else None,
        }

    def _validate_query(self, query: Query) -> None:
        if self._configured_task_name not in (None, "exploitable_poker"):
            raise ValueError("ebm supports only exploitable_poker")
        if query.response_schema is not PokerAction:
            raise ValueError("ebm supports only exploitable_poker PokerAction queries")
        if query.instance_id is None:
            raise ValueError("ebm requires a stable query.instance_id")
        if self._configured_task_name is None and not str(query.instance_id).startswith(
            "poker:"
        ):
            raise ValueError("ebm supports only exploitable_poker PokerAction queries")

    def _archive_automatic_hands(self, hands: list[dict[str, Any]]) -> None:
        for hand in hands:
            self._start_instance(
                hand["instance_id"], hand["instance_index"], hand["opponent_name"]
            )
            experience = self._active_experience
            turn_id = f"{experience.hand_ref}_auto"
            evidence_ids = self._record_visible_evidence(
                events=hand["terminal_opponent_actions"],
                turn_id=turn_id,
                previous_action="",
                previous_street="",
                position=_opponent_position(hand["position"]),
                opponent_name=hand["opponent_name"],
            )
            experience.trajectory.append(
                {
                    "type": "observation",
                    "turn_id": turn_id,
                    "content": hand["feedback"],
                    "evidence_ids": evidence_ids,
                    "instance_complete": True,
                }
            )
            experience.final_feedback = hand["feedback"]
            self.evidence_store.complete_instance(
                experience.instance_id, experience.final_feedback
            )
            self._finish_instance()

    def _start_instance(
        self, instance_id: str, index: int | None, opponent_name: str
    ) -> None:
        if self._active_experience is not None:
            raise RuntimeError("ebm received a new hand before completion")
        self._hand_counter += 1
        self._active_experience = ExperienceRecord(
            hand_ref=f"hand_{self._hand_counter:06d}",
            instance_id=instance_id,
            instance_index=index,
            opponent_name=opponent_name,
        )
        self._active_plan = None
        self._current_claim_ids = set()
        self._proposer_done = False
        self._validator_done = False

    def _record_query_turn(self, query: Query) -> dict[str, Any]:
        assert self._active_experience is not None
        turn_number = 1 + sum(
            item.get("type") == "query" for item in self._active_experience.trajectory
        )
        turn_id = f"{self._active_experience.hand_ref}_turn_{turn_number:02d}"
        visible_state = _visible_state(query.metadata)
        evidence_ids = self._extract_visible_evidence(
            query,
            turn_id=turn_id,
            visible_state=visible_state,
        )
        record = {
            "type": "query",
            "turn_id": turn_id,
            "prompt": query.prompt,
            "visible_state": visible_state,
            "evidence_ids": evidence_ids,
        }
        self._active_experience.trajectory.append(record)
        return record

    def _extract_visible_evidence(
        self,
        query: Query,
        *,
        turn_id: str,
        visible_state: dict[str, Any],
    ) -> list[str]:
        metadata = query.metadata or {}
        events = metadata.get("opponent_actions_since_last_query", [])
        if not isinstance(events, list):
            return []
        previous_action, previous_street = self._previous_actor_action_and_street()
        return self._record_visible_evidence(
            events=events,
            turn_id=turn_id,
            previous_action=previous_action,
            previous_street=previous_street,
            position=_opponent_position(str(metadata.get("position", ""))),
            opponent_name=str(metadata.get("opponent_name", "Opponent")),
        )

    def _extract_terminal_evidence(
        self,
        observation: Observation,
        *,
        turn_id: str,
        previous_action: str,
    ) -> list[str]:
        assert self._active_experience is not None
        metadata = observation.metadata or {}
        events = metadata.get("terminal_opponent_actions", [])
        if not isinstance(events, list):
            return []
        query_record = next(
            (
                item
                for item in reversed(self._active_experience.trajectory)
                if item.get("type") == "query" and item.get("turn_id") == turn_id
            ),
            {},
        )
        visible_state = query_record.get("visible_state", {})
        return self._record_visible_evidence(
            events=events,
            turn_id=turn_id,
            previous_action=previous_action,
            previous_street=str(visible_state.get("phase", "")).upper(),
            position=_opponent_position(str(visible_state.get("position", ""))),
            opponent_name=self._active_experience.opponent_name,
        )

    def _previous_actor_action_and_street(self) -> tuple[str, str]:
        assert self._active_experience is not None
        previous_action = ""
        previous_street = ""
        for item in reversed(self._active_experience.trajectory):
            if not previous_action and item.get("type") == "action":
                previous_action = str(item.get("action", "")).upper()
            if not previous_street and item.get("type") == "query":
                previous_street = str(
                    item.get("visible_state", {}).get("phase", "")
                ).upper()
            if previous_action and previous_street:
                break
        return previous_action, previous_street

    def _record_visible_evidence(
        self,
        *,
        events: list[Any],
        turn_id: str,
        previous_action: str,
        previous_street: str,
        position: PokerPosition,
        opponent_name: str,
    ) -> list[str]:
        assert self._active_experience is not None
        evidence_ids: list[str] = []
        for raw_event in events:
            if not isinstance(raw_event, dict):
                continue
            action = str(raw_event.get("action", "")).upper()
            street_value = str(raw_event.get("street", "")).upper()
            if (
                action not in _OBSERVED_ACTIONS
                or street_value not in PokerStreet._value2member_map_
            ):
                continue
            street = PokerStreet(street_value)
            evidence_id = self._next_evidence_id()
            record = EvidenceRecord(
                evidence_id=evidence_id,
                instance_id=self._active_experience.instance_id,
                instance_index=self._active_experience.instance_index,
                interaction_index=self.interaction_count,
                hand_ref=self._active_experience.hand_ref,
                source_turn_id=turn_id,
                opponent_name=opponent_name,
                street=street,
                trigger=_event_trigger(
                    previous_action=previous_action,
                    previous_street=previous_street,
                    event_street=street.value,
                ),
                position=position,
                action=action,
                chips_delta=_safe_int(raw_event.get("chips_delta")),
                bet_to=_optional_int(raw_event.get("bet_to")),
                chips_to_call_before=_safe_int(raw_event.get("chips_to_call_before")),
                visible_event={
                    key: _json_safe(value)
                    for key, value in raw_event.items()
                    if key
                    in {
                        "player",
                        "action",
                        "amount",
                        "street",
                        "chips_delta",
                        "bet_to",
                        "chips_to_call_before",
                    }
                },
            )
            self.evidence_store.add(record)
            evidence_ids.append(evidence_id)
        return evidence_ids

    def _proposer_messages(self, query: Query) -> list[dict[str, str]]:
        assert self._active_experience is not None
        historical_records = self.evidence_store.historical_context(
            self._active_experience.instance_id,
            allowed_instance_ids={item.instance_id for item in self.experiences},
        )
        payload = {
            "current_decision": self._model_experience(self._active_experience),
            "maximum_claim_mutations": self.max_claim_mutations,
            "existing_claims": self.claim_store.context(),
            "historical_evidence": [
                _model_evidence(record) for record in historical_records
            ],
        }
        return self._messages_with_history(
            model=self.proposer_model,
            system_prompt=self._role_prompts["proposer"],
            payload=payload,
            history_records=self._history_window(
                self.experiences, self.max_proposer_history_instances
            ),
        )

    def _guard_plan(self, plan: ProposerPlan, query: Query) -> ProposerPlan:
        try:
            self._validate_plan_evidence(plan)
        except StoreGuardError as exc:
            self.plan_rejections.append({**self._audit_identity(), "reason": str(exc)})
            return self._noop("proposer returned an unsafe plan")
        return plan

    def _validate_plan_evidence(self, plan: ProposerPlan) -> None:
        assert self._active_experience is not None
        if len(plan.actions) > self.max_claim_mutations:
            raise StoreGuardError("proposer exceeded max_claim_mutations")
        self.claim_store.validate_plan_targets(plan)
        allowed_instance_ids = {item.instance_id for item in self.experiences}
        for action in plan.actions:
            if isinstance(action, NoopMutation):
                continue
            record = self.evidence_store.get(action.evidence_id)
            if (
                record.instance_id == self._active_experience.instance_id
                or record.instance_id not in allowed_instance_ids
                or record.final_feedback is None
            ):
                raise StoreGuardError(
                    "mutations require evidence from a retained completed prior hand"
                )

    def _validator_messages(self, actions) -> list[dict[str, str]]:
        cited_records = [
            self.evidence_store.get(evidence_id)
            for evidence_id in dict.fromkeys(action.evidence_id for action in actions)
        ]
        opponents = {record.opponent_name for record in cited_records}
        # Supply unselected observations too: the proposer must not control
        # which possible counterexamples the validator can inspect.
        histories = [
            item for item in self.experiences if item.opponent_name in opponents
        ]
        records = self.evidence_store.historical_context(
            self._active_experience.instance_id,
            allowed_instance_ids={item.instance_id for item in histories},
        )
        if self.validator_cited_evidence_only:
            records = cited_records
            histories = []
        else:
            histories = self._history_window(
                histories, self.max_validator_history_instances
            )
        payload = {
            "mutations": [action.model_dump(mode="json") for action in actions],
            "existing_claims": self.claim_store.context(),
            "evidence": [_model_evidence(record) for record in records],
        }
        return self._messages_with_history(
            model=self.validator_model,
            system_prompt=self._role_prompts["validator"],
            payload=payload,
            history_records=histories,
            evidence_key="evidence",
            required_refs={record.hand_ref for record in cited_records},
            include_history=not self.validator_cited_evidence_only,
        )

    def _act(self, query: Query) -> PokerAction:
        assert self._active_experience is not None
        payload = {
            "current_hand": self._model_experience(self._active_experience),
            "relevant_claims": self.claim_store.solver_context(),
        }
        actor_prompt = self._role_prompts["solver"]
        if self.system_prompt.strip():
            actor_prompt = f"{actor_prompt}\n\n{self.system_prompt.strip()}"
        try:
            messages = self._messages_with_history(
                model=self.model,
                system_prompt=actor_prompt,
                payload=payload,
                history_records=self._history_window(
                    self.experiences, self.max_solver_history_instances
                ),
            )
            result = self._call_llm(
                stage="actor",
                model=self.model,
                messages=messages,
                response_schema=PokerAction,
                query=query,
            )
        except Exception as exc:
            self.stage_failures.append(_failure_record("actor", exc, query))
            raise RuntimeError(f"actor LLM call failed: {exc}") from exc
        assert isinstance(result, PokerAction)
        return result

    def _record_actor_action(self, *, turn_id: str, action: PokerAction) -> None:
        assert self._active_experience is not None
        action_record = {
            "type": "action",
            "stage": "actor",
            "turn_id": turn_id,
            "action": action.action.strip().upper(),
            "content": action.model_dump(mode="json"),
            "interaction_index": self.interaction_count,
        }
        self._active_experience.trajectory.append(action_record)
        self._last_action = action_record

    def _finish_instance(self) -> None:
        self._archive_instance(self._retained_history_instances)

    def _model_experience(
        self,
        experience: ExperienceRecord,
    ) -> dict[str, Any]:
        """Project factual context without altering the full audit records.

        Proposals and past actor reasoning are not validated knowledge. In
        particular, a rejected proposal must not bypass actor_context through
        either the current hand or a later hand's history.
        """
        trajectory = []
        for item in experience.trajectory:
            kind = item["type"]
            record: dict[str, Any] = {"type": kind, "turn_id": item["turn_id"]}
            if kind == "query":
                # The task prompt already renders the public state and actions.
                record["prompt"] = item["prompt"]
            elif kind == "action":
                record["action"] = item["action"]
                if item["action"] == "RAISE":
                    record["amount"] = item["content"]["amount"]
            elif kind == "observation":
                if item["instance_complete"]:
                    # Terminal text is supplied once, at hand level.
                    if not item.get("evidence_ids"):
                        continue
                elif item["content"].strip() == "Action taken":
                    continue
                else:
                    record["content"] = item["content"]
            if item.get("evidence_ids"):
                record["evidence_ids"] = list(item["evidence_ids"])
            trajectory.append(record)
        return {
            "hand_ref": experience.hand_ref,
            "opponent_name": experience.opponent_name,
            "trajectory": trajectory,
            "final_feedback": experience.final_feedback,
        }

    def _response_metadata(self, *, stage: str) -> dict[str, Any]:
        assert self._active_experience is not None
        return {
            "system_type": "ebm",
            "stage": stage,
            "model": self.model,
            "proposer_model": self.proposer_model,
            "validator_model": self.validator_model,
            "max_claim_mutations": self.max_claim_mutations,
            "interaction_count": self.interaction_count,
            "claim_count": len(self.claims),
            "evidence_count": len(self.evidence),
            "hand_ref": self._active_experience.hand_ref,
        }

    def _write_memory_snapshot(self) -> None:
        if not self.save_local_traces:
            return
        trace_dir = self._ensure_local_trace_dir()
        trace_dir.mkdir(parents=True, exist_ok=True)
        self._memory_file = trace_dir / "opponent_memory.json"
        payload = {
            "claims": self.claim_store.serialize(),
            "evidence": self.evidence_store.serialize(),
            "experiences": [asdict(item) for item in self.experiences],
            "proposal_log": self.proposal_log,
            "validation_log": self.validation_log,
        }
        self._memory_file.write_text(
            json.dumps(_json_safe(payload), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )


def _noop_plan(reason: str) -> ProposerPlan:
    return ProposerPlan(
        actions=[NoopMutation(action="noop", mutation_id="m1", reason=reason)],
        rationale=reason,
    )


def _visible_state(metadata: dict[str, Any] | None) -> dict[str, Any]:
    values = metadata or {}
    return {
        key: _json_safe(value)
        for key, value in values.items()
        if key in _VISIBLE_METADATA_KEYS
    }


def _opponent_position(system_position: str) -> PokerPosition:
    normalized = system_position.strip().lower()
    if "button" in normalized or "small blind" in normalized:
        return PokerPosition.OUT_OF_POSITION
    if "big blind" in normalized:
        return PokerPosition.IN_POSITION
    return PokerPosition.ANY


def _event_trigger(
    *,
    previous_action: str,
    previous_street: str,
    event_street: str,
) -> PokerTrigger:
    if previous_street == event_street and previous_action == "RAISE":
        return PokerTrigger.FACING_SYSTEM_AGGRESSION
    if previous_street == event_street and previous_action == "CHECK":
        return PokerTrigger.AFTER_SYSTEM_CHECK
    return PokerTrigger.OPPONENT_INITIATIVE


def _model_evidence(evidence: EvidenceRecord) -> dict[str, Any]:
    return {
        "evidence_id": evidence.evidence_id,
        "hand_ref": evidence.hand_ref,
        "source_turn_id": evidence.source_turn_id,
        "opponent_name": evidence.opponent_name,
        "street": evidence.street.value,
        "trigger": evidence.trigger.value,
        "position": evidence.position.value,
        "action": evidence.action,
        "chips_delta": evidence.chips_delta,
        "bet_to": evidence.bet_to,
        "chips_to_call_before": evidence.chips_to_call_before,
        "derived_claim_ids": list(evidence.derived_claim_ids),
    }


def _safe_int(value: Any) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def _optional_int(value: Any) -> int | None:
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


__all__ = [
    "ACTOR_SYSTEM_PROMPT",
    "PROPOSER_SYSTEM_PROMPT",
    "VALIDATOR_SYSTEM_PROMPT",
    "ClaimStatus",
    "PokerClaimStatus",
    "PokerPosition",
    "PokerStreet",
    "PokerTrigger",
    "PokerEBM",
]

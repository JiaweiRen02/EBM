"""Tests for the V2-style symbolic poker proposer-validator system."""

from __future__ import annotations

import json

import pytest

from src.interface import Observation, Query
from src.systems.ebm.poker_models import (
    AddMutation,
    ClaimContent,
    ClaimStatus,
    EvidenceRecord,
    NoopMutation,
    PokerPosition,
    PokerStreet,
    PokerTrigger,
    ProposerPlan,
    ReviseMutation,
    RevisionMode,
    ValidatorBatch,
    ValidatorDecision,
    ValidatorVerdict,
)
from src.systems.ebm.stores import (
    ClaimStore,
    EvidenceStore,
    StoreGuardError,
)
from src.systems.ebm.poker import PokerEBM
from src.tasks.exploitable_poker.task import PokerAction
from src.usage import UsageEvent


def test_poker_validator_advertises_the_three_state_schema():
    schema = ValidatorBatch.model_json_schema()
    assert schema["title"] == "ValidatorBatch"
    decision = schema["$defs"]["ValidatorDecision"]
    assert decision["properties"]["resulting_status"] == {"$ref": "#/$defs/ClaimStatus"}
    assert schema["$defs"]["ClaimStatus"] == {
        "title": "ClaimStatus",
        "type": "string",
        "enum": ["HYPOTHESIS", "SUPPORTED", "CONTRADICTED"],
    }
    fields = dict(
        mutation_id="m1", verdict="support", apply_revision=True, rationale="Seen."
    )
    for status in schema["$defs"]["ClaimStatus"]["enum"]:
        assert ValidatorDecision(
            **fields, resulting_status=status
        ).resulting_status is ClaimStatus(status)
    with pytest.raises(ValueError, match="resulting_status"):
        ValidatorDecision(**fields, resulting_status="STALE")


def _usage(model: str) -> UsageEvent:
    return UsageEvent(
        call_type="completion",
        model=model,
        input_tokens=10,
        output_tokens=5,
        total_tokens=15,
    )


def _query(
    *,
    hand: int = 1,
    turn: int = 1,
    opponent: str = "Tom",
    phase: str = "PREFLOP",
    position: str = "Button / small blind",
    opponent_events: list[dict[str, object]] | None = None,
) -> Query:
    private_id = f"poker:pass:1:opponent:private:stage:01:hand:{hand:03d}"
    return Query(
        prompt=(
            f"Hand #{hand} - {phase}\n"
            f"Opponent: {opponent}\n"
            f"Your position: {position}\n"
            "What's your action?"
        ),
        response_schema=PokerAction,
        instance_id=private_id,
        instance_index=hand - 1,
        metadata={
            "hand_num": hand,
            "phase": phase,
            "pot": 30 + turn,
            "chips_to_call": 0,
            "player_chips": 980,
            "opponent_chips": 990,
            "min_raise": 20,
            "max_raise": 1000,
            "legal_actions": ["CHECK", "RAISE"],
            "num_players": 2,
            "position": position,
            "opponent_name": opponent,
            "opponent_actions_since_last_query": opponent_events or [],
            "stream_pass": 1,
            "task_id": "private_variant",
            "base_hand_index": hand - 1,
            "baseline_match_id": "private-repeat-identity",
        },
    )


def _opponent_event(
    action: str,
    *,
    street: str = "PREFLOP",
    chips_to_call_before: int = 20,
) -> dict[str, object]:
    return {
        "player": "opponent",
        "action": action,
        "amount": None,
        "street": street,
        "chips_delta": chips_to_call_before if action == "CALL" else 0,
        "bet_to": 30,
        "chips_to_call_before": chips_to_call_before,
    }


def _claim(statement: str | None = None) -> ClaimContent:
    return ClaimContent(
        scope="Tom facing a preflop raise while out of position",
        claim_key="preflop.response_to_raise.continue",
        statement=statement
        or "Tom tends to continue rather than fold in the observed situation.",
    )


def _add(
    *,
    mutation_id: str = "m1",
    evidence_id: str = "e000001",
    claim: ClaimContent | None = None,
) -> AddMutation:
    return AddMutation(
        action="add",
        mutation_id=mutation_id,
        claim=claim or _claim(),
        evidence_id=evidence_id,
        rationale="The visible action is relevant to this scoped tendency.",
    )


def _decision(
    *,
    mutation_id: str = "m1",
    target_claim_id: str | None = None,
    verdict: ValidatorVerdict = ValidatorVerdict.SUPPORT,
    status: ClaimStatus = ClaimStatus.SUPPORTED,
    apply_revision: bool = True,
    duplicate: str | None = None,
    conflicts: list[str] | None = None,
) -> ValidatorDecision:
    return ValidatorDecision(
        mutation_id=mutation_id,
        target_claim_id=target_claim_id,
        verdict=verdict,
        resulting_status=status,
        apply_revision=apply_revision,
        duplicate_of_claim_id=duplicate,
        conflicting_claim_ids=conflicts or [],
        rationale="The cited visible action supports this decision.",
    )


def _record(
    evidence_id: str = "e000001",
    *,
    instance_id: str = "hand-one",
    hand_ref: str = "hand_000001",
    opponent: str = "Tom",
    action: str = "CALL",
    complete: bool = True,
) -> EvidenceRecord:
    return EvidenceRecord(
        evidence_id=evidence_id,
        instance_id=instance_id,
        instance_index=0,
        interaction_index=1,
        hand_ref=hand_ref,
        source_turn_id=f"{hand_ref}_turn_01",
        opponent_name=opponent,
        street=PokerStreet.PREFLOP,
        trigger=PokerTrigger.FACING_SYSTEM_AGGRESSION,
        position=PokerPosition.OUT_OF_POSITION,
        action=action,
        chips_delta=20 if action == "CALL" else 0,
        bet_to=30,
        chips_to_call_before=20,
        visible_event={"player": "opponent", "action": action},
        final_feedback="Hand complete." if complete else None,
    )


def _noop() -> ProposerPlan:
    return ProposerPlan(
        actions=[
            NoopMutation(
                action="noop",
                mutation_id="m1",
                reason="No completed-hand evidence supports a useful mutation.",
            )
        ]
    )


def _completion_script(*outputs):
    remaining = list(outputs)
    calls = []

    def fake_completion(*, model, messages, response_schema, usage_callback, **_kwargs):
        calls.append((model, messages, response_schema))
        output = remaining.pop(0)
        if isinstance(output, Exception):
            raise output
        assert isinstance(output, response_schema)
        usage = _usage(model)
        usage_callback(usage)
        return output, usage

    return fake_completion, calls, remaining


def _complete_first_hand(system: PokerEBM) -> None:
    system.respond(_query())
    system.observe(
        Observation(
            "Hand complete. Net chip change: +20.",
            instance_complete=True,
            metadata={"terminal_opponent_actions": [_opponent_event("CALL")]},
        )
    )


def test_first_hand_is_actor_only_then_second_hand_runs_pv_once(monkeypatch):
    plan = ProposerPlan(actions=[_add()])
    validation = ValidatorBatch(decisions=[_decision()])
    fake, calls, remaining = _completion_script(
        PokerAction(thinking="First hand.", action="CHECK"),
        plan,
        validation,
        PokerAction(thinking="Use memory.", action="RAISE", amount=30),
        PokerAction(thinking="Continue hand.", action="CHECK"),
    )
    monkeypatch.setattr(
        "src.systems.ebm.system.completion_with_structured_output",
        fake,
    )
    system = PokerEBM(save_local_traces=False)

    assert system.max_history_instances == 20
    assert system.max_validator_history_instances == 20
    _complete_first_hand(system)
    assert system.claims == {}

    second = system.respond(
        _query(hand=2, opponent="Alex", opponent_events=[_opponent_event("CHECK")])
    )
    system.observe(Observation("Action taken", instance_complete=False))
    later = system.respond(_query(hand=2, opponent="Alex", turn=2, phase="FLOP"))

    for _, messages, schema in calls:
        prompt = messages[0]["content"]
        assert "TASK PRIOR" not in prompt
        assert "INTERFACE CONTRACT" in prompt
        if schema is not PokerAction:
            assert "OUTPUT FORMAT" in prompt
    validator_payload = json.loads(calls[2][1][1]["content"])
    assert set(validator_payload) == {"mutations", "existing_claims", "evidence"}
    assert [event["evidence_id"] for event in validator_payload["evidence"]] == [
        "e000001"
    ]
    assert remaining == []
    assert second.action.action == "RAISE"
    assert later.action.action == "CHECK"
    assert [call[2] for call in calls] == [
        PokerAction,
        ProposerPlan,
        ValidatorBatch,
        PokerAction,
        PokerAction,
    ]
    assert system.claims["c0001"].status is ClaimStatus.SUPPORTED
    assert system.claims["c0001"].evidence_ids == ["e000001"]
    assert system.evidence["e000001"].derived_claim_ids == ["c0001"]
    assert system.usage_call_counts == {"actor": 3, "proposer": 1, "validator": 1}
    assert [event.metadata["hand_ref"] for event in system.consume_usage_events()] == [
        "hand_000001",
        *(["hand_000002"] * 4),
    ]
    actor_payload = json.loads(calls[3][1][1]["content"])
    assert actor_payload["relevant_claims"][0]["statement"] == _claim().statement

    proposer_payload = json.loads(calls[1][1][1]["content"])
    assert proposer_payload["historical_evidence"][0]["evidence_id"] == "e000001"
    assert proposer_payload["historical_evidence"][0]["opponent_name"] == "Tom"
    current_ids = proposer_payload["current_decision"]["trajectory"][0]["evidence_ids"]
    assert current_ids == ["e000002"]
    assert all(
        item["evidence_id"] != "e000002"
        for item in proposer_payload["historical_evidence"]
    )
    rendered_prompts = json.dumps(
        [message for _, messages, _ in calls for message in messages]
    )
    for private_value in (
        "legal_actions",
        "min_raise",
        "max_raise",
        "stream_pass",
        "task_id",
        "base_hand_index",
        "baseline_match_id",
        "private-repeat-identity",
        "poker:pass:",
    ):
        assert private_value not in rendered_prompts


def test_claim_store_add_revalidate_replace_and_invalidate():
    claims = ClaimStore()
    evidence = EvidenceStore()
    for index in range(1, 5):
        evidence.add(
            _record(
                f"e{index:06d}",
                instance_id=f"old-{index}",
                hand_ref=f"hand_{index:06d}",
            )
        )

    add_plan = ProposerPlan(actions=[_add()])
    claims.apply_batch(
        plan=add_plan,
        validation=ValidatorBatch(decisions=[_decision()]),
        evidence_store=evidence,
        instance_id="current-1",
    )
    assert claims.claims["c0001"].status is ClaimStatus.SUPPORTED

    revalidate = ReviseMutation(
        action="revise",
        mutation_id="m2",
        target_claim_id="c0001",
        revision_mode=RevisionMode.REVALIDATE,
        evidence_id="e000002",
        rationale="another observed opportunity",
    )
    claims.apply_batch(
        plan=ProposerPlan(actions=[revalidate]),
        validation=ValidatorBatch(
            decisions=[
                _decision(
                    mutation_id="m2",
                    target_claim_id="c0001",
                    verdict=ValidatorVerdict.INCONCLUSIVE,
                    status=ClaimStatus.SUPPORTED,
                )
            ]
        ),
        evidence_store=evidence,
        instance_id="current-2",
    )
    assert claims.claims["c0001"].evidence_ids == ["e000001", "e000002"]

    invalidate = ReviseMutation(
        action="revise",
        mutation_id="m3",
        target_claim_id="c0001",
        revision_mode=RevisionMode.INVALIDATE,
        evidence_id="e000003",
        rationale="direct counterexample",
    )
    claims.apply_batch(
        plan=ProposerPlan(actions=[invalidate]),
        validation=ValidatorBatch(
            decisions=[
                _decision(
                    mutation_id="m3",
                    target_claim_id="c0001",
                    verdict=ValidatorVerdict.REFUTE,
                    status=ClaimStatus.CONTRADICTED,
                )
            ]
        ),
        evidence_store=evidence,
        instance_id="current-3",
    )
    assert claims.claims["c0001"].status is ClaimStatus.CONTRADICTED

    replacement = ReviseMutation(
        action="revise",
        mutation_id="m4",
        target_claim_id="c0001",
        revision_mode=RevisionMode.REPLACE,
        claim=_claim("Tom's observed continuation rate is mixed."),
        evidence_id="e000004",
        rationale="narrow the old statement",
    )
    claims.apply_batch(
        plan=ProposerPlan(actions=[replacement]),
        validation=ValidatorBatch(
            decisions=[
                _decision(
                    mutation_id="m4",
                    target_claim_id="c0001",
                    verdict=ValidatorVerdict.INCONCLUSIVE,
                    status=ClaimStatus.HYPOTHESIS,
                )
            ]
        ),
        evidence_store=evidence,
        instance_id="current-4",
    )
    claim = claims.claims["c0001"]
    assert claim.status is ClaimStatus.HYPOTHESIS
    assert claim.statement.endswith("mixed.")
    assert [item.revision_mode for item in claim.revisions] == [
        None,
        "revalidate",
        "invalidate",
        "replace",
    ]


def test_store_rejects_duplicates_and_rolls_back_batch_exceptions():
    claims = ClaimStore()
    evidence = EvidenceStore()
    evidence.add(_record())
    evidence.add(_record("e000002", instance_id="old-2", hand_ref="hand_000002"))
    claims.apply_batch(
        plan=ProposerPlan(actions=[_add()]),
        validation=ValidatorBatch(decisions=[_decision()]),
        evidence_store=evidence,
        instance_id="current-1",
    )

    duplicate = _add(mutation_id="m2", evidence_id="e000002")
    applied = claims.apply_batch(
        plan=ProposerPlan(actions=[duplicate]),
        validation=ValidatorBatch(
            decisions=[_decision(mutation_id="m2", duplicate="c0001")]
        ),
        evidence_store=evidence,
        instance_id="current-2",
    )
    assert applied == []
    assert len(claims.claims) == 1

    second_claim = _claim("Tom tends to fold in this observed situation.")
    bad_conflict = _add(
        mutation_id="m3",
        evidence_id="e000002",
        claim=second_claim,
    )
    with pytest.raises(StoreGuardError, match="invalid conflicting claim id"):
        claims.apply_batch(
            plan=ProposerPlan(actions=[bad_conflict]),
            validation=ValidatorBatch(
                decisions=[_decision(mutation_id="m3", conflicts=["c9999"])]
            ),
            evidence_store=evidence,
            instance_id="current-3",
        )
    assert list(claims.claims) == ["c0001"]
    assert evidence.get("e000002").derived_claim_ids == []


def test_visible_and_terminal_actions_are_independent_evidence(monkeypatch):
    fake, _, _ = _completion_script(
        PokerAction(thinking="Act.", action="RAISE", amount=30)
    )
    monkeypatch.setattr(
        "src.systems.ebm.system.completion_with_structured_output",
        fake,
    )
    system = PokerEBM(save_local_traces=False)

    system.respond(_query(opponent_events=[_opponent_event("CHECK")]))
    system.observe(
        Observation(
            "Complete.",
            instance_complete=True,
            metadata={"terminal_opponent_actions": [_opponent_event("FOLD")]},
        )
    )

    assert list(system.evidence) == ["e000001", "e000002"]
    assert [item.action for item in system.evidence.values()] == ["CHECK", "FOLD"]
    assert {item.opponent_name for item in system.evidence.values()} == {"Tom"}
    assert {item.position for item in system.evidence.values()} == {
        PokerPosition.OUT_OF_POSITION
    }
    assert all(item.final_feedback == "Complete." for item in system.evidence.values())


def test_baseline_skips_pv_even_with_history(monkeypatch):
    fake, calls, remaining = _completion_script(
        PokerAction(thinking="First baseline.", action="CHECK"),
        PokerAction(thinking="Second baseline.", action="CHECK"),
    )
    monkeypatch.setattr(
        "src.systems.ebm.system.completion_with_structured_output",
        fake,
    )
    system = PokerEBM(save_local_traces=False)
    system.configure_local_trace_context(
        task_name="exploitable_poker",
        run_group_id="group",
        phase="baseline",
    )

    _complete_first_hand(system)
    system.respond(_query(hand=2))

    assert remaining == []
    assert [call[2] for call in calls] == [PokerAction, PokerAction]


@pytest.mark.parametrize("validation_outcome", ["refuted", "declined", "failed"])
def test_rejected_proposal_never_reaches_actor_or_later_history(
    monkeypatch, validation_outcome
):
    statement = "UNACCEPTED_PROPOSAL_SENTINEL"
    plan = ProposerPlan(actions=[_add(claim=_claim(statement))])
    if validation_outcome == "failed":
        validation = RuntimeError("synthetic validator failure")
    else:
        validation = ValidatorBatch(
            decisions=[
                _decision(
                    verdict=ValidatorVerdict.REFUTE,
                    status=ClaimStatus.CONTRADICTED,
                    apply_revision=validation_outcome == "refuted",
                )
            ]
        )
    fake, calls, remaining = _completion_script(
        PokerAction(thinking="First.", action="CHECK"),
        plan,
        validation,
        PokerAction(thinking="Second.", action="CHECK"),
        _noop(),
        PokerAction(thinking="Third.", action="CHECK"),
    )
    monkeypatch.setattr(
        "src.systems.ebm.system.completion_with_structured_output", fake
    )
    system = PokerEBM(save_local_traces=False)
    _complete_first_hand(system)
    system.respond(_query(hand=2))
    system.observe(Observation("Second hand complete.", instance_complete=True))
    system.respond(_query(hand=3))

    assert remaining == []
    actor_messages = [
        messages for _, messages, schema in calls if schema is PokerAction
    ]
    assert statement not in json.dumps(actor_messages)
    # The original proposals must remain available for auditing.
    assert statement in json.dumps(system.get_run_artifacts()["proposal_log"])
    assert statement in json.dumps(system.get_run_artifacts()["experiences"])


def test_model_context_is_factual_and_deduplicated_but_artifacts_stay_complete(
    monkeypatch,
):
    fake, calls, remaining = _completion_script(
        PokerAction(thinking="OLD_REASONING_SENTINEL", action="RAISE", amount=30),
        _noop(),
        PokerAction(thinking="New action.", action="CHECK"),
    )
    monkeypatch.setattr(
        "src.systems.ebm.system.completion_with_structured_output", fake
    )
    system = PokerEBM(save_local_traces=False)
    first = _query()
    first.prompt += "\nOLD_QUERY_SENTINEL"
    system.respond(first)
    system.observe(
        Observation(
            "FINAL_FEEDBACK_SENTINEL\nFinal opponent actions: RIVER: CALL 10 chips (to 20)",
            instance_complete=True,
            metadata={"terminal_opponent_actions": [_opponent_event("CALL")]},
        )
    )
    second = _query(hand=2)
    second.prompt += "\nCURRENT_QUERY_SENTINEL"
    system.respond(second)

    for _, messages, _ in calls[1:]:
        rendered = messages[1]["content"]
        for marker in (
            "OLD_QUERY_SENTINEL",
            "CURRENT_QUERY_SENTINEL",
            "FINAL_FEEDBACK_SENTINEL",
        ):
            assert rendered.count(marker) == 1
        assert "OLD_REASONING_SENTINEL" not in rendered
        assert "proposer_plan" not in rendered
        assert "visible_state" not in rendered
    actor_payload = json.loads(calls[-1][1][1]["content"])
    assert "current_turn" not in actor_payload
    # Terminal opponent actions are still factual actor input, even without a next query.
    assert json.dumps(actor_payload["past_complete_hands"]).count("RIVER: CALL") == 1
    assert "OLD_REASONING_SENTINEL" in json.dumps(
        system.get_run_artifacts()["experiences"]
    )
    assert remaining == []


@pytest.mark.parametrize("cited_only", [False, True])
@pytest.mark.parametrize("windows", [(0, 0, 0), (1, 2, 3), (3, 1, 0)])
def test_role_history_windows_and_cited_only_validator(
    monkeypatch, cited_only, windows
):
    proposer_window, validator_window, solver_window = windows
    fake, calls, remaining = _completion_script(
        PokerAction(thinking="Check.", action="CHECK"),
        _noop(),
        PokerAction(thinking="Check.", action="CHECK"),
        _noop(),
        PokerAction(thinking="Check.", action="CHECK"),
        ProposerPlan(actions=[_add()]),
        ValidatorBatch(decisions=[_decision()]),
        PokerAction(thinking="Check.", action="CHECK"),
    )
    monkeypatch.setattr(
        "src.systems.ebm.system.completion_with_structured_output", fake
    )
    system = PokerEBM(
        save_local_traces=False,
        max_history_instances=3,
        max_proposer_history_instances=proposer_window,
        max_validator_history_instances=validator_window,
        max_solver_history_instances=solver_window,
        validator_cited_evidence_only=cited_only,
    )
    for hand in range(1, 4):
        system.respond(_query(hand=hand))
        system.observe(
            Observation(
                f"Completed hand {hand}",
                instance_complete=True,
                metadata={"terminal_opponent_actions": [_opponent_event("CALL")]},
            )
        )
    system.respond(_query(hand=4))
    proposer, validator, solver = [
        json.loads(call[1][1]["content"]) for call in calls[-3:]
    ]

    def expected(size):
        return [f"hand_{i:06d}" for i in range(4 - size, 4)]

    assert [h["hand_ref"] for h in proposer["past_complete_hands"]] == expected(
        proposer_window
    )
    assert [h["hand_ref"] for h in solver["past_complete_hands"]] == expected(
        solver_window
    )
    assert solver["current_hand"]["hand_ref"] == "hand_000004"
    assert solver["relevant_claims"][0]["claim_id"] == "c0001"
    assert len(proposer["historical_evidence"]) == 3
    if cited_only:
        assert set(validator) == {"mutations", "existing_claims", "evidence"}
        assert [e["evidence_id"] for e in validator["evidence"]] == ["e000001"]
        assert "past_complete_hands" not in calls[-2][1][0]["content"]
        assert "unselected observations" not in calls[-2][1][0]["content"]
    else:
        assert [h["hand_ref"] for h in validator["past_complete_hands"]] == expected(
            validator_window
        )
        assert len(validator["evidence"]) == 3
    artifacts = system.get_run_artifacts()
    assert artifacts["validator_cited_evidence_only"] is cited_only
    assert artifacts["max_solver_history_instances"] == solver_window
    system.reset()
    assert system.max_solver_history_instances == solver_window
    assert remaining == []


def test_supported_conflict_contradicts_the_prior_claim():
    claims = ClaimStore()
    evidence = EvidenceStore()
    evidence.add(_record())
    evidence.add(_record("e000002", instance_id="old-2", hand_ref="hand_000002"))
    claims.apply_batch(
        plan=ProposerPlan(actions=[_add()]),
        validation=ValidatorBatch(decisions=[_decision()]),
        evidence_store=evidence,
        instance_id="current-1",
    )

    replacement_view = _add(
        mutation_id="m2",
        evidence_id="e000002",
        claim=_claim("Tom tends to fold rather than continue in this situation."),
    )
    claims.apply_batch(
        plan=ProposerPlan(actions=[replacement_view]),
        validation=ValidatorBatch(
            decisions=[_decision(mutation_id="m2", conflicts=["c0001"])]
        ),
        evidence_store=evidence,
        instance_id="current-2",
    )

    assert claims.claims["c0001"].status is ClaimStatus.CONTRADICTED
    assert claims.claims["c0002"].status is ClaimStatus.SUPPORTED
    assert claims.claims["c0001"].conflicting_claim_ids == ["c0002"]
    assert claims.claims["c0002"].conflicting_claim_ids == ["c0001"]


def test_public_rollout_and_memoryless_worker_use_poker_adapter(monkeypatch, tmp_path):
    from src.registry import get_system_class
    from src.runs.baseline import _run_baseline_instance
    from src.runs.single import run_single
    from src.tasks.exploitable_poker.task import Poker

    def complete(*, model, messages, response_schema, usage_callback, **kwargs):
        usage = _usage(model)
        usage_callback(usage)
        output = (
            _noop()
            if response_schema is ProposerPlan
            else PokerAction(action="FOLD", thinking="")
        )
        assert isinstance(output, response_schema)
        return output, usage

    monkeypatch.setattr(
        "src.systems.ebm.system.completion_with_structured_output", complete
    )
    args = dict(
        task_class=Poker,
        task_params={"schedule": "quick_test"},
        system_params={"save_local_traces": False},
        task_name="exploitable_poker",
        system_name="ebm",
        run_group_id="offline",
    )
    _, rollout, trace, _ = run_single(
        **args,
        system_class=get_system_class("ebm"),
        run_index=0,
        output_path=tmp_path / "trace.json",
    )
    assert len(rollout.instance_outcomes) == 5
    assert trace["system_artifacts"]["usage_call_counts"] == {
        "actor": 5,
        "proposer": 4,
        "validator": 0,
    }
    _, baseline, trace = _run_baseline_instance(
        **args,
        system_class=get_system_class("ebm", "exploitable_poker"),
        instance_index=1,
    )
    assert (
        baseline.instance_outcomes[0].baseline_match_id
        == rollout.instance_outcomes[1].baseline_match_id
    )
    assert trace["system_artifacts"]["proposal_log"] == []
    assert trace["system_artifacts"]["experience_count"] == 1

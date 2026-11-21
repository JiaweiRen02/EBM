"""Focused tests for the independent symbolic-v2 system."""

import json
import sqlite3

import pytest

from src.interface import Observation, Query, run_task
from src.systems.ebm.database_models import (
    AddMutation,
    ClaimContent,
    ClaimRecord,
    ClaimStatus,
    CurrentValidatorBatch,
    EvidenceRecord,
    ExperienceRecord,
    ProposerPlan,
    ReviseMutation,
    RevisionMode,
    ValidatorBatch,
    ValidatorDecision,
    ValidatorVerdict,
    VerificationSpec,
)
from src.systems.ebm.database import DatabaseEBM
from src.systems.ebm.stores import ClaimStore, EvidenceStore
from src.tasks.database_exploration.task import DatabaseAction, DatabaseExploration
from src.usage import UsageEvent


def _query(instance_id="q1", *, instance_index=0, queries_used=0):
    return Query(
        prompt=f"Question {instance_index + 1}/40\n\nQuestion for {instance_id}",
        response_schema=DatabaseAction,
        instance_id=instance_id,
        instance_index=instance_index,
        metadata={"queries_used": queries_used, "query_budget": 15},
    )


def _usage(model):
    return UsageEvent(
        call_type="completion",
        model=model,
        input_tokens=10,
        output_tokens=5,
        total_tokens=15,
    )


def _noop_plan():
    return ProposerPlan.model_validate(
        {
            "actions": [
                {
                    "action": "noop",
                    "mutation_id": "m1",
                    "reason": "nothing reusable",
                }
            ],
            "rationale": "",
        }
    )


def _active_add():
    return ProposerPlan(
        actions=[
            AddMutation(
                action="add",
                mutation_id="m1",
                claim=ClaimContent(
                    scope="dataset/table_a/column_x",
                    claim_key="table_a.column_x.unit",
                    statement="column_x is measured in seconds",
                ),
                verification=VerificationSpec(
                    sql="SELECT column_x FROM table_a LIMIT 5",
                    purpose="inspect representative values",
                    support_interpretation="values have a seconds-scale encoding",
                    refute_interpretation="values use a different encoding",
                ),
                rationale="the unit is a reusable prerequisite",
            )
        ]
    )


def test_first_question_runs_proposer_then_solver(monkeypatch):
    calls = []

    def fake_completion(*, model, response_schema, usage_callback, **_kwargs):
        calls.append(response_schema)
        usage = _usage(model)
        usage_callback(usage)
        if response_schema is ProposerPlan:
            return _noop_plan(), usage
        return DatabaseAction(action="ANSWER", content="42"), usage

    monkeypatch.setattr(
        "src.systems.ebm.system.completion_with_structured_output",
        fake_completion,
    )
    system = DatabaseEBM(save_local_traces=False)

    response = system.respond(_query())

    assert response.action == DatabaseAction(action="ANSWER", content="42")
    assert calls == [ProposerPlan, DatabaseAction]
    assert system.get_run_artifacts()["usage_call_counts"] == {
        "proposer": 1,
        "validator": 0,
        "solver": 1,
    }


def test_guarded_db_proposal_records_failure_and_continues_with_solver(monkeypatch):
    def fake_completion(*, model, response_schema, **kwargs):
        if response_schema is ProposerPlan:
            return _active_add(), _usage(model)
        assert response_schema is DatabaseAction
        return DatabaseAction(action="ANSWER", content="42"), _usage(model)

    monkeypatch.setattr(
        "src.systems.ebm.system.completion_with_structured_output", fake_completion
    )
    system = DatabaseEBM(max_active_hypotheses=0, save_local_traces=False)
    assert system.respond(_query()).action.action == "ANSWER"
    artifacts = system.get_run_artifacts()
    assert artifacts["stage_failures"][0]["stage"] == "proposer"
    assert artifacts["stage_failures"][0]["error_type"] == "StoreGuardError"
    assert artifacts["proposal_log"][0]["plan"]["actions"][0]["action"] == "noop"
    assert artifacts["plan_rejections"] == []


@pytest.mark.parametrize("enable_stale", [False, True])
@pytest.mark.parametrize("enable_hypothesis", [True, False])
@pytest.mark.parametrize(
    "verdict", [ValidatorVerdict.SUPPORT, ValidatorVerdict.INCONCLUSIVE]
)
def test_active_hypothesis_is_validated_before_solver(
    monkeypatch, enable_stale, enable_hypothesis, verdict
):
    calls = []
    solver_payloads = []

    def fake_completion(
        *, model, messages, response_schema, usage_callback, temperature, **_kwargs
    ):
        assert temperature == 0.0
        prompt = messages[0]["content"]
        assert "TASK PRIOR" not in prompt
        assert "INTERFACE CONTRACT" in prompt
        assert "OUTPUT FORMAT" in prompt
        calls.append(response_schema)
        usage = _usage(model)
        usage_callback(usage)
        if response_schema is ProposerPlan:
            return _active_add(), usage
        if issubclass(response_schema, ValidatorBatch):
            return response_schema.model_validate(
                ValidatorBatch(
                    decisions=[
                        ValidatorDecision(
                            mutation_id="m1",
                            target_claim_id=None,
                            verdict=verdict,
                            resulting_status=(
                                ClaimStatus.SUPPORTED
                                if verdict is ValidatorVerdict.SUPPORT
                                else ClaimStatus.HYPOTHESIS
                            ),
                            apply_revision=True,
                            rationale="the observed values directly support the claim",
                        )
                    ]
                ).model_dump()
            ), usage
        solver_payloads.append(json.loads(messages[-1]["content"]))
        return DatabaseAction(action="ANSWER", content="42"), usage

    monkeypatch.setattr(
        "src.systems.ebm.system.completion_with_structured_output",
        fake_completion,
    )
    system = DatabaseEBM(
        enable_validator=True,
        save_local_traces=False,
        temperature=0.0,
        enable_stale=enable_stale,
        enable_hypothesis=enable_hypothesis,
    )
    assert system.max_history_instances == 20
    assert (
        system.max_solver_history_instances
        == system.max_proposer_history_instances
        == 20
    )
    query = _query()

    verification = system.respond(query)
    assert verification.action.action == "QUERY"
    assert verification.metadata["stage"] == "verification"
    system.observe(
        Observation(
            content="Query result (1/15 queries used, 14 remaining):\n\ncolumn_x\n1",
            instance_complete=False,
            metadata={"instance_complete": False},
        ),
        _query(queries_used=1),
    )

    assert "c0001" in system.claims
    assert "c0001" in system._current_claim_ids
    assert system.evidence["e000001"].derived_claim_ids == ["c0001"]
    answer = system.respond(_query(queries_used=1))
    assert answer.metadata["stage"] == "solver"
    assert calls == [
        ProposerPlan,
        ValidatorBatch if enable_stale else CurrentValidatorBatch,
        DatabaseAction,
    ]

    assert [c["claim_id"] for c in solver_payloads[0]["schema_claims"]] == ["c0001"]
    system.observe(Observation(content="Complete", instance_complete=True))
    retained = enable_hypothesis or verdict is ValidatorVerdict.SUPPORT
    assert ("c0001" in system.claims) is retained
    system._start_instance(_query("q2", instance_index=1))
    for context in (system._proposer_claim_context(), system._solver_claim_context()):
        assert any(c["claim_id"] == "c0001" for c in context) is retained


def test_zero_solver_history_keeps_proposer_history_and_current_trajectory(monkeypatch):
    proposer_payloads = []
    solver_payloads = []

    def fake_completion(*, model, messages, response_schema, usage_callback, **_kwargs):
        usage = _usage(model)
        usage_callback(usage)
        payload = json.loads(messages[-1]["content"])
        if response_schema is ProposerPlan:
            proposer_payloads.append(payload)
            return _noop_plan(), usage
        solver_payloads.append(payload)
        if len(solver_payloads) == 1:
            return DatabaseAction(action="QUERY", content="SELECT 1"), usage
        return DatabaseAction(action="ANSWER", content="1"), usage

    monkeypatch.setattr(
        "src.systems.ebm.system.completion_with_structured_output",
        fake_completion,
    )
    system = DatabaseEBM(
        max_proposer_history_instances=1,
        max_solver_history_instances=0,
        save_local_traces=False,
    )
    system.experiences.append(
        ExperienceRecord(
            instance_id="q1",
            instance_index=0,
            question="Historical question",
            final_feedback="Question 1: CORRECT!",
        )
    )

    query_action = system.respond(_query("q2", instance_index=1))
    assert query_action.action.action == "QUERY"
    system.observe(
        Observation(
            content="Query result (1/15 queries used, 14 remaining):\n\nvalue\n1",
            instance_complete=False,
        ),
        _query("q2", instance_index=1, queries_used=1),
    )
    system.respond(_query("q2", instance_index=1, queries_used=1))

    assert len(proposer_payloads[0]["past_complete_experiences"]) == 1
    assert solver_payloads[0]["past_complete_experiences"] == []
    assert solver_payloads[1]["past_complete_experiences"] == []
    assert solver_payloads[0]["current_trajectory"] == []
    assert solver_payloads[1]["current_trajectory"][-1]["content"].endswith("value\n1")


@pytest.mark.parametrize(
    "enable_stale", [None, False, True], ids=["default", "off", "on"]
)
@pytest.mark.parametrize("instance_index", [2, 20, 25])
@pytest.mark.parametrize("environment_changed", [None, False, True])
def test_environment_change_respects_stale_switch(
    monkeypatch, instance_index, environment_changed, enable_stale
):
    def fake_completion(*, model, response_schema, usage_callback, **_kwargs):
        usage = _usage(model)
        usage_callback(usage)
        if response_schema is ProposerPlan:
            return _noop_plan(), usage
        return DatabaseAction(action="ANSWER", content="42"), usage

    monkeypatch.setattr(
        "src.systems.ebm.system.completion_with_structured_output",
        fake_completion,
    )
    system = DatabaseEBM(
        save_local_traces=False,
        **({} if enable_stale is None else {"enable_stale": enable_stale}),
    )
    for index, status in enumerate(
        [ClaimStatus.HYPOTHESIS, ClaimStatus.SUPPORTED, ClaimStatus.CONTRADICTED],
        start=1,
    ):
        system.claims[f"c{index:04d}"] = ClaimRecord(
            claim_id=f"c{index:04d}",
            scope="s",
            claim_key=f"k{index}",
            statement=f"fact {index}",
            status=status,
            first_seen_instance_id="old",
            last_updated_instance_id="old",
        )

    query = _query(f"q{instance_index + 1}", instance_index=instance_index)
    # The public notice alone must not trigger automatic belief changes.
    query.prompt = (
        "NOTICE: The live database schema may have changed.\n\n" + query.prompt
    )
    if environment_changed is not None:
        query.metadata["environment_changed"] = environment_changed
    response = system.respond(query)
    stale_enabled = enable_stale is not False
    assert response.metadata["enable_stale"] is stale_enabled

    applied = stale_enabled and environment_changed is True
    assert system.claims["c0001"].status is (
        ClaimStatus.STALE if applied else ClaimStatus.HYPOTHESIS
    )
    assert system.claims["c0002"].status is (
        ClaimStatus.STALE if applied else ClaimStatus.SUPPORTED
    )
    assert system.claims["c0003"].status is ClaimStatus.CONTRADICTED
    assert [item["claim_id"] for item in system.claim_store.solver_context()] == [
        "c0001",
        "c0002",
    ]
    assert system.get_run_artifacts()["drift_applied"] is applied
    assert system.get_run_artifacts()["enable_stale"] is stale_enabled


def test_revalidate_and_invalidate_keep_a_stable_claim_id():
    claims = ClaimStore()
    evidence = EvidenceStore()
    for evidence_id in ("e1", "e2", "e3"):
        evidence.add(
            EvidenceRecord(
                evidence_id=evidence_id,
                instance_id=evidence_id,
                instance_index=0,
                interaction_index=1,
                stage="solver",
                sql="SELECT 1",
                query_feedback="value\n1",
                successful=True,
                error_kind=None,
                final_feedback="CORRECT",
            )
        )

    add = ProposerPlan(
        actions=[
            AddMutation(
                action="add",
                mutation_id="m1",
                claim=ClaimContent(
                    scope="dataset/table_a",
                    claim_key="table_a.exists",
                    statement="table_a exists",
                ),
                evidence_id="e1",
                rationale="schema evidence",
            )
        ]
    )
    claims.apply_batch(
        plan=add,
        validation=ValidatorBatch(
            decisions=[
                ValidatorDecision(
                    mutation_id="m1",
                    verdict=ValidatorVerdict.SUPPORT,
                    resulting_status=ClaimStatus.SUPPORTED,
                    apply_revision=True,
                    rationale="supported",
                )
            ]
        ),
        evidence_store=evidence,
        instance_id="q1",
    )
    claims.mark_stale(instance_id="q21")

    revalidate = ProposerPlan(
        actions=[
            ReviseMutation(
                action="revise",
                mutation_id="m2",
                target_claim_id="c0001",
                revision_mode=RevisionMode.REVALIDATE,
                evidence_id="e2",
                rationale="post-drift check",
            )
        ]
    )
    claims.apply_batch(
        plan=revalidate,
        validation=ValidatorBatch(
            decisions=[
                ValidatorDecision(
                    mutation_id="m2",
                    target_claim_id="c0001",
                    verdict=ValidatorVerdict.SUPPORT,
                    resulting_status=ClaimStatus.SUPPORTED,
                    apply_revision=True,
                    rationale="still supported",
                )
            ]
        ),
        evidence_store=evidence,
        instance_id="q21",
    )
    assert claims.claims["c0001"].status is ClaimStatus.SUPPORTED

    invalidate = ProposerPlan(
        actions=[
            ReviseMutation(
                action="revise",
                mutation_id="m3",
                target_claim_id="c0001",
                revision_mode=RevisionMode.INVALIDATE,
                evidence_id="e3",
                rationale="new evidence refutes it",
            )
        ]
    )
    claims.apply_batch(
        plan=invalidate,
        validation=ValidatorBatch(
            decisions=[
                ValidatorDecision(
                    mutation_id="m3",
                    target_claim_id="c0001",
                    verdict=ValidatorVerdict.REFUTE,
                    resulting_status=ClaimStatus.CONTRADICTED,
                    apply_revision=True,
                    rationale="directly refuted",
                )
            ]
        ),
        evidence_store=evidence,
        instance_id="q22",
    )

    assert list(claims.claims) == ["c0001"]
    assert claims.claims["c0001"].status is ClaimStatus.CONTRADICTED
    assert [revision.action for revision in claims.claims["c0001"].revisions] == [
        "add",
        "drift",
        "revise",
        "revise",
    ]


def test_real_database_task_counts_active_hypothesis_query(monkeypatch, tmp_path):
    db_path = tmp_path / "products.db"
    connection = sqlite3.connect(db_path)
    connection.execute("CREATE TABLE products (name TEXT)")
    connection.execute("INSERT INTO products VALUES ('widget')")
    connection.commit()
    connection.close()
    questions_path = tmp_path / "questions.json"
    questions_path.write_text(
        json.dumps(
            [
                {
                    "question_id": "q1",
                    "question": "What is the first product?",
                    "answer": "widget",
                    "answer_type": "text",
                    "difficulty": "easy",
                    "sql": "SELECT name FROM products LIMIT 1",
                }
            ]
        ),
        encoding="utf-8",
    )

    def fake_completion(*, model, response_schema, usage_callback, **_kwargs):
        usage = _usage(model)
        usage_callback(usage)
        if response_schema is ProposerPlan:
            return ProposerPlan(
                actions=[
                    AddMutation(
                        action="add",
                        mutation_id="m1",
                        claim=ClaimContent(
                            scope="database/products table",
                            claim_key="products.readable",
                            statement="products is readable and contains names",
                        ),
                        verification=VerificationSpec(
                            sql="SELECT name FROM products LIMIT 1",
                            purpose="inspect one name",
                            support_interpretation="a name row is returned",
                            refute_interpretation="the table or name is unavailable",
                        ),
                        rationale="the table is relevant and reusable",
                    )
                ]
            ), usage
        if issubclass(response_schema, ValidatorBatch):
            return response_schema.model_validate(
                ValidatorBatch(
                    decisions=[
                        ValidatorDecision(
                            mutation_id="m1",
                            verdict=ValidatorVerdict.SUPPORT,
                            resulting_status=ClaimStatus.SUPPORTED,
                            apply_revision=True,
                            rationale="the row directly supports the atomic claim",
                        )
                    ]
                ).model_dump()
            ), usage
        return DatabaseAction(action="ANSWER", content="widget"), usage

    monkeypatch.setattr(
        "src.systems.ebm.system.completion_with_structured_output",
        fake_completion,
    )
    task = DatabaseExploration(
        db_path=str(db_path),
        questions_path=str(questions_path),
        num_questions=1,
        max_queries_per_question=15,
    )
    system = DatabaseEBM(enable_validator=True, save_local_traces=False)

    result = run_task(task, system, show_progress=False)

    assert result.metrics["correct"] == 1
    assert result.metrics["total_queries"] == 1
    assert system.claims["c0001"].status is ClaimStatus.SUPPORTED
    assert system.evidence["e000001"].final_feedback is not None
    assert system.get_run_artifacts()["usage_call_counts"] == {
        "proposer": 1,
        "validator": 1,
        "solver": 1,
    }


def test_raw_history_only_keeps_current_claims_and_stored_provenance(monkeypatch):
    from copy import deepcopy

    payloads = {}

    def fake_completion(*, model, messages, response_schema, usage_callback, **_kwargs):
        usage = _usage(model)
        usage_callback(usage)
        payloads[response_schema] = json.loads(messages[-1]["content"])
        if response_schema is ProposerPlan:
            return _noop_plan(), usage
        return DatabaseAction(action="QUERY", content="SELECT 2"), usage

    monkeypatch.setattr(
        "src.systems.ebm.system.completion_with_structured_output",
        fake_completion,
    )
    system = DatabaseEBM(save_local_traces=False)
    system.claims["c0001"] = ClaimRecord(
        claim_id="c0001",
        scope="table",
        claim_key="table.fact",
        statement="current fact",
        status=ClaimStatus.SUPPORTED,
        first_seen_instance_id="q1",
        last_updated_instance_id="q1",
        evidence_ids=["e-old"],
    )
    system.experiences.append(
        ExperienceRecord(
            instance_id="q1",
            instance_index=0,
            question="old question",
            proposer_plan={
                "actions": [
                    {
                        "mutation_id": "m-old",
                        "claim": {"statement": "old rejected proposal"},
                    }
                ]
            },
            trajectory=[
                {
                    "type": "action",
                    "stage": "verification",
                    "action": "QUERY",
                    "content": "SELECT 1",
                    "evidence_id": "e-old",
                    "mutation_id": "m-old",
                },
                {
                    "type": "observation",
                    "stage": "verification",
                    "content": "value\n1",
                    "instance_complete": False,
                },
            ],
            final_feedback="old feedback",
        )
    )
    original = deepcopy(system.experiences)
    original_claims = deepcopy(system.claims)
    system.respond(_query("q2", instance_index=1))
    for payload, claims_key in [
        (payloads[ProposerPlan], "existing_claims"),
        (payloads[DatabaseAction], "schema_claims"),
    ]:
        [claim] = payload[claims_key]
        assert claim["claim_id"] == "c0001" and claim["status"] == "SUPPORTED"
        [history] = payload["past_complete_experiences"]
        assert history["question"] == "old question"
        assert history["final_feedback"] == "old feedback"
        assert history["trajectory"][0]["content"] == "SELECT 1"
        assert history["trajectory"][1]["content"] == "value\n1"
        assert ("proposer_plan" in history) is False
        assert ("old rejected proposal" in json.dumps(payload)) is False
        for key in ("evidence_id", "mutation_id"):
            assert (key in history["trajectory"][0]) is False
    # The current trajectory also displays only raw task action/observation fields.
    system.observe(Observation(content="value\n2", instance_complete=False))
    system.respond(_query("q2", instance_index=1, queries_used=1))
    current = payloads[DatabaseAction]["current_trajectory"]
    assert current[0]["content"] == "SELECT 2" and current[1]["content"] == "value\n2"
    assert ("evidence_id" in current[0]) is False
    assert system.experiences == original
    assert system.claims == original_claims
    assert system._active_experience.trajectory[0]["evidence_id"] == "e000001"
    system.reset()
    assert not system.claims and not system.experiences

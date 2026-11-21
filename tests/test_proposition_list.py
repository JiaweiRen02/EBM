"""Behavioral contracts for the independent, status-free rebuttal learner."""

import importlib
import json

import pytest

from src.interface import Observation, Query
from src.tasks.database_exploration.task import DatabaseAction
from src.usage import UsageEvent

PACKAGE = "src.systems.proposition-list"
system_module = importlib.import_module(f"{PACKAGE}.system")
models = importlib.import_module(f"{PACKAGE}.models")
stores = importlib.import_module(f"{PACKAGE}.stores")
System = system_module.PropositionListSystem


def content(statement="amounts are in cents", key="amount.unit"):
    return {"scope": "payments", "key": key, "statement": statement}


def proposal(target=None, *, evidence_id="e1", verification=None, mutation_id="m1"):
    return {
        "action": "review" if target else "add",
        "mutation_id": mutation_id,
        **({"target_id": target} if target else {"proposition": content()}),
        "evidence_id": evidence_id,
        "verification": verification,
        "rationale": "Inspect the observed units",
    }


def decision(outcome="accept", mutation_id="m1"):
    return {
        "mutation_id": mutation_id,
        "decision": outcome,
        "proposition": content("amounts are in dollars")
        if outcome == "modify"
        else None,
        "rationale": "The supplied SQL result establishes the units",
    }


def plan(*actions):
    return models.ProposerPlan.model_validate({"actions": list(actions)})


def batch(*decisions):
    return models.ValidatorBatch.model_validate({"decisions": list(decisions)})


def query(index=0, used=0, budget=15, **metadata):
    return Query(
        prompt=f"Question {index + 1}: inspect payments",
        response_schema=DatabaseAction,
        instance_id=f"q{index}",
        instance_index=index,
        metadata={"queries_used": used, "query_budget": budget, **metadata},
    )


def make_system(**kwargs):
    return System(
        context_token_limit=20_000,
        max_tokens=100,
        reserve_tokens=10,
        save_local_traces=False,
        **kwargs,
    )


def install(store, statement="amounts are in cents", key="amount.unit"):
    action = proposal()
    action["proposition"] = content(statement, key)
    store.apply_batch(plan(action), batch(decision()))
    return next(reversed(store.propositions))


def experience(index, value="100"):
    return models.ExperienceRecord(
        instance_id=f"q{index}",
        instance_index=index,
        question=f"past question {index}",
        trajectory=[
            {
                "type": "action",
                "stage": "solver",
                "action": "QUERY",
                "content": f"SELECT {index}",
                "interaction_index": index + 1,
            },
            {
                "type": "observation",
                "stage": "solver",
                "content": value,
                "instance_complete": False,
            },
        ],
        final_feedback="done",
    )


def mock_provider(monkeypatch, respond):
    calls = []

    def complete(*, model, messages, response_schema, usage_callback, **kwargs):
        assert (
            "TASK PRIOR"
            not in "\n".join(message["content"] for message in messages).upper()
        )
        payload = json.loads(messages[-1]["content"])
        calls.append((response_schema.__name__, model, payload, messages[0]["content"]))
        usage = UsageEvent(
            call_type="completion",
            model=model,
            input_tokens=10,
            output_tokens=5,
            total_tokens=15,
        )
        usage_callback(usage)
        return respond(response_schema, payload), usage

    monkeypatch.setattr(system_module, "completion_with_structured_output", complete)
    return calls


@pytest.mark.parametrize("existing", [False, True])
@pytest.mark.parametrize("outcome", ["accept", "modify", "discard"])
def test_six_validator_operations(existing, outcome):
    store = stores.PropositionStore()
    target = install(store) if existing else None
    store.apply_batch(plan(proposal(target)), batch(decision(outcome)))
    if outcome == "discard":
        assert store.context() == []
    else:
        [record] = store.context()
        assert set(record) == {"proposition_id", "scope", "key", "statement"}
        assert record["statement"] == (
            "amounts are in dollars" if outcome == "modify" else "amounts are in cents"
        )
        if existing:
            assert record["proposition_id"] == target


def test_validator_sees_all_propositions_but_only_attached_evidence(monkeypatch):
    system = make_system(
        model="solver", proposer_model="proposer", validator_model="validator"
    )
    target = install(system.proposition_store)
    install(system.proposition_store, "unsubmitted proposition", "other")
    system.experiences = [experience(0), experience(1)]

    def respond(schema, payload):
        if schema is models.ProposerPlan:
            assert len(payload["propositions"]) == 2
            evidence = payload["historical_evidence"][-1]
            return plan(proposal(target, evidence_id=evidence["evidence_id"]))
        if schema is models.ValidatorBatch:
            assert set(payload) == {"proposals", "existing_propositions"}
            assert (
                payload["existing_propositions"] == system.proposition_store.context()
            )
            assert len(payload["existing_propositions"]) == 2
            [item] = payload["proposals"]
            assert item["evidence"]["sql"] == "SELECT 1"
            assert item["evidence"]["query_feedback"] == "100"
            assert item["existing_proposition"]["proposition_id"] == target
            assert "unsubmitted proposition" in json.dumps(
                payload["existing_propositions"]
            )
            assert "unsubmitted proposition" not in json.dumps(item)
            assert "past question" not in json.dumps(payload)
            return batch(decision("modify"))
        assert system._temporary_evidence == {}
        assert system._active_plan is None
        assert payload["propositions"][0]["statement"] == "amounts are in dollars"
        assert payload["propositions"][1]["statement"] == "unsubmitted proposition"
        return DatabaseAction(action="ANSWER", content="done")

    calls = mock_provider(monkeypatch, respond)
    system.respond(query(2, environment_changed=True))
    system.observe(Observation(content="done", instance_complete=True))
    assert [call[1] for call in calls] == ["proposer", "validator", "solver"]
    assert system.usage_call_counts == {"proposer": 1, "validator": 1, "solver": 1}
    snapshot = system.get_run_artifacts()
    for forbidden in ("status", "evidence_ids", "revisions", "proposer_plan"):
        assert forbidden not in json.dumps(
            snapshot["propositions"] + snapshot["experiences"]
        )
    assert not hasattr(system, "evidence_store")
    assert system._temporary_evidence == {}
    other = make_system()
    assert other.proposition_store.context() == []
    system.reset()
    assert system.proposition_store.context() == [] and system.experiences == []


def active_proposal(sql="SELECT 1", mutation_id="m1"):
    return proposal(
        mutation_id=mutation_id,
        evidence_id=None,
        verification={
            "sql": sql,
            "purpose": "inspect",
            "support_interpretation": "one",
            "refute_interpretation": "no row",
        },
    )


def noop():
    return plan({"action": "noop", "mutation_id": "noop", "reason": "nothing to add"})


def active_proposal_plan():
    return plan(active_proposal())


def test_real_database_query_budget_and_learning_order(monkeypatch, tmp_path):
    import sqlite3
    from src.interface import run_task
    from src.tasks.database_exploration.task import DatabaseExploration

    db_path = tmp_path / "payments.db"
    with sqlite3.connect(db_path) as connection:
        connection.execute("CREATE TABLE payments (amount INTEGER)")
        connection.execute("INSERT INTO payments VALUES (100)")
    questions_path = tmp_path / "questions.json"
    questions_path.write_text(
        json.dumps(
            [
                {
                    "question_id": "q1",
                    "question": "What is the amount?",
                    "answer": "100",
                    "answer_type": "numeric",
                    "difficulty": "easy",
                    "sql": "SELECT amount FROM payments",
                }
            ]
        )
    )
    system = make_system()

    def respond(schema, payload):
        if schema is models.ProposerPlan:
            return plan(active_proposal("SELECT amount FROM payments"))
        if schema is models.ValidatorBatch:
            assert "100" in payload["proposals"][0]["evidence"]["query_feedback"]
            return batch(decision())
        assert payload["queries_used"] == 1
        assert payload["remaining_query_budget"] == 14
        assert len(payload["current_trajectory"]) == 2
        assert len(payload["propositions"]) == 1
        return DatabaseAction(action="ANSWER", content="100")

    calls = mock_provider(monkeypatch, respond)
    task = DatabaseExploration(
        db_path=str(db_path),
        questions_path=str(questions_path),
        num_questions=1,
        max_queries_per_question=15,
    )
    result = run_task(task, system, show_progress=False)
    assert result.metrics["correct"] == 1
    assert result.metrics["total_queries"] == 1
    assert [item[0] for item in calls] == [
        "ProposerPlan",
        "ValidatorBatch",
        "DatabaseAction",
    ]
    assert system._temporary_evidence == {}

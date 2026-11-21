import json
import sqlite3

import pytest

from src.interface import Response
from src.tasks.database_exploration.task import DatabaseAction, DatabaseExploration
from src.tasks.schedules import get_task_schedule


ORDER = [
    1,
    14,
    2,
    4,
    8,
    7,
    28,
    5,
    10,
    12,
    15,
    16,
    17,
    18,
    24,
    29,
    20,
    25,
    27,
    19,
    9,
    6,
    23,
    3,
    11,
    13,
    21,
    22,
    26,
    30,
]


@pytest.fixture
def database_fixture(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    data = tmp_path / "data" / "database_exploration"
    data.mkdir(parents=True)
    with sqlite3.connect(data / "products.db") as conn:
        conn.execute("CREATE TABLE original_database (marker TEXT)")
    questions = [
        {
            "question_id": i,
            "question": f"Question {i}",
            "answer": f"answer-{i}",
            "answer_type": "text",
            "difficulty": "hard",
        }
        for i in range(1, 31)
    ]
    path = data / "questions.json"
    path.write_text(json.dumps(questions))
    return path


@pytest.mark.parametrize(
    ("schedule", "order"),
    [
        ("no_drift", list(range(1, 31))),
        ("learning_reuse", ORDER),
    ],
)
@pytest.mark.parametrize("run_index", [0, 3])
@pytest.mark.parametrize("variant", [None, "multi_group"])
def test_ordered_no_drift_full_stream(
    database_fixture, run_index, variant, schedule, order
):
    task = DatabaseExploration(schedule=schedule, run_index=run_index, variant=variant)
    try:
        query = task.reset()
        assert task.num_instances == 30
        assert not task._schema_drift_enabled
        assert task.rollout_schedule_spec.run_defaults.mode == "replicate"
        for index, question_id in enumerate(order):
            assert query.instance_id == str(question_id)
            assert query.instance_index == index
            assert query.metadata["schedule"] == schedule
            assert "NOTICE:" not in query.prompt
            assert "environment_changed" not in query.metadata
            step = task.step(
                Response(
                    action=DatabaseAction(
                        action="ANSWER", content=f"answer-{question_id}"
                    )
                )
            )
            assert step.instance_outcome.success
            assert step.instance_outcome.instance_id == str(question_id)
            assert step.done == (index == 29)
            assert not task._drift_applied
            query = step.next_query
    finally:
        task.evaluate()
    assert [q["question_id"] for q in json.loads(database_fixture.read_text())] == list(
        range(1, 31)
    )


@pytest.mark.parametrize("index", [0, 14, 20, 29])
def test_learning_reuse_baseline_alignment(database_fixture, index):
    task = DatabaseExploration(schedule="learning_reuse")
    try:
        query = task.reset_baseline_instance(index)
        assert query.instance_id == str(ORDER[index])
        assert query.instance_index == index
        assert query.metadata["schedule"] == "learning_reuse"
        assert not task._drift_applied
    finally:
        task.evaluate()


def test_multi_group_keeps_original_order(database_fixture):
    task = DatabaseExploration(variant="multi_group")
    try:
        task.reset()
        assert [q["question_id"] for q in task.instances] == list(range(1, 31))
    finally:
        task.evaluate()


@pytest.mark.parametrize(
    ("question_ids", "message"),
    [
        ([1] * 14, "must be unique"),
        ([1, 14], "matching its num_questions"),
        (["1", *ORDER[1:14]], "integer question_ids"),
        (None, "integer question_ids"),
    ],
)
def test_invalid_schedule_order_is_rejected(monkeypatch, question_ids, message):
    spec = get_task_schedule("database_exploration", "learning_reuse").model_copy(
        deep=True
    )
    spec.stages[0].schedule["question_ids"] = question_ids
    monkeypatch.setattr(
        "src.tasks.database_exploration.task.get_task_schedule", lambda *args: spec
    )
    with pytest.raises(ValueError, match=message):
        DatabaseExploration(schedule="learning_reuse")


def test_missing_scheduled_question_is_rejected(database_fixture):
    questions = json.loads(database_fixture.read_text())
    database_fixture.write_text(json.dumps(questions[:-1]))
    task = DatabaseExploration(schedule="learning_reuse")
    try:
        with pytest.raises(ValueError, match="Scheduled question_ids not found:.*30"):
            task.reset()
    finally:
        task.evaluate()


def test_learning_reuse_rejects_drift_variant():
    with pytest.raises(ValueError, match="require a no-drift variant"):
        DatabaseExploration(schedule="learning_reuse", variant="schema_drift")

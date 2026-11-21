"""Offline memory updates using the public DB and Poker task protocols."""

from dataclasses import replace
import json
from pathlib import Path
import sqlite3
from typing import Any

import pytest
from src.interface import Observation, Query, Response
from src.registry import get_system_class
from src.systems.ace.stream import StreamACE
from src.systems.dc.system import DynamicCheatsheetSystem
from src.systems.icl.stream import StreamICL
from src.systems.mem0.stream import MEMORY_BLOCK_HEADER, StreamMem0
from src.tasks.database_exploration.task import DatabaseAction, DatabaseExploration
from src.tasks.exploitable_poker.task import Poker, PokerAction
from src.tasks.schedules import get_task_schedule
from src.vendors.ace.playbook_utils import apply_curator_operations


def _selected_query(task, canonical_index: int) -> Query:
    task.build_canonical_run_state()
    task.select_run_instances([canonical_index])
    return task.build_current_query()


def poker_query(
    *,
    hand_number: int = 1,
    phase: str | None = None,
) -> Query:
    canonical_index = hand_number - 1
    query = _selected_query(Poker(schedule="three_opponents_60"), canonical_index)
    current_phase = str((query.metadata or {}).get("phase", "PREFLOP"))
    if phase is None or phase == current_phase:
        return query
    return replace(
        query,
        prompt=query.prompt.replace(current_phase, phase, 1),
        metadata={**(query.metadata or {}), "phase": phase},
    )


def database_fixture_paths(root: Path) -> tuple[Path, Path]:
    root.mkdir(parents=True, exist_ok=True)
    db_path = root / "products.db"
    connection = sqlite3.connect(db_path)
    connection.execute(
        "CREATE TABLE IF NOT EXISTS products "
        "(question_id INTEGER PRIMARY KEY, value TEXT)"
    )
    connection.executemany(
        "INSERT OR REPLACE INTO products VALUES (?, ?)",
        [(index, f"value-{index:02d}") for index in range(1, 31)],
    )
    connection.commit()
    connection.close()

    questions = [
        {
            "question_id": index,
            "question": f"What is the value for question {index}?",
            "answer": f"value-{index:02d}",
            "answer_type": "text",
            "difficulty": "easy",
            "sql": f"SELECT value FROM products WHERE question_id = {index}",
        }
        for index in range(1, 31)
    ]
    questions_path = root / "questions.json"
    questions_path.write_text(json.dumps(questions), encoding="utf-8")
    return db_path, questions_path


def database_exploration_query(
    root: Path,
    *,
    question_number: int = 1,
    queries_used: int = 0,
) -> Query:
    db_path, questions_path = database_fixture_paths(root)
    task = DatabaseExploration(
        db_path=str(db_path),
        questions_path=str(questions_path),
    )
    query = _selected_query(task, question_number - 1)
    if queries_used == 0:
        return query
    return replace(
        query,
        prompt=query.prompt.replace(
            "Queries used so far this question: 0/15",
            f"Queries used so far this question: {queries_used}/15",
        ),
        metadata={
            **(query.metadata or {}),
            "queries_used": queries_used,
            "query_budget": 15,
        },
    )


def poker_terminal_observation() -> Observation:
    return Observation(
        content="Hand 1 complete. You won 40 chips (4.00 BB).\nFinal opponent actions: RIVER: CALL 60",
        instance_complete=True,
        metadata={
            "terminal_opponent_actions": [
                {
                    "player": "opponent",
                    "action": "CALL",
                    "amount": None,
                    "street": "RIVER",
                    "chips_delta": 60,
                    "bet_to": 60,
                    "chips_to_call_before": 60,
                    "private_policy": "do-not-expose",
                }
            ],
            "private_terminal": "do-not-expose",
        },
    )


class DummyUsage:
    input_tokens = 11


class FakeMemory:
    def __init__(self) -> None:
        self.search_calls: list[dict[str, Any]] = []
        self.add_calls: list[dict[str, Any]] = []
        self.search_results: list[dict[str, Any]] = []
        self.memories: list[dict[str, Any]] = []
        self.add_error: Exception | None = None
        self.search_error: Exception | None = None

    def search(self, query: str, **kwargs: Any) -> dict[str, Any]:
        self.search_calls.append({"query": query, **kwargs})
        if self.search_error is not None:
            raise self.search_error
        return {"results": list(self.search_results)}

    def add(
        self,
        messages: list[dict[str, str]],
        **kwargs: Any,
    ) -> list[dict[str, str]]:
        self.add_calls.append({"messages": messages, **kwargs})
        if self.add_error is not None:
            raise self.add_error
        return [{"id": "operation-1", "memory": "stored", "event": "ADD"}]

    def get_all(self, **kwargs: Any) -> dict[str, Any]:
        self.get_all_call = kwargs
        return {"results": list(self.memories)}


def _feedback(content: str, *, complete: bool) -> Observation:
    return Observation(
        content=content,
        instance_complete=complete,
        metadata={"instance_complete": complete},
    )


def _assert_no_private_stream_context(*texts: str) -> None:
    combined = "\n".join(texts)
    for forbidden in (
        "stream_pass",
        "baseline_match_id",
        ":pass:",
        "replayed twice",
    ):
        assert forbidden not in combined


@pytest.fixture
def fake_system(monkeypatch):
    created: list[FakeMemory] = []

    def create_memory(_self):
        memory = FakeMemory()
        created.append(memory)
        return memory

    provider_calls: list[tuple[list[dict[str, Any]], type[Any]]] = []
    provider_actions = [DatabaseAction(action="ANSWER", content="ok")]

    def fake_completion(model, messages, response_schema, **kwargs):
        del model, kwargs
        provider_calls.append((messages, response_schema))
        return provider_actions.pop(0), DummyUsage()

    monkeypatch.setattr(StreamMem0, "_create_mem0", create_memory)
    monkeypatch.setattr(
        "src.systems.icl.stream.completion_with_structured_output",
        fake_completion,
    )
    system = StreamMem0(
        model="test-model",
        provider_mode="litellm_chat",
        save_local_traces=False,
    )
    return system, created, provider_calls, provider_actions


def test_database_exploration_uses_native_identity_and_global_memory(
    fake_system, tmp_path
):
    system, created, _, provider_actions = fake_system
    memory = created[0]
    provider_actions[:] = [DatabaseAction(action="ANSWER", content="value-01")]
    query = database_exploration_query(tmp_path)

    response = system.respond(query)

    assert response.metadata["task_name"] == "database_exploration"
    assert response.metadata["task_id"] == "database_exploration"
    assert response.metadata["question_id"] == 1
    assert response.metadata["source_question_id"] == (
        "database_exploration:question:1"
    )
    assert "baseline_match_id" not in response.metadata

    system.observe(_feedback("CORRECT!", complete=True))

    assert memory.add_calls[0]["metadata"]["task_id"] == "database_exploration"
    assert memory.add_calls[0]["metadata"]["source_question_id"] == (
        "database_exploration:question:1"
    )
    assert "baseline_match_id" not in memory.add_calls[0]["metadata"]
    assert system.memory_write_attempts_by_task == {"database_exploration": 1}
    assert system.memory_write_attempts_by_question == {
        "database_exploration:question:1": 1
    }


def test_poker_uses_global_memory_and_clears_short_term_state_per_hand(
    fake_system,
):
    system, created, provider_calls, provider_actions = fake_system
    memory = created[0]
    memory.search_results = [
        {
            "id": "calling-station-memory",
            "memory": "Tom calls too widely; value bet strong made hands.",
            "score": 0.93,
            "metadata": {
                "task_id": "calling_station",
                "source_question_id": (
                    "poker:calling_station:hand:stage0_seed42_hand1"
                ),
            },
        }
    ]
    provider_actions[:] = [
        PokerAction(thinking="Raise for value.", action="RAISE", amount=30),
        PokerAction(thinking="Continue for value.", action="RAISE", amount=60),
    ]
    first_query = poker_query(hand_number=1)

    first_response = system.respond(first_query)

    assert provider_calls[0][1] is PokerAction
    assert first_response.action.action == "RAISE"
    assert first_response.metadata["task_name"] == "exploitable_poker"
    assert first_response.metadata["task_id"] == "calling_station"
    assert first_response.metadata["source_question_id"] == (
        "poker:calling_station:hand:stage0_seed42_hand1"
    )
    assert first_response.metadata["baseline_match_id"] == (
        "poker:calling_station:hand:stage0_seed42_hand1"
    )
    assert MEMORY_BLOCK_HEADER in provider_calls[0][0][-1]["content"]
    assert "Tom calls too widely" in provider_calls[0][0][-1]["content"]
    assert "heads-up Texas Hold'em" in provider_calls[0][0][0]["content"]

    system.observe(_feedback("Action taken", complete=False))

    assert memory.add_calls[0]["metadata"]["task_id"] == "calling_station"
    assert memory.add_calls[0]["metadata"]["source_question_id"] == (
        "poker:calling_station:hand:stage0_seed42_hand1"
    )
    assert memory.add_calls[0]["messages"][1]["content"] == (
        '{"thinking":"Raise for value.","action":"RAISE","amount":30}'
    )

    second_query = poker_query(hand_number=1, phase="FLOP")
    system.respond(second_query)

    second_search = memory.search_calls[1]["query"]
    assert "PREVIOUS RESPONSE:" in second_search
    assert '"action":"RAISE"' in second_search
    assert "PREVIOUS FEEDBACK: Action taken" in second_search
    assert "CURRENT QUERY:" in second_search

    observation = poker_terminal_observation()
    system.observe(observation)

    feedback = memory.add_calls[1]["messages"][-1]
    assert feedback["role"] == "user"
    assert f"FEEDBACK: {observation.content}" in feedback["content"]
    assert feedback["content"].count("RIVER: CALL 60") == 1
    assert '"action": "CALL"' not in feedback["content"]
    assert '"street": "RIVER"' not in feedback["content"]
    assert '"chips_delta": 60' not in feedback["content"]
    assert "do-not-expose" not in feedback["content"]
    assert memory.add_calls[1]["messages"][0]["content"] == first_query.prompt
    assert len(memory.add_calls[1]["messages"]) == 6
    assert system.memory_write_attempts_by_task == {"calling_station": 2}
    assert system.memory_write_attempts_by_question == {
        "poker:calling_station:hand:stage0_seed42_hand1": 2
    }
    assert system.messages == []
    assert system._last_turn_prompt is None


class FakeGenerator:
    def __init__(self, responses: list[str | Exception]) -> None:
        self.responses = list(responses)
        self.calls: list[dict] = []

    def generate(self, **kwargs):
        self.calls.append(kwargs)
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        try:
            payload = json.loads(response)
        except json.JSONDecodeError:
            payload = {}
        return (
            response,
            payload.get("bullet_ids", []),
            {
                "role": "generator",
                "call_id": kwargs["call_id"],
                "model": "test-model",
                "provider": "litellm_chat",
                "prompt": kwargs["question"],
                "response": response,
                "prompt_num_tokens": 10,
                "response_num_tokens": 5,
                "total_num_tokens": 15,
            },
        )


class FakeReflector:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    def reflect(self, **kwargs):
        self.calls.append(kwargs)
        response = json.dumps(
            {
                "reasoning": "Use visible aggregate feedback.",
                "error_identification": "Task scope may be wrong.",
                "root_cause_analysis": "Coordinates can be task-specific.",
                "correct_approach": "Respect the current task ID.",
                "key_insight": "Keep occupancy hypotheses task-scoped.",
                "bullet_tags": [],
            }
        )
        return (
            response,
            [],
            {
                "role": "reflector",
                "call_id": kwargs["call_id"],
                "model": "test-model",
                "provider": "litellm_chat",
                "prompt": kwargs["reasoning_trace"],
                "response": response,
                "prompt_num_tokens": 10,
                "response_num_tokens": 5,
                "total_num_tokens": 15,
            },
        )


class FakeCurator:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    def curate(self, **kwargs):
        self.calls.append(kwargs)
        operations = [
            {
                "type": "ADD",
                "section": "context_clues_and_indicators",
                "content": "For task_01, treat coordinates as local hypotheses.",
            }
        ]
        playbook, next_id = apply_curator_operations(
            kwargs["current_playbook"], operations, kwargs["next_global_id"]
        )
        return (
            playbook,
            next_id,
            operations,
            {
                "role": "curator",
                "call_id": kwargs["call_id"],
                "model": "test-model",
                "provider": "litellm_chat",
                "prompt": kwargs["question_context"],
                "response": json.dumps({"operations": operations}),
                "prompt_num_tokens": 10,
                "response_num_tokens": 5,
                "total_num_tokens": 15,
            },
        )


class StubStreamACE(StreamACE):
    def __init__(self, responses: list[str | Exception], **kwargs) -> None:
        kwargs.setdefault("save_local_traces", False)
        super().__init__(model="test-model", **kwargs)
        self.generator = FakeGenerator(responses)
        self.reflector = FakeReflector()
        self.curator = FakeCurator()

    def _ensure_initialized(self) -> None:
        self._generator = self.generator
        self._reflector = self.reflector
        self._curator = self.curator


def database_action_response(*, action: str, content: str) -> str:
    return json.dumps(
        {
            "reasoning": "Use visible database evidence.",
            "bullet_ids": [],
            "final_answer": {"action": action, "content": content},
        }
    )


def test_ace_runs_database_question_and_updates_once_at_final_answer(tmp_path):
    system = StubStreamACE(
        [
            database_action_response(
                action="QUERY", content="SELECT value FROM products"
            ),
            database_action_response(action="ANSWER", content="value-01"),
        ],
        curate_every_n_updates=1,
    )
    first_query = database_exploration_query(tmp_path)

    first = system.respond(first_query)
    sql_result = "Query result (1/15 queries used, 14 remaining):\n\nvalue-01"
    next_query = database_exploration_query(tmp_path, queries_used=1)
    system.observe(
        Observation(content=sql_result, instance_complete=False),
        next_query=next_query,
    )
    second = system.respond(next_query)

    assert first.action == DatabaseAction(
        action="QUERY", content="SELECT value FROM products"
    )
    assert second.action == DatabaseAction(action="ANSWER", content="value-01")
    assert first.metadata["task_name"] == "database_exploration"
    assert system.update_count == 0
    assert len(system.episode_transcript) == 2

    terminal_feedback = (
        "Question 1: CORRECT!\nYour answer: value-01\nExploratory queries used: 1"
    )
    system.observe(
        Observation(
            content=terminal_feedback,
            instance_complete=True,
            metadata={"instance_complete": True},
        )
    )

    assert system.update_count == 1
    assert system.episode_transcript == []
    assert "database question accurately" in system.generator.calls[0]["question"]
    assert "schema discoveries" in system.generator.calls[0]["question"]
    reflection = system.reflector.calls[0]
    assert "complete visible database question" in reflection["question"]
    assert "schema drift" in reflection["question"]
    assert sql_result in reflection["reasoning_trace"]
    assert "SELECT value FROM products" in reflection["reasoning_trace"]
    assert terminal_feedback in reflection["environment_feedback"]
    curator_context = system.curator.calls[0]["question_context"]
    assert "schema discoveries" in curator_context
    assert "SELECT value FROM products" in curator_context
    assert terminal_feedback in curator_context


def test_poker_uses_poker_prompts_and_curates_complete_hand(monkeypatch):
    generator_calls = []
    curator_calls = []

    def fake_structured(model, messages, response_schema, **kwargs):
        generator_calls.append((model, messages, response_schema))
        return PokerAction(
            thinking="Value bet Tom.", action="RAISE", amount=30
        ), DummyUsage()

    def fake_curator(model, messages, **kwargs):
        curator_calls.append((model, messages))
        return (
            "<cheatsheet>\nVersion: 1\n\n"
            "OPPONENT-SPECIFIC EXPLOITS AND BETTING PATTERNS\n\n"
            "- Tom calls too widely; value bet strong ranges.\n"
            "</cheatsheet>",
            DummyUsage(),
        )

    monkeypatch.setattr(
        "src.systems.dc.system.completion_with_structured_output",
        fake_structured,
    )
    monkeypatch.setattr(
        "src.systems.dc.system.completion_with_cheatsheet_markdown",
        fake_curator,
    )
    system = DynamicCheatsheetSystem(model="test-model", save_local_traces=False)

    first = system.respond(poker_query(phase="PREFLOP"))
    system.observe(Observation(content="Tom calls.", instance_complete=False))
    system.respond(poker_query(phase="FLOP"))
    observation = poker_terminal_observation()
    system.observe(observation)

    assert first.metadata["task_name"] == "exploitable_poker"
    assert generator_calls[0][2] is PokerAction
    generator_system_prompt = generator_calls[0][1][0]["content"]
    generator_user_prompt = generator_calls[0][1][1]["content"]
    assert "Dynamic Cheatsheet system" in generator_system_prompt
    assert "heads-up Texas Hold'em" in generator_user_prompt
    assert "Opponent: Tom" in generator_user_prompt
    assert "OPPONENT-SPECIFIC EXPLOITS" in generator_user_prompt

    assert len(curator_calls) == 1
    curator_system_prompt = curator_calls[0][1][0]["content"]
    curator_user_prompt = curator_calls[0][1][1]["content"]
    assert "Dynamic Cheatsheet system" in curator_system_prompt
    assert "PREFLOP" in curator_user_prompt
    assert "FLOP" in curator_user_prompt
    assert "Tom calls." in curator_user_prompt
    assert "You won 40 chips" in curator_user_prompt
    assert curator_user_prompt.count("RIVER: CALL 60") == 1
    assert '"action": "CALL"' not in curator_user_prompt
    assert '"street": "RIVER"' not in curator_user_prompt
    assert '"chips_delta": 60' not in curator_user_prompt
    assert "do-not-expose" not in curator_user_prompt
    _assert_no_private_stream_context(
        generator_system_prompt,
        generator_user_prompt,
        curator_system_prompt,
        curator_user_prompt,
    )
    assert system.cheatsheet_version == 1


def test_icl_history_window_keeps_complete_poker_hands():
    system = StreamICL(
        model="test-model",
        context_token_limit=100_000,
        max_tokens=20_000,
        max_history_instances=1,
        save_local_traces=False,
    )
    system._add_message("user", "hand-1 preflop")
    system._add_message("assistant", "call")
    system.observe(Observation(content="flop dealt", instance_complete=False))
    system._add_message("user", "hand-1 flop")
    system._add_message("assistant", "check")
    system.observe(Observation(content="hand-1 result", instance_complete=True))

    assert any("hand-1 preflop" in message["content"] for message in system.messages)
    assert any("hand-1 flop" in message["content"] for message in system.messages)

    system._add_message("user", "hand-2 preflop")
    system._add_message("assistant", "fold")
    system.observe(Observation(content="hand-2 result", instance_complete=True))

    contents = [message["content"] for message in system.messages]
    assert all("hand-1" not in content for content in contents)
    assert contents == ["hand-2 preflop", "fold", "FEEDBACK: hand-2 result"]


def test_default_schedule_uses_five_replicated_runs():
    schedule = get_task_schedule("exploitable_poker", "three_opponents_60")

    assert schedule.run_defaults is not None
    assert schedule.run_defaults.runs == 5
    assert schedule.run_defaults.max_workers == 12
    assert schedule.run_defaults.mode == "replicate"
    assert [stage.schedule["num_instances"] for stage in schedule.stages] == [
        20,
        20,
        20,
    ]
    assert [stage.schedule["seed"] for stage in schedule.stages] == [42, 43, 45]


def test_button_first_action_describes_forced_blinds_without_fake_raise():
    task = Poker(schedule="three_opponents_60")
    task.build_canonical_run_state()
    task.select_run_instances([1])

    query = task.build_current_query()

    assert query.metadata["position"] == "Button / small blind"
    assert query.metadata["chips_to_call"] == 5
    assert "You posted small blind 5" in query.prompt
    assert "Opponent posted big blind 10" in query.prompt
    assert "Opponent raised to 10" not in query.prompt
    assert "You have 5 chips to call" in query.prompt


def test_query_exposes_street_scoped_actions_stacks_and_min_raise():
    task = Poker(schedule="three_opponents_60")
    task.build_canonical_run_state()
    task.select_run_instances([1])

    step = task.step(
        Response(action=PokerAction(thinking="complete the blind", action="CALL"))
    )

    assert step.next_query is not None
    query = step.next_query
    assert "PREFLOP: CHECK -> FLOP: CHECK" in query.prompt
    assert "Opponent chips: 990" in query.prompt
    assert "min raise to 10" in query.prompt
    assert "legal raise-to range" not in query.prompt
    assert query.metadata["opponent_chips"] == 990
    actions = query.metadata["opponent_actions_since_last_query"]
    assert [(action["street"], action["action"]) for action in actions] == [
        ("PREFLOP", "CHECK"),
        ("FLOP", "CHECK"),
    ]


def test_terminal_observation_exposes_public_opponent_fold():
    task = Poker(schedule="three_opponents_60")
    task.build_canonical_run_state()
    task.select_run_instances([40])
    query = task.build_current_query()

    step = task.step(
        Response(
            action=PokerAction(
                thinking="apply minimum pressure",
                action="RAISE",
                amount=query.metadata["min_raise"],
            )
        )
    )

    assert step.observation.instance_complete is True
    assert step.observation.content.count("Final opponent actions: PREFLOP: FOLD") == 1
    assert step.observation.metadata["terminal_opponent_actions"] == [
        {
            "player": "opponent",
            "action": "FOLD",
            "amount": None,
            "street": "PREFLOP",
            "chips_delta": 0,
            "bet_to": 10,
            "chips_to_call_before": 10,
        }
    ]


def test_system_timeout_scores_current_hand_zero_and_advances():
    task = Poker(schedule="three_opponents_60")
    query = task.reset()
    step = task.handle_system_error(
        query, RuntimeError("LLM call failed: Codex timed out after 300 seconds")
    )

    assert step is not None
    assert step.instance_outcome is not None
    assert step.instance_outcome.instance_id == query.instance_id
    assert step.instance_outcome.reward == 0.0
    assert step.instance_outcome.success is False
    assert step.instance_outcome.metadata["system_error"]["zero_credit"] is True
    assert step.observation.instance_complete is True
    assert step.next_query is not None
    assert step.next_query.instance_index == 1
    assert task.hands_played == 1
    assert task.system_profit == 0


@pytest.mark.parametrize("name", ["icl", "ace", "mem0"])
def test_other_tasks_keep_the_upstream_system(name):
    assert get_system_class(name, "sales_prediction") is get_system_class(name)
    for task in ("database_exploration", "exploitable_poker"):
        assert get_system_class(name, task) is not get_system_class(name)


@pytest.mark.parametrize(
    "name, task",
    [
        ("ebm", "sales_prediction"),
        ("dc", "sales_prediction"),
        ("proposition-list", "exploitable_poker"),
    ],
)
def test_unsupported_system_task_pair(name, task):
    with pytest.raises(ValueError, match="supports"):
        get_system_class(name, task)


@pytest.mark.parametrize(
    "name", ["icl", "ace", "mem0", "dc", "ebm", "proposition-list"]
)
def test_public_database_rollout(name, monkeypatch, tmp_path):
    from src.interface import run_task
    from src.usage import UsageEvent

    db_path, questions_path = database_fixture_paths(tmp_path)
    task = DatabaseExploration(
        db_path=str(db_path), questions_path=str(questions_path), num_questions=2
    )
    cls = get_system_class(name, task.name)
    params = {
        "model": "test-model",
        "context_token_limit": 60000,
        "max_tokens": 2000,
        "save_local_traces": False,
    }
    if name in {"icl", "mem0"}:
        params["provider_mode"] = "litellm_chat"
    usage = UsageEvent(
        call_type="completion",
        model="test-model",
        input_tokens=5,
        output_tokens=5,
        total_tokens=10,
    )
    answers = iter(["value-01", "value-02"])

    def complete(model, messages, response_schema, **kwargs):
        if response_schema is DatabaseAction:
            value = DatabaseAction(action="ANSWER", content=next(answers))
        else:
            value = response_schema.model_validate(
                {
                    "actions": [
                        {"action": "noop", "mutation_id": "m1", "reason": "No proposal"}
                    ]
                }
            )
        if kwargs.get("usage_callback"):
            kwargs["usage_callback"](usage)
        return value, usage

    for module in ("icl.stream", "ebm.system", "proposition-list.system", "dc.system"):
        monkeypatch.setattr(
            f"src.systems.{module}.completion_with_structured_output", complete
        )
    monkeypatch.setattr(StreamMem0, "_create_mem0", lambda self: FakeMemory())
    monkeypatch.setattr(
        "src.systems.dc.system.completion_with_cheatsheet_markdown",
        lambda **kwargs: ("<cheatsheet>Check the value column.</cheatsheet>", usage),
    )
    if name == "ace":
        generator = FakeGenerator(
            [
                database_action_response(action="ANSWER", content=f"value-{index:02d}")
                for index in (1, 2)
            ]
        )

        def set_roles(self):
            self._generator, self._reflector, self._curator = (
                generator,
                FakeReflector(),
                FakeCurator(),
            )

        monkeypatch.setattr(cls, "_ensure_initialized", set_roles)
    system = cls(**params)
    result = run_task(task, system, show_progress=False)
    assert [outcome.success for outcome in result.instance_outcomes] == [True, True]


@pytest.mark.parametrize(
    "schedule,hands", [("default", 120), ("three_opponents_60", 60), ("quick_test", 5)]
)
def test_full_poker_schedule_terminal_feedback(schedule, hands):
    task = Poker(schedule=schedule)
    query = task.reset()
    while True:
        legal = query.metadata["legal_actions"]
        action = "CHECK" if "CHECK" in legal else "CALL"
        step = task.step(Response(action=PokerAction(thinking="", action=action)))
        if step.observation.instance_complete:
            metadata = step.observation.metadata
            events = metadata["terminal_opponent_actions"]
            feedback = metadata.get("primary_feedback", step.observation.content)
            if events:
                line = "Final opponent actions: " + " -> ".join(
                    task._format_action_event(event) for event in events
                )
                assert feedback.count(line) == 1
            else:
                assert "Final opponent actions:" not in feedback
        if step.done:
            break
        query = step.next_query
    result = task.evaluate()
    assert len({o.baseline_match_id for o in result.instance_outcomes}) == hands
    assert len(result.metrics["loss_curve"]) == hands
    if schedule == "three_opponents_60":
        assert [h["variant_id"] for h in task.hand_history] == [
            "calling_station"
        ] * 20 + ["loose_aggressive"] * 20 + ["fit_or_fold"] * 20
        assert result.metrics["reference_bb_per_hand"] == pytest.approx(
            8.841666666666667
        )
    elif schedule == "quick_test":
        assert result.metrics["reference_bb_per_hand"] == 19.6
    else:
        assert result.metrics["reference_bb_per_hand"] == task.r_max


@pytest.mark.parametrize(
    "street, expected_cost, total", [("PREFLOP", 990, 1000), ("RIVER", 10, 10)]
)
def test_terminal_call_reports_chips_committed_before_payout(
    street, expected_cost, total
):
    task = Poker(schedule="three_opponents_60")
    query = task.reset_baseline_instance(0)
    while query.metadata["phase"] != street:
        action = "CHECK" if "CHECK" in query.metadata["legal_actions"] else "CALL"
        query = task.step(
            Response(action=PokerAction(thinking="", action=action))
        ).next_query
    step = task.step(
        Response(action=PokerAction(thinking="", action="RAISE", amount=total))
    )
    assert step.done and step.next_query is None
    [event] = step.observation.metadata["terminal_opponent_actions"]
    assert (event["action"], event["chips_delta"], event["bet_to"]) == (
        "CALL",
        expected_cost,
        total,
    )
    assert (
        step.observation.content.count(
            f"{street}: CALL {expected_cost} chips (to {total})"
        )
        == 1
    )


def test_failed_question_at_drift_boundary_advances_to_migrated_database(
    monkeypatch, tmp_path
):
    from src.tasks.database_exploration import task as db_module

    before, _ = database_fixture_paths(tmp_path)
    after = tmp_path / "migrated.db"
    with sqlite3.connect(after) as connection:
        connection.execute("CREATE TABLE post_migration(value INTEGER)")
    monkeypatch.setattr(db_module, "DEFAULT_DRIFTED_DB_PATH", after)
    task = DatabaseExploration(schedule="default")
    task.db_path = before
    try:
        task.build_canonical_run_state()
        task.select_run_instances([19, 20, 21])
        query = task.build_current_query()
        assert not query.metadata.get("environment_changed")
        step = task.handle_system_error(
            query, RuntimeError("LLM call failed: offline test")
        )
        assert (
            step.instance_outcome.reward == 0 and step.instance_outcome.success is False
        )
        assert (
            step.next_query.metadata["environment_changed"]
            and "NOTICE:" in step.next_query.prompt
        )
        response = Response(
            action=DatabaseAction(
                action="QUERY", content="SELECT count(*) FROM post_migration"
            )
        )
        step = task.step(response)
        assert (
            "0" in step.observation.content
            and step.next_query.metadata["queries_used"] == 1
        )
        assert not step.next_query.metadata.get("environment_changed")
    finally:
        task.evaluate()

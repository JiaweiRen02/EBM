"""Public ReAct mode and its model-visible conversation."""

import json

import pytest

from src.interface import Observation, Query
from src.registry import get_class_params, get_system_class
from src.systems.icl.react import REACT_SYSTEM_PROMPT, ReActDatabaseAction
from src.tasks.database_exploration.task import DatabaseAction
from src.tasks.exploitable_poker.task import PokerAction
from src.usage import UsageEvent


@pytest.mark.parametrize("task", ["database_exploration", "exploitable_poker"])
def test_public_method_defaults(task):
    names = ["ebm", "icl", "ace", "mem0", "dc"]
    if task == "database_exploration":
        names.append("proposition-list")
    for name in names:
        params = get_class_params(get_system_class(name, task))
        assert params["context_token_limit"]["default"] == 120_000
        assert params["max_tokens"]["default"] == 40_000
        assert params["reasoning_effort"]["default"] == "medium"
        if name == "icl":
            assert params["react"]["default"] is False
        else:
            assert "react" not in params


@pytest.mark.parametrize("react", [False, True])
@pytest.mark.parametrize(
    ("task", "task_schema"),
    [("database_exploration", DatabaseAction), ("exploitable_poker", PokerAction)],
)
def test_model_request_task_action_and_history(task, task_schema, react, monkeypatch):
    calls = []

    def complete(*, messages, response_schema, usage_callback=None, **kwargs):
        calls.append((messages, response_schema))
        assert kwargs["max_tokens"] == 40_000
        assert kwargs["reasoning_effort"] == "medium"
        fields = (
            {"action": "CHECK"}
            if task_schema is PokerAction
            else {"action": "QUERY", "content": "SELECT 1"}
        )
        if "thinking" in response_schema.model_fields:
            fields["thinking"] = "fixture explanation"
        event = UsageEvent(
            call_type="completion", model=kwargs["model"], output_tokens=10
        )
        if usage_callback:
            usage_callback(event)
        return response_schema(**fields), event

    monkeypatch.setattr(
        "src.systems.icl.stream.completion_with_structured_output", complete
    )
    system = get_system_class("icl", task)(
        **({"react": True} if react else {}),
        system_prompt="Custom text",
        max_history_instances=1,
        provider_mode="litellm_chat",
        save_local_traces=False,
    )
    query = Query("First decision", task_schema, instance_id="first")
    result = system.respond(query)
    assert type(result.action) is task_schema
    prefix = (
        REACT_SYSTEM_PROMPT + "\n\nAdditional system instructions:\n" if react else ""
    )
    assert calls[0][0] == [
        {"role": "system", "content": prefix + "Custom text"},
        {"role": "user", "content": query.prompt},
    ]
    assert calls[0][1] is (
        ReActDatabaseAction if react and task_schema is DatabaseAction else task_schema
    )
    assert ("thinking" in result.metadata) == react
    if react:
        assert result.metadata["thinking"] == "fixture explanation"
    system.observe(Observation("  Actual feedback  ", instance_complete=False))
    system.respond(query)
    previous = json.loads(calls[1][0][2]["content"])
    assert ("thinking" in previous) == (react or task_schema is PokerAction)
    assert calls[1][0][3] == {"role": "user", "content": "FEEDBACK: Actual feedback"}
    system.observe(Observation("Terminal feedback", instance_complete=True))
    system.respond(Query("Second decision", task_schema, instance_id="second"))
    system.observe(Observation("" if react else "Done", instance_complete=True))
    assert system.messages[0] == {"role": "user", "content": "Second decision"}
    assert len(system.consume_usage_events()) == 3
    system.reset()
    assert system.messages == []


def test_react_budget_counts_prompt_and_schema_and_evicts_whole_instances(monkeypatch):
    system = get_system_class("icl", "database_exploration")(
        react=True,
        provider_mode="litellm_chat",
        context_token_limit=650,
        max_tokens=100,
        reserve_tokens=0,
        save_local_traces=False,
    )
    payloads = []

    def estimate(messages):
        payloads.append(messages)
        return 100 * len(messages)

    def complete(*, response_schema, usage_callback, **kwargs):
        event = UsageEvent(call_type="completion", model=kwargs["model"])
        usage_callback(event)
        return response_schema(
            thinking="read", action="QUERY", content="SELECT 1"
        ), event

    monkeypatch.setattr(system, "_estimate_message_tokens", estimate)
    monkeypatch.setattr(
        "src.systems.icl.stream.completion_with_structured_output", complete
    )
    system.respond(Query("First", DatabaseAction, instance_id="0"))
    assert payloads[0][-1] == {
        "role": "system",
        "content": json.dumps(ReActDatabaseAction.model_json_schema()),
    }
    system.observe(Observation("First done", instance_complete=True))
    system.respond(Query("Second", DatabaseAction, instance_id="1"))
    assert [m["content"] for m in system.messages][0] == "Second"
    assert system.truncation_count == 3
    system.observe(Observation("More", instance_complete=False))
    with pytest.raises(ValueError, match="current benchmark instance"):
        system.respond(Query("Second continued", DatabaseAction, instance_id="1"))

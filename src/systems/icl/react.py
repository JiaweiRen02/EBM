"""Model-visible ReAct contract for the DB and Poker ICL baseline."""

import json
from typing import Any

import litellm
from pydantic import BaseModel, Field

from ...tasks.database_exploration.prompts import (
    ACTION_FIELD_DESCRIPTION,
    CONTENT_FIELD_DESCRIPTION,
)
from ...tasks.database_exploration.task import DatabaseAction
from ...tasks.exploitable_poker.task import PokerAction
from ..utils import count_tokens


REACT_SYSTEM_PROMPT = """Use ReAct to decide your next action from the current task
state and the actual feedback in your conversation history. First write your
thinking in the thinking field: explain your assessment of the available
evidence and why you choose the next action. Then output the action fields.
Return one structured response matching the supplied schema, with thinking
before the action fields. Take one action at a time and use the environment's
subsequent feedback to inform your next decision. Do not invent observations.
Keep explanations in thinking; action fields must contain only the values
required by the task."""


class ReActDatabaseAction(BaseModel):
    """Model-visible database response; thinking is removed at the task boundary."""

    thinking: str = Field(description="Your assessment and reason for the next action")
    action: str = Field(description=ACTION_FIELD_DESCRIPTION)
    content: str = Field(description=CONTENT_FIELD_DESCRIPTION)


def react_schema(task_schema: type[BaseModel]) -> type[BaseModel]:
    if task_schema is DatabaseAction:
        return ReActDatabaseAction
    if task_schema is PokerAction:
        return PokerAction
    raise ValueError("ICL ReAct supports only DatabaseAction and PokerAction queries")


def estimate_react_tokens(model: str, messages: list[dict[str, Any]]) -> int:
    try:
        return litellm.token_counter(model=model, messages=messages)
    except Exception:
        return count_tokens(model, json.dumps(messages, ensure_ascii=False)) + 4 * len(
            messages
        )

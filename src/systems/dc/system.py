"""Dynamic Cheatsheet Cumulative system for repeated benchmark streams."""

from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
import re
from typing import Any
from uuid import uuid4

import litellm
from pydantic import BaseModel

from ...errors import ProviderRefusalError, as_provider_refusal
from ...interface import (
    ContinualLearningSystem,
    Observation,
    Query,
    Response,
    observation_marks_instance_complete,
)
from ...registry import register_system
from ...usage import UsageEvent, build_usage_event_from_response
from ..utils.local_trace import (
    _build_local_trace_response,
    _infer_task_name,
    _json_safe,
    _local_trace_scope_and_prefix,
    _query_id,
    _safe_path_segment,
    _write_pretty_local_trace_files,
)
from ..utils.task_profiles import (
    render_empty_memory,
    render_memory_structure,
    task_prompt_profile,
)
from ..utils import (
    TokenBudgetTracker,
    completion_with_structured_output,
    count_tokens,
    resolve_context_token_limit,
)
from ..utils.structured_output import (
    extract_content,
    get_structured_output_evidence,
    is_retryable_llm_exception,
)
from ..utils.provider_adapters import ProviderTurnClient, detect_provider


GENERATOR_SYSTEM_PROMPT = """\
You are the Generator in a Dynamic Cheatsheet system. Solve the current task
interaction using the task prompt and the external cheatsheet as fallible
memory. Verify remembered claims against current evidence and return the
structured action requested by the benchmark schema.
"""


GENERATOR_CHEATSHEET_PLACEHOLDER = "[[CHEATSHEET_BLOCK]]"


GENERATOR_USER_TEMPLATE = """\
# GENERATOR

[[ACTOR_GUIDANCE]]

[[MEMORY_GUIDANCE]]

Use the cumulative cheatsheet when relevant, but do not blindly copy it.

[[CHEATSHEET_BLOCK]]

CURRENT TASK INPUT:
'''
[[QUESTION]]
'''
"""


GENERATOR_CHEATSHEET_TEMPLATE = """\
-----

CHEATSHEET:
'''
[[CHEATSHEET]]
'''

-----
"""


CURATOR_SYSTEM_PROMPT = """\
You are the Curator in a Dynamic Cheatsheet system. Rewrite one external
cheatsheet from the previous cheatsheet and the latest visible experience.
Preserve correct and useful content, remove redundant or misleading content,
and add concise reusable strategies, examples, and validation traps.

Use only benchmark-visible task prompts, actions, observations, and feedback.
Do not store hidden state, benchmark answers, raw datasets, or a verbatim
transcript. Return only the complete updated cheatsheet wrapped in:
<cheatsheet>
...
</cheatsheet>
"""


CURATOR_USER_TEMPLATE = """\
## PREVIOUS CHEATSHEET

[[PREVIOUS_CHEATSHEET]]

-----

## LATEST VISIBLE EXPERIENCE

[[QUESTION]]

-----

[[MEMORY_GUIDANCE]]

Rewrite the complete cheatsheet; omitted prior content is lost. Keep it concise,
evidence-calibrated, and roughly 2000-2500 words or less. Use this structure:

[[CHEATSHEET_STRUCTURE]]

Return only the <cheatsheet> block.
"""


class CheatsheetMarkdownResponse(BaseModel):
    """Trace label for free-form cheatsheet update calls."""

    content: str


def completion_with_cheatsheet_markdown(
    model: str,
    messages: list[dict[str, str]],
    *,
    max_tokens: int = 20_000,
    reasoning_effort: str = "medium",
) -> tuple[str, UsageEvent | None]:
    """Call an LLM for a Dynamic Cheatsheet update with retry handling."""

    refusal_retry_used = False
    completion_kwargs: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
    }
    if not model.lower().startswith("bedrock/"):
        completion_kwargs["reasoning_effort"] = reasoning_effort
        completion_kwargs["allowed_openai_params"] = ["reasoning_effort"]

    max_retries = 5
    for attempt in range(max_retries + 1):
        try:
            response = litellm.completion(**completion_kwargs)
            content = extract_content(response)
            if content is None or not str(content).strip():
                raise RuntimeError("LLM returned empty cheatsheet Markdown")
            markdown = extract_cheatsheet_markdown(str(content))
            if not markdown:
                raise RuntimeError("LLM returned empty cheatsheet Markdown")
            return (
                markdown,
                build_usage_event_from_response(
                    model=model,
                    response=response,
                    call_type="completion",
                ),
            )
        except Exception as exc:
            refusal = as_provider_refusal(
                exc,
                model=model,
                messages=completion_kwargs.get("messages"),
            )
            if refusal is not None:
                if not refusal_retry_used:
                    refusal_retry_used = True
                    perturbed_messages = [
                        message.copy()
                        for message in completion_kwargs.get("messages", [])
                    ]
                    for index in range(len(perturbed_messages) - 1, -1, -1):
                        if perturbed_messages[index].get("role") == "user":
                            perturbed_messages[index]["content"] = (
                                str(perturbed_messages[index].get("content", ""))
                                + "\n\nReminder: return only the <cheatsheet> block."
                            )
                            break
                    completion_kwargs = {
                        **completion_kwargs,
                        "messages": perturbed_messages,
                    }
                    continue
                raise refusal from exc
            if not is_retryable_llm_exception(exc) or attempt == max_retries:
                raise


def extract_cheatsheet_markdown(response: str) -> str:
    """Extract and sanitize the persisted cheatsheet Markdown."""

    cleaned = re.sub(
        r"<think\b[^>]*>.*?</think\s*>",
        "",
        str(response),
        flags=re.IGNORECASE | re.DOTALL,
    )
    if re.search(r"</think\s*>", cleaned, flags=re.IGNORECASE):
        cleaned = re.split(r"</think\s*>", cleaned, flags=re.IGNORECASE)[-1]
    cleaned = re.sub(
        r"<think\b[^>]*>.*$",
        "",
        cleaned,
        flags=re.IGNORECASE | re.DOTALL,
    )

    match = re.search(
        r"<cheatsheet\s*>(?P<body>.*?)</cheatsheet\s*>",
        cleaned,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if match:
        cleaned = match.group("body")

    cleaned = cleaned.strip()
    fence_match = re.match(r"^```(?:markdown|md)?\s*(.*?)\s*```$", cleaned, re.S)
    if fence_match:
        cleaned = fence_match.group(1).strip()
    return cleaned


@register_system("dc")
class DynamicCheatsheetSystem(ContinualLearningSystem):
    """One cumulative cheatsheet for a supported repeated task stream."""

    supported_tasks = ("database_exploration", "exploitable_poker")
    supports_baseline = True
    parallel_safe = True

    def __init__(
        self,
        model: str = "openai/gpt-5",
        curator_model: str = "",
        context_token_limit: int | None = 120_000,
        max_tokens: int = 40_000,
        system_prompt: str = "",
        name: str = "dc",
        reserve_tokens: int = 1000,
        max_episode_chars: int = 12000,
        max_cheatsheet_chars: int = 16000,
        save_local_traces: bool = True,
        local_trace_dir: str = "scratchpad/dc_traces",
        initial_cheatsheet_path: str | None = None,
        provider_mode: str = "litellm_chat",
        reasoning_effort: str = "medium",
        anthropic_max_tokens: int | None = None,
    ) -> None:
        if provider_mode not in {"auto", "native", "litellm_chat"}:
            raise ValueError(
                "provider_mode must be 'auto', 'native', or 'litellm_chat'"
            )
        self.model = model
        self.curator_model = curator_model or model
        if provider_mode == "native":
            unsupported_models = [
                role_model
                for role_model in (self.model, self.curator_model)
                if not self._is_official_anthropic_model(role_model)
            ]
            if unsupported_models:
                raise ValueError(
                    "dc provider_mode='native' currently requires "
                    "official Anthropic Claude models; unsupported: "
                    + ", ".join(unsupported_models)
                )
        self.context_token_limit = resolve_context_token_limit(
            model, context_token_limit
        )
        if max_tokens <= 0:
            raise ValueError("max_tokens must be positive")
        if reserve_tokens < 0:
            raise ValueError("reserve_tokens must be non-negative")
        if self.context_token_limit <= max_tokens + reserve_tokens:
            raise ValueError(
                "context_token_limit must exceed max_tokens + reserve_tokens"
            )
        self.max_tokens = int(max_tokens)
        self.system_prompt = system_prompt
        self._name = name
        self.reserve_tokens = reserve_tokens
        self.max_episode_chars = max(1000, int(max_episode_chars))
        self.max_cheatsheet_chars = max(1000, int(max_cheatsheet_chars))
        self.update_cheatsheet = True
        self.save_local_traces = save_local_traces
        self.local_trace_dir = Path(local_trace_dir)
        self.initial_cheatsheet_path = initial_cheatsheet_path
        self.provider_mode = provider_mode
        self.reasoning_effort = reasoning_effort
        self.anthropic_max_tokens = anthropic_max_tokens

        self.messages: list[dict[str, str]] = []
        self._token_budget = TokenBudgetTracker()
        self.interaction_count = 0
        self.cheatsheet_version = 0
        self.cheatsheet_update_count = 0
        self.truncation_count = 0
        self.has_truncated_flag = False
        self._last_query: Query | None = None
        self._last_response: Response | None = None
        self._episode_events: list[dict[str, Any]] = []
        self._active_task_name: str | None = None
        self._configured_task_name: str | None = None
        self._local_trace_run_id = self._new_local_trace_run_id()
        self._local_trace_task_name: str | None = None
        self._local_trace_event_counter = 0
        self._local_trace_dir: Path | None = None
        self._local_trace_scope_dir = "manual"
        self._local_trace_file_prefix = ""
        self._local_cheatsheet_file: Path | None = None
        self.cheatsheet_markdown = self._load_initial_cheatsheet()

    def respond(self, query: Query) -> Response:
        task_name = self._task_name_for_query(query)
        if task_name is None:
            raise ValueError("dc supports database_exploration and exploitable_poker")
        self._activate_task(task_name)
        if self._local_trace_task_name is None:
            self._local_trace_task_name = _infer_task_name(query, task_name)
        self._ensure_run_files()

        self.interaction_count += 1
        prompt_profile = task_prompt_profile(task_name)
        generator_prompt = (
            GENERATOR_USER_TEMPLATE.replace(
                "[[ACTOR_GUIDANCE]]", prompt_profile.actor_guidance
            )
            .replace("[[MEMORY_GUIDANCE]]", prompt_profile.memory_guidance)
            .replace("[[QUESTION]]", query.prompt or "(no content)")
        )

        self._add_message("user", generator_prompt)
        self._truncate_context(
            prefix_messages=self._system_messages(),
            extra_tokens=(
                self._response_schema_tokens(query.response_schema)
                + count_tokens(self.model, self._generator_cheatsheet_block())
            ),
        )
        llm_messages = [
            *self._system_messages(),
            *self._generator_messages_for_prompt(),
        ]

        try:
            action, usage_event = self._structured_completion(
                model=self.model,
                messages=llm_messages,
                response_schema=query.response_schema,
            )
        except ProviderRefusalError as exc:
            self._write_local_llm_event(
                kind="task_response",
                model=self.model,
                messages=llm_messages,
                response_schema=query.response_schema,
                query=query,
                error_type="ProviderRefusalError",
                error_message="Provider refused the request.",
                error_evidence=get_structured_output_evidence(exc),
            )
            raise
        except Exception as exc:
            self._write_local_llm_event(
                kind="task_response",
                model=self.model,
                messages=llm_messages,
                response_schema=query.response_schema,
                query=query,
                error_type=getattr(exc, "original_error_type", type(exc).__name__),
                error_message=str(exc),
                error_evidence=get_structured_output_evidence(exc),
            )
            raise RuntimeError(f"LLM call failed: {exc}") from exc

        if usage_event is not None:
            self._note_prompt_token_usage(usage_event.input_tokens)
            self.record_usage_event(usage_event)

        assistant_record = action.model_dump_json()
        self._write_local_llm_event(
            kind="task_response",
            model=self.model,
            messages=llm_messages,
            response_schema=query.response_schema,
            query=query,
            response_json=assistant_record,
            usage_event=usage_event,
        )
        self._add_message("assistant", assistant_record)

        response = Response(
            action=action,
            metadata={
                "interaction_count": self.interaction_count,
                "system_type": "dc",
                "approach_name": "DynamicCheatsheet_Cumulative",
                "task_name": task_name,
                "model": self.model,
                "curator_model": self.curator_model,
                "provider_mode": self.provider_mode,
                "cheatsheet_version": self.cheatsheet_version,
                "cheatsheet_update_count": self.cheatsheet_update_count,
                "cheatsheet_file": self._cheatsheet_file_path().as_posix(),
                "context_tokens": self._count_message_tokens(self.messages),
                "has_truncated": self.has_truncated_flag,
                "truncation_count": self.truncation_count,
                "local_trace_dir": self._local_trace_dir.as_posix()
                if self._local_trace_dir
                else None,
                "local_trace_task_name": self._local_trace_task_name,
            },
        )
        self._last_query = query
        self._last_response = response
        self._record_response_event(query, response)
        return response

    def observe(
        self,
        observation: Observation,
        next_query: Query | None = None,
    ) -> None:
        del next_query
        self._ensure_run_files()
        content = observation.content.strip()
        instance_complete = observation_marks_instance_complete(observation)
        self._record_observation_event(observation)
        if content:
            self._add_message("user", f"OBSERVATION:\n{content}")

        if instance_complete and self.update_cheatsheet and self._episode_events:
            self._update_cheatsheet_from_episode()

        if instance_complete:
            self.messages = []
            self._token_budget.reset()

        if instance_complete:
            self._episode_events = []
            self._last_query = None
            self._last_response = None

    def reset(self) -> None:
        self.messages = []
        self._token_budget.reset()
        self.interaction_count = 0
        self.cheatsheet_version = 0
        self.cheatsheet_update_count = 0
        self.truncation_count = 0
        self.has_truncated_flag = False
        self._last_query = None
        self._last_response = None
        self._episode_events = []
        self._active_task_name = None
        self._configured_task_name = None
        self._local_trace_run_id = self._new_local_trace_run_id()
        self._local_trace_task_name = None
        self._local_trace_event_counter = 0
        self._local_trace_dir = None
        self._local_trace_scope_dir = "manual"
        self._local_trace_file_prefix = ""
        self._local_cheatsheet_file = None
        self.cheatsheet_markdown = self._load_initial_cheatsheet()

    @property
    def name(self) -> str:
        return self._name

    def configure_local_trace_context(
        self,
        *,
        task_name: str,
        run_group_id: str,
        phase: str,
        run_index: int | None = None,
        instance_index: int | None = None,
    ) -> None:
        self.update_cheatsheet = phase != "baseline"
        if task_name in self.supported_tasks:
            self._configured_task_name = task_name
            self._activate_task(task_name)
        self._local_trace_task_name = task_name
        self._local_trace_run_id = run_group_id
        self._local_trace_event_counter = 0
        self._local_trace_dir = None
        self._local_cheatsheet_file = None
        self._local_trace_scope_dir, self._local_trace_file_prefix = (
            _local_trace_scope_and_prefix(
                phase=phase,
                run_index=run_index,
                instance_index=instance_index,
            )
        )

    def get_run_artifacts(self) -> dict[str, Any]:
        self._ensure_run_files()
        return {
            "artifact_type": "dc",
            "system_type": "dc",
            "approach_name": "DynamicCheatsheet_Cumulative",
            "task_name": self._local_trace_task_name,
            "cheatsheet": self.cheatsheet_markdown,
            "cheatsheet_version": self.cheatsheet_version,
            "cheatsheet_update_count": self.cheatsheet_update_count,
            "cheatsheet_file": self._cheatsheet_file_path().as_posix(),
            "local_trace_dir": self._ensure_local_trace_dir().as_posix(),
            "interaction_count": self.interaction_count,
            "model": self.model,
            "curator_model": self.curator_model,
            "provider_mode": self.provider_mode,
            "update_cheatsheet": self.update_cheatsheet,
            "has_truncated": self.has_truncated_flag,
            "truncation_count": self.truncation_count,
        }

    def _task_name_for_query(self, query: Query) -> str | None:
        return {
            "DatabaseAction": "database_exploration",
            "PokerAction": "exploitable_poker",
        }.get(query.response_schema.__name__)

    def _activate_task(self, task_name: str) -> None:
        if self._active_task_name is not None and self._active_task_name != task_name:
            raise ValueError("dc cannot mix supported tasks in one run")
        if self._active_task_name is None:
            self._active_task_name = task_name
            if (
                not self.initial_cheatsheet_path
                and self.cheatsheet_version == 0
                and self.cheatsheet_update_count == 0
                and self.interaction_count == 0
            ):
                self.cheatsheet_markdown = render_empty_memory(
                    self._active_task_name, version=0
                ).strip()

    def _system_messages(self) -> list[dict[str, str]]:
        parts = [GENERATOR_SYSTEM_PROMPT]
        if self.system_prompt:
            parts.append(self.system_prompt)
        return [{"role": "system", "content": "\n\n".join(parts)}]

    @staticmethod
    def _is_official_anthropic_model(model: str) -> bool:
        model_lower = model.lower()
        return detect_provider(model) == "anthropic" and not model_lower.startswith(
            "openrouter/"
        )

    def _uses_native_anthropic(self, model: str) -> bool:
        return self.provider_mode != "litellm_chat" and (
            self.provider_mode == "native" or self._is_official_anthropic_model(model)
        )

    def _structured_completion(
        self,
        *,
        model: str,
        messages: list[dict[str, str]],
        response_schema: type[BaseModel],
    ) -> tuple[BaseModel, UsageEvent]:
        if not self._uses_native_anthropic(model):
            return completion_with_structured_output(
                model=model,
                messages=messages,
                response_schema=response_schema,
                max_tokens=self.max_tokens,
                reasoning_effort=self.reasoning_effort,
            )

        system_prompt = "\n\n".join(
            str(message.get("content", ""))
            for message in messages
            if message.get("role") == "system"
        )
        client = ProviderTurnClient(
            model=model,
            system_prompt=system_prompt,
            provider_mode="native",
            anthropic_max_tokens=self.anthropic_max_tokens,
            max_output_tokens=self.max_tokens,
            reasoning_effort=self.reasoning_effort,
        )
        result = client.respond_structured(
            messages=messages,
            response_schema=response_schema,
        )
        return result.action, result.usage_events[0]

    def _load_initial_cheatsheet(self) -> str:
        if self.initial_cheatsheet_path:
            path = Path(self.initial_cheatsheet_path)
            if path.exists():
                return extract_cheatsheet_markdown(path.read_text(encoding="utf-8"))
        return ""

    def _cheatsheet_for_prompt(self) -> str:
        cheatsheet = self.cheatsheet_markdown.strip() or "(empty)"
        if len(cheatsheet) <= self.max_cheatsheet_chars:
            return cheatsheet
        return cheatsheet[-self.max_cheatsheet_chars :]

    def _generator_cheatsheet_block(self) -> str:
        return GENERATOR_CHEATSHEET_TEMPLATE.replace(
            "[[CHEATSHEET]]",
            self._cheatsheet_for_prompt(),
        )

    def _generator_messages_for_prompt(self) -> list[dict[str, str]]:
        """Render one cheatsheet copy alongside the accumulated task turns."""

        messages = [message.copy() for message in self.messages]
        cheatsheet_block = self._generator_cheatsheet_block()
        cheatsheet_injected = False
        for message in messages:
            content = message.get("content", "")
            if GENERATOR_CHEATSHEET_PLACEHOLDER not in content:
                continue
            replacement = ""
            if not cheatsheet_injected:
                replacement = cheatsheet_block
                cheatsheet_injected = True
            message["content"] = content.replace(
                GENERATOR_CHEATSHEET_PLACEHOLDER,
                replacement,
                1,
            )
        return messages

    def _update_cheatsheet_from_episode(self) -> None:
        transcript = self._format_episode_for_update()
        if not transcript.strip():
            return

        profile_task_name = self._active_task_name
        prompt_profile = task_prompt_profile(profile_task_name)
        prompt = (
            CURATOR_USER_TEMPLATE.replace(
                "[[PREVIOUS_CHEATSHEET]]",
                self._cheatsheet_for_prompt(),
            )
            .replace(
                "[[QUESTION]]",
                transcript,
            )
            .replace("[[MEMORY_GUIDANCE]]", prompt_profile.memory_guidance)
            .replace(
                "[[CHEATSHEET_STRUCTURE]]",
                render_memory_structure(profile_task_name),
            )
        )
        messages = [
            {"role": "system", "content": CURATOR_SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ]

        try:
            if self._uses_native_anthropic(self.curator_model):
                curator_response, usage_event = self._structured_completion(
                    model=self.curator_model,
                    messages=messages,
                    response_schema=CheatsheetMarkdownResponse,
                )
                markdown = str(curator_response.content)
            else:
                markdown, usage_event = completion_with_cheatsheet_markdown(
                    model=self.curator_model,
                    messages=messages,
                    max_tokens=self.max_tokens,
                    reasoning_effort=self.reasoning_effort,
                )
        except ProviderRefusalError as exc:
            self._write_local_llm_event(
                kind="cheatsheet_update",
                model=self.curator_model,
                messages=messages,
                response_schema=CheatsheetMarkdownResponse,
                error_type="ProviderRefusalError",
                error_message="Provider refused the request.",
                error_evidence=get_structured_output_evidence(exc),
            )
            raise
        except Exception as exc:
            self._write_local_llm_event(
                kind="cheatsheet_update",
                model=self.curator_model,
                messages=messages,
                response_schema=CheatsheetMarkdownResponse,
                error_type=getattr(exc, "original_error_type", type(exc).__name__),
                error_message=str(exc),
                error_evidence=get_structured_output_evidence(exc),
            )
            raise RuntimeError(f"LLM call failed: {exc}") from exc

        if usage_event is not None:
            self.record_usage_event(usage_event)
        markdown = extract_cheatsheet_markdown(markdown)
        if not markdown:
            raise RuntimeError("LLM returned empty cheatsheet Markdown")
        self.cheatsheet_markdown = markdown
        self.cheatsheet_update_count += 1
        self.cheatsheet_version += 1
        self._write_cheatsheet_file()
        self._write_local_llm_event(
            kind="cheatsheet_update",
            model=self.curator_model,
            messages=messages,
            response_schema=CheatsheetMarkdownResponse,
            response_json=markdown,
            usage_event=usage_event,
        )

    def _record_response_event(self, query: Query, response: Response) -> None:
        action = response.action
        qid = _query_id(query)
        current_input = query.prompt.strip()
        action_name = {
            "exploitable_poker": "POKER_ACTION",
            "database_exploration": "DATABASE_ACTION",
        }.get(self._active_task_name, "REPORT")
        self._episode_events.append(
            {
                "id": f"{qid}_report",
                "type": "response",
                "instance_id": query.instance_id,
                "instance_index": query.instance_index,
                "question": query.prompt.strip(),
                "input": current_input,
                "action": action_name,
                "content": action.model_dump_json()
                if isinstance(action, BaseModel)
                else str(action),
            }
        )

    def _record_observation_event(self, observation: Observation) -> None:
        qid = _query_id(self._last_query)
        event_type = (
            "feedback"
            if observation_marks_instance_complete(observation)
            else "observation"
        )
        self._episode_events.append(
            {
                "id": f"{qid}_{event_type}",
                "type": event_type,
                "content": observation.content,
                "instance_complete": observation_marks_instance_complete(observation),
            }
        )

    def _format_episode_for_update(self) -> str:
        rendered: list[str] = []
        seen: set[str] = set()
        database_question_rendered = False
        for event in self._episode_events:
            if event.get("type") == "response":
                current_input = str(event.get("input") or "").strip()
                should_render_input = current_input and current_input not in seen
                if self._active_task_name == "database_exploration":
                    should_render_input = (
                        should_render_input and not database_question_rendered
                    )
                if should_render_input:
                    observation_id = str(event.get("id") or "scan_report").replace(
                        "_report",
                        "_observation",
                    )
                    rendered.append(f"[{observation_id}] OBSERVATION\n{current_input}")
                    seen.add(current_input)
                    if self._active_task_name == "database_exploration":
                        database_question_rendered = True
                rendered.append(
                    "\n".join(
                        [
                            f"[{event['id']}] RESPONSE",
                            f"Content: {event.get('content')}",
                        ]
                    )
                )
            else:
                rendered.append(
                    "\n".join(
                        [
                            f"[{event['id']}] {str(event.get('type')).upper()}",
                            str(event.get("content") or ""),
                        ]
                    )
                )
        text = "\n\n".join(rendered)
        if len(text) <= self.max_episode_chars:
            return text
        return text[-self.max_episode_chars :]

    def _response_schema_tokens(self, schema: type[BaseModel] | None) -> int:
        if schema is None:
            return 0
        return count_tokens(self.model, json.dumps(schema.model_json_schema()))

    def _add_message(self, role: str, content: str) -> None:
        self.messages.append({"role": role, "content": content})
        self._truncate_context()

    def _truncate_context(
        self,
        *,
        prefix_messages: list[dict[str, str]] | None = None,
        extra_tokens: int = 0,
    ) -> None:
        while len(self.messages) > 1:
            current_tokens = self._count_message_tokens(
                [*(prefix_messages or []), *self.messages]
            ) + max(0, extra_tokens)
            available = self.context_token_limit - self.max_tokens - self.reserve_tokens
            if current_tokens <= available:
                break
            self.messages.pop(0)
            self.truncation_count += 1
            self.has_truncated_flag = True

    def _estimate_message_tokens(self, messages: list[dict[str, str]]) -> int:
        if not messages:
            return 0
        try:
            return litellm.token_counter(model=self.model, messages=messages)
        except Exception:
            total = 0
            for message in messages:
                total += 4
                total += count_tokens(self.model, message.get("role", ""))
                total += count_tokens(self.model, message.get("content", ""))
            return total + 2

    def _count_message_tokens(self, messages: list[dict[str, str]]) -> int:
        return self._token_budget.count(messages, self._estimate_message_tokens)

    def _note_prompt_token_usage(self, input_tokens: int | None) -> None:
        self._token_budget.note_usage(
            messages=self.messages,
            input_tokens=input_tokens,
            estimate_fn=self._estimate_message_tokens,
        )

    def _write_local_llm_event(
        self,
        *,
        kind: str,
        model: str,
        messages: list[dict[str, Any]],
        response_schema: type[BaseModel],
        query: Query | None = None,
        response_json: str | None = None,
        usage_event: Any = None,
        error_type: str | None = None,
        error_message: str | None = None,
        error_evidence: dict[str, Any] | None = None,
    ) -> None:
        del kind, query, usage_event
        if not self.save_local_traces:
            return
        self._local_trace_event_counter += 1
        trace_dir = self._ensure_local_trace_dir()
        payload = {
            "event_index": self._local_trace_event_counter,
            "model": model,
            "response_schema": response_schema.__name__,
            "messages": _json_safe(messages),
            "response": _build_local_trace_response(
                response_json=response_json,
                error_type=error_type,
                error_message=error_message,
                error_evidence=error_evidence,
            ),
        }
        trace_dir.mkdir(parents=True, exist_ok=True)
        _write_pretty_local_trace_files(
            trace_dir,
            self._local_trace_file_prefix,
            payload,
        )

    def _ensure_run_files(self) -> None:
        if not self.save_local_traces:
            return
        self._write_cheatsheet_file()

    def _write_cheatsheet_file(self) -> None:
        if not self.save_local_traces:
            return
        path = self._cheatsheet_file_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.cheatsheet_markdown.rstrip() + "\n", encoding="utf-8")

    def _cheatsheet_file_path(self) -> Path:
        if self._local_cheatsheet_file is None:
            filename = (
                f"{self._local_trace_file_prefix}_cheatsheet.md"
                if self._local_trace_file_prefix
                else "cheatsheet.md"
            )
            self._local_cheatsheet_file = self._ensure_local_trace_dir() / filename
        return self._local_cheatsheet_file

    def _ensure_local_trace_dir(self) -> Path:
        if self._local_trace_dir is None:
            self._local_trace_dir = (
                self._local_trace_task_dir()
                / _safe_path_segment(self._local_trace_run_id)
                / _safe_path_segment(self._local_trace_scope_dir)
            )
        return self._local_trace_dir

    def _local_trace_task_dir(self) -> Path:
        task_name = self._local_trace_task_name or "unknown_task"
        return self.local_trace_dir / _safe_path_segment(task_name)

    def _new_local_trace_run_id(self) -> str:
        return f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid4().hex[:8]}"

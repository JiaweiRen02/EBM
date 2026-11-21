"""
In-Context Learning (ICL) baseline system for continual learning benchmark.

This system keeps a rolling window of complete benchmark instances and drops
whole instances when count or token limits are reached.
"""

import json
from datetime import datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from pydantic import BaseModel

from ...errors import ProviderRefusalError
from ...usage import UsageEvent
from ...interface import (
    Observation,
    Query,
    Response,
    observation_marks_instance_complete,
)
from ..utils import (
    ProviderTurnClient,
    TokenBudgetTracker,
    completion_with_structured_output,
    get_structured_output_evidence,
    resolve_context_token_limit,
)


from ..utils.local_trace import (
    _build_local_trace_response,
    _infer_task_name,
    _json_safe,
    _local_trace_scope_and_prefix,
    _safe_path_segment,
    _write_pretty_local_trace_files,
)
from ...tasks.database_exploration.task import DatabaseAction
from .react import (
    REACT_SYSTEM_PROMPT,
    ReActDatabaseAction,
    estimate_react_tokens,
    react_schema,
)
from .system import ICLSystem


class StreamICL(ICLSystem):
    """
    ICL baseline system that stores complete benchmark instances.

    The system maintains a conversation history as a list of messages and
    evicts complete instances from the start when a limit is exceeded.
    Observations are stored and prepended to the next query to ensure the
    LLM sees feedback in context.
    """

    def __init__(
        self,
        model: str = "gpt-5",
        context_token_limit: int | None = 120_000,
        max_tokens: int = 40_000,
        system_prompt: str = "",
        name: str = "icl_baseline",
        reserve_tokens: int = 500,
        max_history_instances: int = 30,
        provider_mode: str = "auto",
        openai_store: bool = True,
        openai_include_encrypted_reasoning: bool = False,
        anthropic_max_tokens: int | None = None,
        reasoning_effort: str = "medium",
        save_local_traces: bool = True,
        local_trace_dir: str = "scratchpad/icl_traces",
        react: bool = False,
    ):
        """
        Initialize ICL baseline system.

        Args:
            react: Request explicit thinking with each DB or Poker action.
            model: LiteLLM model identifier
            context_token_limit: Total model context window; pass None to infer it.
            max_tokens: Maximum output tokens requested from the model.
            system_prompt: System prompt for the LLM (default: empty string)
            name: System identifier
            reserve_tokens: Additional safety margin inside the context window.
            max_history_instances: Number of complete benchmark instances retained.
            provider_mode: "auto" routes known reasoning providers through native
                stateful APIs; "litellm_chat" preserves the old chat-completion path.
            openai_store: If False, OpenAI Responses requests use stateless encrypted
                reasoning items instead of server-side previous_response_id state.
            openai_include_encrypted_reasoning: Request encrypted reasoning items
                even when OpenAI server-side state is enabled.
            anthropic_max_tokens: Native Anthropic max_tokens response budget.
                If omitted, uses the model's known max output token limit.
            reasoning_effort: Requested reasoning effort for supported models.
            save_local_traces: If True, write every LLM prompt/response pair to
                local JSON and TXT files.
            local_trace_dir: Root directory for local prompt/response traces.
        """
        self._name = name
        self.model = model
        self.context_token_limit = resolve_context_token_limit(
            model, context_token_limit
        )
        if max_tokens <= 0:
            raise ValueError("max_tokens must be positive")
        if reserve_tokens < 0:
            raise ValueError("reserve_tokens must be non-negative")
        if max_history_instances < 0:
            raise ValueError("max_history_instances must be non-negative")
        self.max_tokens = int(max_tokens)
        self.reserve_tokens = reserve_tokens
        self.max_history_instances = int(max_history_instances)
        self.react = react
        if react:
            extra = (
                f"\n\nAdditional system instructions:\n{system_prompt}"
                if system_prompt
                else ""
            )
            system_prompt = REACT_SYSTEM_PROMPT + extra
        self.system_prompt = system_prompt
        self.provider_mode = provider_mode
        self.reasoning_effort = reasoning_effort
        self._provider_client = ProviderTurnClient(
            model=model,
            system_prompt=system_prompt,
            provider_mode=provider_mode,  # type: ignore[arg-type]
            openai_store=openai_store,
            openai_include_encrypted_reasoning=openai_include_encrypted_reasoning,
            anthropic_max_tokens=anthropic_max_tokens,
            max_output_tokens=max_tokens,
            reasoning_effort=reasoning_effort,
        )
        self._output_reservation = (
            self._provider_client.anthropic_max_tokens
            if react and self._provider_client.state.provider == "anthropic"
            else self.max_tokens
        )
        if self.context_token_limit <= self._output_reservation + reserve_tokens:
            raise ValueError(
                "context_token_limit must exceed the output budget plus reserve_tokens"
            )
        self._active_instance_id: str | None = None
        self._budget_suffix: list[dict[str, str]] = []
        self.save_local_traces = save_local_traces
        self.local_trace_dir = Path(local_trace_dir)
        self._local_trace_run_id = self._new_local_trace_run_id()
        self._local_trace_task_name: str | None = None
        self._local_trace_event_counter = 0
        self._local_trace_dir: Path | None = None
        self._local_trace_scope_dir = "manual"
        self._local_trace_file_prefix = ""

        # Context storage
        self.messages: list[dict[str, str]] = []
        self._token_budget = TokenBudgetTracker()

        # Truncation tracking
        self.truncation_count: int = 0
        self.has_truncated_flag: bool = False

        # Interaction tracking
        self.interaction_count: int = 0
        self._completed_interaction_sizes: list[int] = []
        self._active_interaction_size = 0

    def respond(self, query: Query) -> Response:
        """Request one task action and retain the full model response in history."""
        schema = (
            react_schema(query.response_schema) if self.react else query.response_schema
        )
        if (
            self.react
            and self._active_instance_id is not None
            and self._active_instance_id != query.instance_id
        ):
            raise ValueError(
                "ICL ReAct received a new instance before terminal feedback"
            )
        self._active_instance_id = query.instance_id
        query_content = query.prompt if query.prompt else "(no content)"

        self.interaction_count += 1
        if self._local_trace_task_name is None:
            self._local_trace_task_name = _infer_task_name(query)

        self._ensure_active_interaction()
        self._add_message("user", query_content)

        # Prepare messages for LLM call
        prefix = self._system_messages()
        # ReAct includes the serialized schema as a message for token accounting only.
        self._budget_suffix = (
            [{"role": "system", "content": json.dumps(schema.model_json_schema())}]
            if self.react
            else []
        )
        self._truncate_context(
            prefix_messages=prefix,
            suffix_messages=self._budget_suffix,
            extra_tokens=0 if self.react else self._response_schema_tokens(schema),
        )
        llm_messages = [*prefix, *self.messages]
        usage_events = []

        def record_usage(event: UsageEvent) -> None:
            usage_events.append(event)
            self.record_usage_event(event)
            if self.react:
                self._token_budget.note_usage(
                    messages=[*llm_messages, *self._budget_suffix],
                    input_tokens=event.input_tokens,
                    estimate_fn=self._estimate_message_tokens,
                )
            else:
                self._note_prompt_token_usage(event.input_tokens)

        # Call LLM with the active task interface.
        try:
            provider = self._provider_client.state.provider
            if provider == "litellm" or (self.react and provider == "gemini"):
                action, usage_event = completion_with_structured_output(
                    model=self.model,
                    messages=llm_messages,
                    response_schema=schema,
                    max_tokens=self.max_tokens,
                    reasoning_effort=self.reasoning_effort,
                    **({"usage_callback": record_usage} if self.react else {}),
                )
                if not self.react:
                    record_usage(usage_event)
                assistant_record = action.model_dump_json()
            else:
                provider_result = self._provider_client.respond_structured(
                    messages=llm_messages,
                    response_schema=schema,
                )
                action = provider_result.action
                for event in provider_result.usage_events:
                    record_usage(event)
                assistant_record = provider_result.assistant_record
        except ProviderRefusalError as e:
            self._write_local_trace_event(
                query=query,
                messages=llm_messages,
                response_schema=schema,
                error_type="ProviderRefusalError",
                error_message="Provider refused the request.",
                error_evidence=get_structured_output_evidence(e),
                usage_events=usage_events,
            )
            raise
        except Exception as e:
            self._write_local_trace_event(
                query=query,
                messages=llm_messages,
                response_schema=schema,
                error_type=getattr(e, "original_error_type", type(e).__name__),
                error_message=str(e),
                error_evidence=get_structured_output_evidence(e),
                usage_events=usage_events,
            )
            raise RuntimeError(f"LLM call failed: {e}") from e

        self._write_local_trace_event(
            query=query,
            messages=llm_messages,
            response_schema=schema,
            response_text=assistant_record,
            action=action,
            usage_events=usage_events,
        )

        # Add assistant response to context
        self._add_message("assistant", assistant_record)
        self._sync_provider_visible_count()

        return Response(
            action=DatabaseAction(action=action.action, content=action.content)
            if isinstance(action, ReActDatabaseAction)
            else action,
            metadata={
                **({"thinking": action.thinking} if self.react else {}),
                "interaction_count": self.interaction_count,
                "system_type": "icl",
                "model": self.model,
                "context_tokens": self._context_tokens(),
                "context_token_limit": self.context_token_limit,
                "max_tokens": self.max_tokens,
                "max_history_instances": self.max_history_instances,
                "retained_history_instances": len(self._completed_interaction_sizes),
                "has_truncated": self.has_truncated_flag,
                "truncation_count": self.truncation_count,
                "provider_state": self._provider_client.state_metadata(),
            },
        )

    def reset(self) -> None:
        """
        Reset for new task instance.

        Clears all messages, pending observations, and resets counters.
        """
        self.messages = []
        self._budget_suffix = []
        self._active_instance_id = None
        if self.react:
            self._usage_events = []
        self._token_budget.reset()
        self.truncation_count = 0
        self.has_truncated_flag = False
        self.interaction_count = 0
        self._completed_interaction_sizes = []
        self._active_interaction_size = 0
        self._provider_client.reset()
        self._local_trace_run_id = self._new_local_trace_run_id()
        self._local_trace_task_name = None
        self._local_trace_event_counter = 0
        self._local_trace_dir = None
        self._local_trace_scope_dir = "manual"
        self._local_trace_file_prefix = ""

    def observe(
        self, observation: Observation, next_query: Query | None = None
    ) -> None:
        """Persist task feedback as context for future turns."""
        content = observation.content.strip()
        if content:
            self._add_message("user", f"FEEDBACK: {content}")
        elif not self.react:
            return
        if observation_marks_instance_complete(observation):
            self._complete_active_interaction()
            self._active_instance_id = None

    def get_run_artifacts(self) -> dict[str, Any]:
        """Export the final ICL context state for analysis."""
        return {
            "artifact_type": "icl",
            "react": self.react,
            "messages": list(self.messages),
            "message_count": len(self.messages),
            "interaction_count": self.interaction_count,
            "model": self.model,
            "context_tokens": self._context_tokens(),
            "context_token_limit": self.context_token_limit,
            "max_tokens": self.max_tokens,
            "max_history_instances": self.max_history_instances,
            "retained_history_instances": len(self._completed_interaction_sizes),
            "has_truncated": self.has_truncated_flag,
            "truncation_count": self.truncation_count,
            "provider_state": self._provider_client.state_metadata(),
            "local_trace_dir": self._local_trace_dir.as_posix()
            if self._local_trace_dir
            else None,
            "local_trace_task_name": self._local_trace_task_name,
        }

    def configure_local_trace_context(
        self,
        *,
        task_name: str,
        run_group_id: str,
        phase: str,
        run_index: int | None = None,
        instance_index: int | None = None,
    ) -> None:
        """Place local traces for one CLI command in a shared run directory."""
        self._local_trace_task_name = task_name
        self._local_trace_run_id = run_group_id
        self._local_trace_event_counter = 0
        self._local_trace_dir = None
        self._local_trace_scope_dir, self._local_trace_file_prefix = (
            _local_trace_scope_and_prefix(
                phase=phase,
                run_index=run_index,
                instance_index=instance_index,
            )
        )

    def _add_message(self, role: str, content: str) -> None:
        """
        Add message to context and truncate if needed.

        Args:
            role: Message role ('user', 'assistant', or 'system')
            content: Message content
        """
        self.messages.append({"role": role, "content": content})
        self._active_interaction_size += 1

    def _ensure_active_interaction(self) -> None:
        if self._active_interaction_size < 0:
            self._active_interaction_size = 0

    def _complete_active_interaction(self) -> None:
        if self._active_interaction_size:
            self._completed_interaction_sizes.append(self._active_interaction_size)
            self._active_interaction_size = 0
        self._truncate_history_count()

    def _truncate_history_count(self) -> None:
        while len(self._completed_interaction_sizes) > self.max_history_instances:
            self._drop_oldest_completed_interaction()

    def _drop_oldest_completed_interaction(self) -> None:
        if not self._completed_interaction_sizes:
            return
        message_count = self._completed_interaction_sizes.pop(0)
        del self.messages[:message_count]
        self.truncation_count += message_count
        self.has_truncated_flag = True
        self._token_budget.reset()
        self._provider_client.reset()

    def _write_local_trace_event(
        self,
        *,
        query: Query,
        messages: list[dict[str, Any]],
        response_schema: type[BaseModel] | None,
        response_text: str | None = None,
        action: BaseModel | None = None,
        usage_events: list[Any] | None = None,
        error_type: str | None = None,
        error_message: str | None = None,
        error_evidence: dict[str, Any] | None = None,
    ) -> None:
        if not self.save_local_traces:
            return
        self._local_trace_event_counter += 1
        trace_dir = self._ensure_local_trace_dir()
        response_payload = _build_local_trace_response(
            response_json=action.model_dump_json()
            if action is not None
            else response_text,
            error_type=error_type,
            error_message=error_message,
            error_evidence=error_evidence,
        )
        payload = {
            "event_index": self._local_trace_event_counter,
            "messages": _json_safe(messages),
            "response": response_payload,
            "system_checkpoint": self._local_trace_system_checkpoint(),
        }
        if self.react:
            payload["response_schema"] = response_schema.model_json_schema()
            payload["usage_events"] = [event.to_dict() for event in usage_events or []]
        trace_dir.mkdir(parents=True, exist_ok=True)
        _write_pretty_local_trace_files(
            trace_dir,
            self._local_trace_file_prefix,
            payload,
        )

    def _local_trace_system_checkpoint(self) -> dict[str, Any]:
        """Return restorable state stored with each local provider event."""
        return {
            "completed_interaction_sizes": list(self._completed_interaction_sizes),
            "active_interaction_size": self._active_interaction_size,
        }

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

    def _context_tokens(self) -> int:
        if self.react:
            return self._count_message_tokens(
                [*self._system_messages(), *self.messages, *self._budget_suffix]
            )
        return self._count_message_tokens(self.messages)

    def _estimate_message_tokens(self, messages: list[dict[str, Any]]) -> int:
        if self.react:
            return estimate_react_tokens(self.model, messages)
        return super()._estimate_message_tokens(messages)

    def _truncate_context(
        self,
        *,
        prefix_messages: list[dict[str, str]] | None = None,
        extra_tokens: int = 0,
        suffix_messages: list[dict[str, str]] | None = None,
    ) -> None:
        """
        Remove oldest messages until under token limit.

        Drops complete benchmark instances from the front until the request fits.
        """
        self._truncate_history_count()
        while self.messages:
            current_tokens = self._count_message_tokens(
                [*(prefix_messages or []), *self.messages, *(suffix_messages or [])]
            ) + max(0, extra_tokens)
            available = (
                self.context_token_limit
                - self._output_reservation
                - self.reserve_tokens
            )

            if current_tokens <= available:
                break

            if not self._completed_interaction_sizes:
                raise ValueError(
                    "current benchmark instance exceeds the available input-token "
                    "budget; increase context_token_limit or lower max_tokens"
                )
            self._drop_oldest_completed_interaction()

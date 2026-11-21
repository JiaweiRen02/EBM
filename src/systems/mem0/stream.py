"""Global Mem0-backed memory system for database, poker, and spectrum streams."""

from __future__ import annotations

from dataclasses import dataclass, replace
import logging
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any, Callable

import litellm
from pydantic import BaseModel

# Mem0 initializes telemetry during import. Disable it before importing the SDK
# lazily in ``_create_mem0`` so parallel benchmark workers do not share state.
os.environ.setdefault("MEM0_TELEMETRY", "false")

from ...interface import (
    Observation,
    Query,
    Response,
    observation_marks_instance_complete,
)
from ...usage import UsageEvent, build_usage_event_from_response
from ..icl.stream import StreamICL
from ..utils import (
    apply_reasoning_effort,
    is_bedrock_model,
    supports_sampling_params,
)

logger = logging.getLogger(__name__)

litellm.drop_params = True


RESPONSE_SYSTEM_PROMPT = """\
You are an agent acting in an ordered continual-learning stream.
You have access to memories extracted from earlier visible interactions.
Retrieved memories may describe other instances or contain stale assumptions.
Use them only when they fit the current instance, and prioritize the current
task prompt, legal action schema, and visible evidence.
"""

DATABASE_RESPONSE_GUIDANCE = """\
Explore the SQLite database to answer the current question. Reuse schema
knowledge, SQL patterns, observed results, and prior answers only after checking
that they still apply to the current database and question.
"""

POKER_RESPONSE_GUIDANCE = """\
Play the current heads-up Texas Hold'em decision to maximize long-run profit.
Use opponent-specific memories only for the opponent named in the current task
prompt, treat small samples and poker outcomes as noisy evidence, and always
return an action and raise amount permitted by the current legal-action schema.
"""

MEMORY_BLOCK_HEADER = "=== RELEVANT MEMORIES FROM THE GLOBAL STREAM ==="
MEMORY_BLOCK_FOOTER = "===================================================="
_ARTIFACT_MEMORY_LIMIT = 10_000


@dataclass(frozen=True)
class _QueryIdentity:
    task_name: str
    task_id: str
    source_question_id: str
    baseline_match_id: str | None = None


class _TrackingMem0LiteLLM:
    """Mem0 2.0 LiteLLM adapter that preserves raw usage before parsing."""

    def __init__(
        self,
        delegate: Any,
        record_usage: Callable[[UsageEvent], None],
        *,
        max_output_tokens: int,
        reasoning_effort: str,
    ) -> None:
        self._delegate = delegate
        self.config = delegate.config
        self._record_usage = record_usage
        self._max_output_tokens = max_output_tokens
        self._reasoning_effort = reasoning_effort

    def generate_response(
        self,
        messages: list[dict[str, str]],
        response_format: Any = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str = "auto",
    ) -> Any:
        model = str(self.config.model)
        params: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "max_tokens": self._max_output_tokens,
        }
        apply_reasoning_effort(params, model, self._reasoning_effort)
        # Bedrock Claude rejects ``temperature`` and ``top_p`` in the same
        # request ("cannot both be specified for this model"), so at most one
        # sampling parameter survives there. Generation-5 rejects both outright,
        # and a request carrying a thinking knob takes neither; see
        # ``systems.utils.provider_params``.
        if supports_sampling_params(model) and "thinking" not in params:
            params["temperature"] = self.config.temperature
            if not is_bedrock_model(model):
                params["top_p"] = self.config.top_p

        if response_format:
            params["response_format"] = response_format
        if tools:
            params["tools"] = tools
            params["tool_choice"] = tool_choice

        response = litellm.completion(**params)
        self._record_usage(
            build_usage_event_from_response(
                model=str(self.config.model),
                response=response,
                call_type="completion",
                metadata={
                    "system_type": "mem0",
                    "operation": "memory_extraction",
                },
            )
        )
        return self._delegate._parse_response(response, tools)


class _TrackingMem0Embedding:
    """Mem0 2.0 OpenAI embedder adapter with benchmark usage reporting."""

    def __init__(
        self,
        delegate: Any,
        record_usage: Callable[[UsageEvent], None],
    ) -> None:
        self._delegate = delegate
        self.config = delegate.config
        self.client = delegate.client
        self._record_usage = record_usage

    def _kwargs(self, texts: list[str]) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "input": [text.replace("\n", " ") for text in texts],
            "model": self.config.model,
            "encoding_format": "float",
        }
        if getattr(self._delegate, "_pass_dimensions_to_api", False):
            kwargs["dimensions"] = self.config.embedding_dims
        return kwargs

    def _record(self, response: Any, memory_action: str | None) -> None:
        self._record_usage(
            build_usage_event_from_response(
                model=str(self.config.model),
                response=response,
                call_type="embedding",
                provider="openai",
                metadata={
                    "system_type": "mem0",
                    "operation": "memory_embedding",
                    "memory_action": memory_action,
                },
            )
        )

    def embed(self, text: str, memory_action: str | None = None) -> list[float]:
        response = self.client.embeddings.create(**self._kwargs([text]))
        self._record(response, memory_action)
        return response.data[0].embedding

    def embed_batch(
        self,
        texts: list[str],
        memory_action: str = "add",
    ) -> list[list[float]]:
        all_embeddings: list[list[float]] = []
        for start in range(0, len(texts), 100):
            response = self.client.embeddings.create(
                **self._kwargs(texts[start : start + 100])
            )
            self._record(response, memory_action)
            ordered = sorted(response.data, key=lambda item: item.index)
            all_embeddings.extend(item.embedding for item in ordered)
        return all_embeddings


class StreamMem0(StreamICL):
    """One global Mem0 memory pool across a supported task rollout."""

    supports_baseline = True
    parallel_safe = True

    def __init__(
        self,
        model: str = "openai/gpt-5",
        extraction_model: str = "",
        embedding_model: str = "text-embedding-3-small",
        embedding_base_url: str = "",
        embedding_dims: int = 1536,
        top_k: int = 10,
        similarity_threshold: float = 0.1,
        user_id: str = "benchmark_user",
        context_token_limit: int | None = 120_000,
        max_tokens: int = 40_000,
        reserve_tokens: int = 500,
        max_history_instances: int = 10,
        system_prompt: str = "",
        provider_mode: str = "auto",
        openai_store: bool = True,
        openai_include_encrypted_reasoning: bool = False,
        anthropic_max_tokens: int | None = None,
        reasoning_effort: str = "medium",
        save_local_traces: bool = True,
        local_trace_dir: str = "scratchpad/mem0_traces",
    ) -> None:
        if top_k < 0:
            raise ValueError("top_k must be non-negative")
        if not 0.0 <= similarity_threshold <= 1.0:
            raise ValueError("similarity_threshold must be between 0 and 1")
        if not user_id.strip():
            raise ValueError("user_id must be non-empty")
        if embedding_dims <= 0:
            raise ValueError("embedding_dims must be positive")

        self.extraction_model = extraction_model or model
        self.embedding_model = embedding_model
        self.embedding_base_url = embedding_base_url.strip()
        self.embedding_dims = int(embedding_dims)
        self.top_k = top_k
        self.similarity_threshold = similarity_threshold
        self.user_id = user_id
        self.user_system_prompt = system_prompt
        combined_system_prompt = self._system_prompt_for_task(None)

        super().__init__(
            model=model,
            context_token_limit=context_token_limit,
            max_tokens=max_tokens,
            system_prompt=combined_system_prompt,
            name="mem0",
            reserve_tokens=reserve_tokens,
            max_history_instances=max_history_instances,
            provider_mode=provider_mode,
            openai_store=openai_store,
            openai_include_encrypted_reasoning=openai_include_encrypted_reasoning,
            anthropic_max_tokens=anthropic_max_tokens,
            reasoning_effort=reasoning_effort,
            save_local_traces=save_local_traces,
            local_trace_dir=local_trace_dir,
        )

        self._storage_dir: str | None = None
        self._mem0: Any = self._create_mem0()
        self._last_query: Query | None = None
        self._last_response: Response | None = None
        self._last_turn_prompt: str | None = None
        self._last_turn_response: str | None = None
        self._last_turn_feedback: str | None = None
        self._active_instance_memory_messages: list[dict[str, str]] = []
        self.memory_write_attempts = 0
        self.memory_write_successes = 0
        self.memory_write_failures = 0
        self.memory_operations = 0
        self.memory_budget_drop_count = 0
        self.memory_write_attempts_by_task: dict[str, int] = {}
        self.memory_write_attempts_by_question: dict[str, int] = {}
        self.retrieval_hits_by_source_task: dict[str, int] = {}
        self.retrieval_hits_by_source_question: dict[str, int] = {}

    def _create_mem0(self) -> Any:
        """Create one isolated Mem0 2.0 store for this system instance."""
        from mem0 import Memory

        self._cleanup_storage()
        self._storage_dir = tempfile.mkdtemp(prefix="mem0_")
        embedder_config: dict[str, Any] = {"model": self.embedding_model}
        if self.embedding_base_url:
            embedder_config["openai_base_url"] = self.embedding_base_url
        config = {
            "llm": {
                "provider": "litellm",
                "config": {
                    "model": self.extraction_model,
                    "temperature": 0.0,
                },
            },
            "embedder": {
                "provider": "openai",
                "config": embedder_config,
            },
            "vector_store": {
                "provider": "qdrant",
                "config": {
                    "collection_name": "mem0_benchmark",
                    "path": self._storage_dir,
                    "embedding_model_dims": self.embedding_dims,
                },
            },
            "history_db_path": str(Path(self._storage_dir) / "history.db"),
        }
        memory = Memory.from_config(config)
        self._attach_usage_tracking(memory)
        return memory

    def _attach_usage_tracking(self, memory: Any) -> None:
        llm = getattr(memory, "llm", None)
        if llm is not None and hasattr(llm, "_parse_response"):
            memory.llm = _TrackingMem0LiteLLM(
                llm,
                self.record_usage_event,
                max_output_tokens=self.max_tokens,
                reasoning_effort=self.reasoning_effort,
            )

        embedder = getattr(memory, "embedding_model", None)
        if (
            embedder is not None
            and hasattr(embedder, "client")
            and hasattr(embedder, "config")
        ):
            memory.embedding_model = _TrackingMem0Embedding(
                embedder,
                self.record_usage_event,
            )

    def respond(self, query: Query) -> Response:
        identity = self._validate_query(query)
        self._activate_task_prompt(identity.task_name)
        query_metadata = query.metadata or {}
        search_query = self._build_search_query(query.prompt)
        search_results = self._mem0.search(
            search_query,
            top_k=self.top_k,
            threshold=self.similarity_threshold,
            filters={"user_id": self.user_id},
        )
        candidates = self._normalize_memories(search_results)
        selected, query_content = self._fit_memories_to_budget(query, candidates)
        dropped = len(candidates) - len(selected)
        self.memory_budget_drop_count += dropped

        augmented_query = replace(query, prompt=query_content)
        response = super().respond(augmented_query)

        retrieved_records = [self._memory_record(memory) for memory in selected]
        for record in retrieved_records:
            source_task = str(
                (record.get("metadata") or {}).get("task_id") or "unknown"
            )
            self.retrieval_hits_by_source_task[source_task] = (
                self.retrieval_hits_by_source_task.get(source_task, 0) + 1
            )
            source_question = self._source_question_id(record)
            self.retrieval_hits_by_source_question[source_question] = (
                self.retrieval_hits_by_source_question.get(source_question, 0) + 1
            )

        metadata = dict(response.metadata or {})
        metadata.update(
            {
                "system_type": "mem0",
                "task_name": identity.task_name,
                "task_id": identity.task_id,
                "question_id": query_metadata.get("question_id"),
                "source_question_id": identity.source_question_id,
                "model": self.model,
                "extraction_model": self.extraction_model,
                "embedding_model": self.embedding_model,
                "embedding_dims": self.embedding_dims,
                "memory_scope": "global_stream",
                "retrieved_count": len(retrieved_records),
                "retrieval_candidate_count": len(candidates),
                "memory_budget_dropped": dropped,
                "retrieved_memories": retrieved_records,
                "memory_write_failures": self.memory_write_failures,
            }
        )
        if identity.baseline_match_id is not None:
            metadata["baseline_match_id"] = identity.baseline_match_id
        response.metadata = metadata
        self._last_query = query
        self._last_response = response
        return response

    def observe(
        self,
        observation: Observation,
        next_query: Query | None = None,
    ) -> None:
        del next_query
        content = observation.content.strip()
        if self._last_query is not None and self._last_response is not None:
            identity = self._validate_query(self._last_query)
            action_text = self._action_text(self._last_response.action)
            self.memory_write_attempts += 1
            self.memory_write_attempts_by_task[identity.task_id] = (
                self.memory_write_attempts_by_task.get(identity.task_id, 0) + 1
            )
            self.memory_write_attempts_by_question[identity.source_question_id] = (
                self.memory_write_attempts_by_question.get(
                    identity.source_question_id, 0
                )
                + 1
            )
            turn_messages = [
                {"role": "user", "content": self._last_query.prompt},
                {
                    "role": "assistant",
                    "content": action_text,
                },
            ]
            if content:
                turn_messages.append(
                    {"role": "user", "content": f"FEEDBACK: {content}"}
                )
            if identity.task_name == "exploitable_poker":
                self._active_instance_memory_messages.extend(turn_messages)
                messages = list(self._active_instance_memory_messages)
            else:
                messages = turn_messages

            try:
                result = self._mem0.add(
                    messages,
                    user_id=self.user_id,
                    metadata=self._memory_metadata(self._last_query, identity),
                )
                self.memory_write_successes += 1
                self.memory_operations += self._memory_operation_count(result)
            except Exception:
                self.memory_write_failures += 1
                logger.warning("mem0 add failed, skipping", exc_info=True)

            self._last_turn_prompt = self._last_query.prompt
            self._last_turn_response = action_text
            self._last_turn_feedback = content or None

        if observation_marks_instance_complete(observation):
            self._clear_short_term_state()
        elif content:
            super().observe(observation)

    def reset(self) -> None:
        super().reset()
        self._dispose_mem0()
        self._mem0 = self._create_mem0()
        self._last_query = None
        self._last_response = None
        self._last_turn_prompt = None
        self._last_turn_response = None
        self._last_turn_feedback = None
        self._active_instance_memory_messages = []
        self.memory_write_attempts = 0
        self.memory_write_successes = 0
        self.memory_write_failures = 0
        self.memory_operations = 0
        self.memory_budget_drop_count = 0
        self.memory_write_attempts_by_task = {}
        self.memory_write_attempts_by_question = {}
        self.retrieval_hits_by_source_task = {}
        self.retrieval_hits_by_source_question = {}

    @property
    def name(self) -> str:
        return "mem0"

    def get_run_artifacts(self) -> dict[str, Any]:
        error: str | None = None
        try:
            payload = self._mem0.get_all(
                filters={"user_id": self.user_id},
                top_k=_ARTIFACT_MEMORY_LIMIT,
            )
            memories = [
                self._memory_record(memory)
                for memory in self._normalize_memories(payload)
            ]
        except Exception as exc:
            memories = []
            error = str(exc)

        memory_count_by_source_task: dict[str, int] = {}
        memory_count_by_source_question: dict[str, int] = {}
        for memory in memories:
            source_task = str(
                (memory.get("metadata") or {}).get("task_id") or "unknown"
            )
            memory_count_by_source_task[source_task] = (
                memory_count_by_source_task.get(source_task, 0) + 1
            )
            source_question = self._source_question_id(memory)
            memory_count_by_source_question[source_question] = (
                memory_count_by_source_question.get(source_question, 0) + 1
            )

        return {
            "artifact_type": "mem0",
            "system_type": "mem0",
            "task_name": self._local_trace_task_name,
            "memory_scope": "global_stream",
            "memories": memories,
            "memory_count": len(memories),
            "memory_count_by_source_task": memory_count_by_source_task,
            "memory_count_by_source_question": memory_count_by_source_question,
            "memory_write_attempts": self.memory_write_attempts,
            "memory_write_successes": self.memory_write_successes,
            "memory_write_failures": self.memory_write_failures,
            "memory_operations": self.memory_operations,
            "memory_write_attempts_by_task": dict(self.memory_write_attempts_by_task),
            "memory_write_attempts_by_question": dict(
                self.memory_write_attempts_by_question
            ),
            "retrieval_hits_by_source_task": dict(self.retrieval_hits_by_source_task),
            "retrieval_hits_by_source_question": dict(
                self.retrieval_hits_by_source_question
            ),
            "memory_budget_drop_count": self.memory_budget_drop_count,
            "interaction_count": self.interaction_count,
            "model": self.model,
            "extraction_model": self.extraction_model,
            "embedding_model": self.embedding_model,
            "embedding_dims": self.embedding_dims,
            "top_k": self.top_k,
            "similarity_threshold": self.similarity_threshold,
            "provider_state": self._provider_client.state_metadata(),
            "local_trace_dir": self._local_trace_dir.as_posix()
            if self._local_trace_dir
            else None,
            "memory_export_error": error,
        }

    def _validate_query(self, query: Query) -> _QueryIdentity:
        instance_id = str(query.instance_id or "").strip()
        metadata = query.metadata or {}
        if instance_id.startswith("poker:"):
            if getattr(query.response_schema, "__name__", "") != "PokerAction":
                raise ValueError(
                    "mem0 requires exploitable_poker queries to use PokerAction"
                )
            baseline_match_id = metadata.get("baseline_match_id")
            if not isinstance(baseline_match_id, str) or not baseline_match_id.strip():
                raise ValueError(
                    "mem0 requires exploitable_poker Query.metadata['baseline_match_id']"
                )
            task_id = metadata.get("task_id")
            if not isinstance(task_id, str) or not task_id.strip():
                raise ValueError(
                    "mem0 requires exploitable_poker Query.metadata['task_id']"
                )
            normalized_baseline_id = baseline_match_id.strip()
            return _QueryIdentity(
                task_name="exploitable_poker",
                task_id=task_id.strip(),
                source_question_id=normalized_baseline_id,
                baseline_match_id=normalized_baseline_id,
            )

        configured_for_database = self._local_trace_task_name == "database_exploration"
        looks_like_database_query = (
            getattr(query.response_schema, "__name__", "") == "DatabaseAction"
            and "sqlite database" in (query.prompt or "").lower()
        )
        if not configured_for_database and not looks_like_database_query:
            raise ValueError(
                "StreamMem0 supports database_exploration and exploitable_poker"
            )

        question_id = metadata.get("question_id")
        raw_question_id = str(question_id if question_id is not None else instance_id)
        if not raw_question_id.strip():
            raise ValueError(
                "mem0 requires database_exploration Query.question identity"
            )
        return _QueryIdentity(
            task_name="database_exploration",
            task_id="database_exploration",
            source_question_id=(
                f"database_exploration:question:{raw_question_id.strip()}"
            ),
        )

    def _fit_memories_to_budget(
        self,
        query: Query,
        candidates: list[dict[str, Any]],
    ) -> tuple[list[dict[str, Any]], str]:
        schema_tokens = self._response_schema_tokens(query.response_schema)
        available = self.context_token_limit - self.max_tokens - self.reserve_tokens
        base_messages = [
            *self._system_messages(),
            *self.messages,
            {"role": "user", "content": query.prompt},
        ]
        if self._estimate_message_tokens(base_messages) + schema_tokens > available:
            raise ValueError("query and response schema exceed the mem0 token budget")

        selected = list(candidates)
        query_content = self._query_with_memories(query.prompt, selected)
        while selected:
            messages = [
                *self._system_messages(),
                *self.messages,
                {"role": "user", "content": query_content},
            ]
            if self._estimate_message_tokens(messages) + schema_tokens <= available:
                break
            selected.pop()
            query_content = self._query_with_memories(query.prompt, selected)
        return selected, query_content

    @staticmethod
    def _query_with_memories(
        prompt: str,
        memories: list[dict[str, Any]],
    ) -> str:
        lines = [
            f"- {memory.get('memory', '')}"
            for memory in memories
            if str(memory.get("memory", "")).strip()
        ]
        if not lines:
            return prompt
        block = "\n".join([MEMORY_BLOCK_HEADER, *lines, MEMORY_BLOCK_FOOTER])
        return f"{block}\n\n{prompt}"

    @staticmethod
    def _normalize_memories(payload: Any) -> list[dict[str, Any]]:
        if isinstance(payload, dict):
            raw_memories = payload.get("results", [])
        elif isinstance(payload, list):
            raw_memories = payload
        else:
            return []
        return [memory for memory in raw_memories if isinstance(memory, dict)]

    @staticmethod
    def _memory_record(memory: dict[str, Any]) -> dict[str, Any]:
        metadata = memory.get("metadata")
        return {
            "id": str(memory.get("id") or ""),
            "memory": str(memory.get("memory") or ""),
            "score": memory.get("score"),
            "metadata": dict(metadata) if isinstance(metadata, dict) else {},
        }

    @staticmethod
    def _source_question_id(memory: dict[str, Any]) -> str:
        metadata = memory.get("metadata")
        if not isinstance(metadata, dict):
            return "unknown"
        return str(
            metadata.get("source_question_id")
            or metadata.get("baseline_match_id")
            or metadata.get("instance_id")
            or "unknown"
        )

    def _build_search_query(self, current_prompt: str) -> str:
        if self._last_turn_prompt is None:
            return current_prompt
        parts = [
            f"PREVIOUS QUERY: {self._last_turn_prompt}",
            f"PREVIOUS RESPONSE: {self._last_turn_response or ''}",
        ]
        if self._last_turn_feedback:
            parts.append(f"PREVIOUS FEEDBACK: {self._last_turn_feedback}")
        parts.append(f"CURRENT QUERY: {current_prompt}")
        return "\n".join(parts)

    @staticmethod
    def _memory_metadata(
        query: Query,
        identity: _QueryIdentity,
    ) -> dict[str, Any]:
        metadata = dict(query.metadata or {})
        metadata["instance_id"] = query.instance_id
        metadata["instance_index"] = query.instance_index
        metadata["task_id"] = identity.task_id
        metadata["source_question_id"] = identity.source_question_id
        return metadata

    @staticmethod
    def _action_text(action: BaseModel) -> str:
        return action.model_dump_json()

    @staticmethod
    def _memory_operation_count(result: Any) -> int:
        if isinstance(result, list):
            return len(result)
        if isinstance(result, dict) and isinstance(result.get("results"), list):
            return len(result["results"])
        return 0

    def _clear_short_term_state(self) -> None:
        self.messages = []
        self._token_budget.reset()
        self._provider_client.reset()
        self._completed_interaction_sizes = []
        self._active_interaction_size = 0
        self._last_query = None
        self._last_response = None
        self._last_turn_prompt = None
        self._last_turn_response = None
        self._last_turn_feedback = None
        self._active_instance_memory_messages = []

    def _system_prompt_for_task(self, task_name: str | None) -> str:
        guidance = (
            POKER_RESPONSE_GUIDANCE
            if task_name == "exploitable_poker"
            else DATABASE_RESPONSE_GUIDANCE
            if task_name == "database_exploration"
            else ""
        )
        parts = [RESPONSE_SYSTEM_PROMPT.strip()]
        if guidance:
            parts.append(guidance.strip())
        if self.user_system_prompt:
            parts.append(self.user_system_prompt)
        return "\n\n".join(parts)

    def _activate_task_prompt(self, task_name: str) -> None:
        system_prompt = self._system_prompt_for_task(task_name)
        self.system_prompt = system_prompt
        self._provider_client.system_prompt = system_prompt

    def _dispose_mem0(self) -> None:
        memory = getattr(self, "_mem0", None)
        if memory is not None:
            vector_store = getattr(memory, "vector_store", None)
            client = getattr(vector_store, "client", None)
            close = getattr(client, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:
                    logger.debug("Failed to close mem0 Qdrant client", exc_info=True)
        self._mem0 = None

    def _cleanup_storage(self) -> None:
        storage_dir = getattr(self, "_storage_dir", None)
        if storage_dir is None:
            return
        try:
            shutil.rmtree(storage_dir, ignore_errors=True)
        finally:
            self._storage_dir = None

    def __del__(self) -> None:
        try:
            self._dispose_mem0()
            self._cleanup_storage()
        except Exception:
            pass

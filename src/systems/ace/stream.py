"""Task-aware ACE adapter for ordered benchmark streams."""

from __future__ import annotations

from datetime import datetime
import json
import os
from pathlib import Path
from typing import Any
from uuid import uuid4

import litellm
import openai
from pydantic import BaseModel, ValidationError

from ...interface import Observation, Query, Response
from ...vendors.ace import Curator, Generator, Reflector
from ...vendors.ace.playbook_utils import (
    get_next_global_id,
)
from ...vendors.ace.prompts.generator import GENERATOR_PROMPT
from ..ace.system import ACESystem, EMPTY_PLAYBOOK
from ..utils.task_profiles import task_prompt_profile
from ..utils.local_trace import (
    _build_local_trace_response,
    _infer_task_name,
    _json_safe,
    _local_trace_scope_and_prefix,
    _safe_path_segment,
    _write_pretty_local_trace_files,
)
from ..utils import apply_reasoning_effort, count_tokens, supports_sampling_params
from ..utils.structured_output import extract_content, model_supports_response_format


_POKER_REQUIRED_METADATA = ("task_id",)
_DATABASE_EXPLORATION_REQUIRED_METADATA = ("question_id",)
_SUPPORTED_TASK_NAMES = {"exploitable_poker", "database_exploration"}

_OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
_OPENROUTER_API_KEY_ENV = "OPENROUTER_API_KEY"
_OPENAI_COMPATIBLE_PROVIDERS = {"openrouter", "openai_compatible"}
_GENERATOR_MAX_RETRIES = 5
_LEARNING_UPDATE_MAX_RETRIES = 2


def _is_empty_llm_response_error(error: Exception) -> bool:
    """Return whether an exhausted provider call produced no assistant content."""
    message = str(error).lower()
    return (
        "api returned none content" in message or "empty response from api" in message
    )


def _json_object_candidates(raw_response: str) -> list[dict[str, Any]]:
    """Return every complete JSON object embedded in a model response."""
    decoder = json.JSONDecoder()
    candidates: list[dict[str, Any]] = []
    for index, character in enumerate(raw_response):
        if character != "{":
            continue
        try:
            payload, _end = decoder.raw_decode(raw_response[index:])
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict):
            candidates.append(payload)
    return candidates


def _strip_hidden_thinking(response: str) -> str:
    """Keep only model-visible answer content outside Qwen thinking tags."""
    lowered = response.lower()
    closing_tag = "</think>"
    closing_index = lowered.rfind(closing_tag)
    if closing_index >= 0:
        return response[closing_index + len(closing_tag) :].strip()

    opening_index = lowered.find("<think>")
    if opening_index >= 0:
        return response[:opening_index].strip()
    return response.strip()


class _ACELearningUpdateError(RuntimeError):
    """An exhausted Reflector or Curator call that may skip one update."""

    def __init__(self, role: str, error: Exception) -> None:
        self.role = role
        self.original_error = error
        super().__init__(
            f"{role.capitalize()} failed after "
            f"{_LEARNING_UPDATE_MAX_RETRIES + 1} attempts: {error}"
        )


class _ACEContextBudgetError(_ACELearningUpdateError):
    """A role prompt whose fixed input leaves no room for an episode trace."""

    def __init__(self, role: str, error: Exception) -> None:
        self.role = role
        self.original_error = error
        RuntimeError.__init__(
            self, f"{role.capitalize()} context budget failed: {error}"
        )


class _ACEGenerator(Generator):
    """Generator with a bounded provider retry budget for benchmark calls."""

    def __init__(self, *args, **kwargs) -> None:
        kwargs.setdefault("retries_on_timeout", _GENERATOR_MAX_RETRIES + 1)
        super().__init__(*args, **kwargs)

    def generate(self, **kwargs):
        try:
            return super().generate(**kwargs)
        except Exception as exc:
            raise RuntimeError(
                f"LLM call failed: generator request failed: {exc}"
            ) from exc


class _ACEReflector(Reflector):
    """Reflector parser that prefers the final schema-valid JSON object."""

    def __init__(self, *args, **kwargs) -> None:
        kwargs.setdefault("retries_on_timeout", _LEARNING_UPDATE_MAX_RETRIES + 1)
        kwargs.setdefault("retry_all_errors", True)
        super().__init__(*args, **kwargs)

    def reflect(self, **kwargs):
        try:
            return super().reflect(**kwargs)
        except Exception as exc:
            raise _ACELearningUpdateError("reflector", exc) from exc

    def _extract_and_validate_reflection(self, response: str) -> dict[str, Any]:
        for payload in reversed(_json_object_candidates(response)):
            try:
                return super()._extract_and_validate_reflection(json.dumps(payload))
            except (ValueError, KeyError, TypeError, json.JSONDecodeError):
                continue
        return super()._extract_and_validate_reflection(
            _strip_hidden_thinking(response)
        )


class _ACECurator(Curator):
    """Curator that excludes hidden thinking and parses the final answer."""

    def __init__(self, *args, **kwargs) -> None:
        kwargs.setdefault("retries_on_timeout", _LEARNING_UPDATE_MAX_RETRIES + 1)
        kwargs.setdefault("retry_all_errors", True)
        super().__init__(*args, **kwargs)

    def curate(self, **kwargs):
        kwargs["recent_reflection"] = _strip_hidden_thinking(
            str(kwargs.get("recent_reflection") or "")
        )
        try:
            return super().curate(**kwargs)
        except Exception as exc:
            raise _ACELearningUpdateError("curator", exc) from exc

    def _extract_and_validate_operations(self, response: str) -> dict[str, Any]:
        for payload in reversed(_json_object_candidates(response)):
            try:
                return super()._extract_and_validate_operations(json.dumps(payload))
            except (ValueError, KeyError, TypeError, json.JSONDecodeError):
                continue
        return super()._extract_and_validate_operations(
            _strip_hidden_thinking(response)
        )


class _LiteLLMChatCompletions:
    """Expose LiteLLM through the client shape expected by vendored ACE."""

    def __init__(
        self,
        *,
        max_tokens: int,
        reasoning_effort: str | None,
        enable_thinking: bool,
    ) -> None:
        self.max_tokens = max_tokens
        self.reasoning_effort = reasoning_effort
        self.enable_thinking = enable_thinking

    def create(self, **kwargs):
        request = dict(kwargs)
        request.setdefault("max_tokens", self.max_tokens)
        model = str(request.get("model", ""))
        requested_effort = request.get("reasoning_effort", self.reasoning_effort)
        apply_reasoning_effort(request, model, requested_effort)
        if not supports_sampling_params(model) or "thinking" in request:
            request.pop("temperature", None)
            request.pop("top_p", None)
        if not model_supports_response_format(model):
            request.pop("response_format", None)
        if "qwen" in model.lower():
            # LiteLLM's static provider table does not recognize Qwen's vLLM
            # reasoning support. The Generator explicitly permits the
            # backend-supported reasoning_effort parameter, while Reflector
            # and Curator remove it and disable thinking.
            request.pop("response_format", None)
            extra_body = dict(request.get("extra_body") or {})
            chat_template_kwargs = dict(extra_body.get("chat_template_kwargs") or {})
            if self.enable_thinking:
                chat_template_kwargs.setdefault("enable_thinking", True)
            else:
                chat_template_kwargs["enable_thinking"] = False
            extra_body["chat_template_kwargs"] = chat_template_kwargs
            request["extra_body"] = extra_body
        response = litellm.completion(**request)
        if getattr(response, "choices", None):
            content = extract_content(response)
            if content is not None:
                response.choices[0].message.content = content
        return response


class _LiteLLMChatNamespace:
    def __init__(
        self,
        *,
        max_tokens: int,
        reasoning_effort: str | None,
        enable_thinking: bool,
    ) -> None:
        self.completions = _LiteLLMChatCompletions(
            max_tokens=max_tokens,
            reasoning_effort=reasoning_effort,
            enable_thinking=enable_thinking,
        )


class _LiteLLMACEClient:
    def __init__(
        self,
        *,
        max_tokens: int,
        reasoning_effort: str | None,
        enable_thinking: bool,
    ) -> None:
        self.chat = _LiteLLMChatNamespace(
            max_tokens=max_tokens,
            reasoning_effort=reasoning_effort,
            enable_thinking=enable_thinking,
        )


class StreamACE(ACESystem):
    """One global ACE playbook specialized for a supported ordered stream."""

    supports_baseline = True
    parallel_safe = True

    def __init__(
        self,
        model: str = "gpt-5",
        generator_model: str = "",
        reflector_model: str = "",
        curator_model: str = "",
        provider_mode: str = "litellm_chat",
        api_provider: str = "openrouter",
        api_base_url: str = "",
        api_key_env: str = "",
        initial_playbook_path: str = "",
        curate_every_n_updates: int = 1,
        context_token_limit: int = 120_000,
        max_tokens: int = 40_000,
        reasoning_effort: str = "medium",
        playbook_token_limit: int = 60_000,
        generator_model_kwargs_json: str = "{}",
        reflector_model_kwargs_json: str = "{}",
        curator_model_kwargs_json: str = "{}",
        save_local_traces: bool = True,
        local_trace_dir: str = "scratchpad/ace_traces",
        name: str = "ace",
    ) -> None:
        if provider_mode not in {"litellm_chat", "direct"}:
            raise ValueError("provider_mode must be 'litellm_chat' or 'direct'")
        if max_tokens <= 0:
            raise ValueError("max_tokens must be positive")
        if context_token_limit <= max_tokens:
            raise ValueError("context_token_limit must be greater than max_tokens")
        if reasoning_effort not in {"minimal", "low", "medium", "high", "xhigh"}:
            raise ValueError("unsupported reasoning_effort")
        if playbook_token_limit <= 0:
            raise ValueError("playbook_token_limit must be positive")
        resolved_api_base_url = api_base_url.strip()
        resolved_api_key_env = api_key_env.strip()
        if api_provider == "openrouter":
            resolved_api_base_url = resolved_api_base_url or _OPENROUTER_BASE_URL
            resolved_api_key_env = resolved_api_key_env or _OPENROUTER_API_KEY_ENV
        elif api_provider == "openai_compatible" and not resolved_api_base_url:
            raise ValueError(
                "api_base_url must be provided for api_provider='openai_compatible'"
            )

        self.max_tokens = int(max_tokens)
        self.reasoning_effort = reasoning_effort
        self.context_token_limit = int(context_token_limit)
        # Retain the public parameter as the nominal budget reported to the
        # Curator. It is not an enforced context or storage limit.
        self.playbook_token_limit = int(playbook_token_limit)
        self.learning_enabled = True
        self.provider_mode = provider_mode
        self.direct_api_provider = api_provider
        self.api_base_url = resolved_api_base_url
        self.api_key_env = resolved_api_key_env
        self.save_local_traces = save_local_traces
        self.local_trace_dir = Path(local_trace_dir)
        effective_api_provider = (
            "litellm_chat" if provider_mode == "litellm_chat" else api_provider
        )
        super().__init__(
            model=model,
            generator_model=generator_model,
            reflector_model=reflector_model,
            curator_model=curator_model,
            api_provider=effective_api_provider,
            initial_playbook_path=initial_playbook_path,
            curate_every_n_updates=curate_every_n_updates,
            generator_model_kwargs_json=generator_model_kwargs_json,
            reflector_model_kwargs_json=reflector_model_kwargs_json,
            curator_model_kwargs_json=curator_model_kwargs_json,
            name=name,
        )
        self.generator_model_kwargs.setdefault("reasoning_effort", reasoning_effort)
        for role_model, model_kwargs in (
            (self.reflector_model, self.reflector_model_kwargs),
            (self.curator_model, self.curator_model_kwargs),
        ):
            model_kwargs.pop("reasoning_effort", None)
            if "qwen" in role_model.lower():
                extra_body = dict(model_kwargs.get("extra_body") or {})
                chat_template_kwargs = dict(
                    extra_body.get("chat_template_kwargs") or {}
                )
                chat_template_kwargs["enable_thinking"] = False
                extra_body["chat_template_kwargs"] = chat_template_kwargs
                model_kwargs["extra_body"] = extra_body
        self.playbook_compaction_count = 0
        self.playbook_bullets_dropped = 0
        self._last_prompt_playbook_bullets = 0
        self._last_prompt_playbook_bullets_dropped = 0
        self._last_prompt_tokens_estimated = 0
        self._local_trace_run_id = self._new_local_trace_run_id()
        self._local_trace_task_name: str | None = None
        self._local_trace_event_counter = 0
        self._local_trace_dir: Path | None = None
        self._local_trace_scope_dir = "manual"
        self._local_trace_file_prefix = ""
        self._local_playbook_file: Path | None = None
        self._active_task_name: str | None = None
        self._configured_task_name: str | None = None
        self._custom_initial_playbook = bool(initial_playbook_path)

    def respond(self, query: Query) -> Response:
        task_name = self._validate_supported_query(query)
        self._activate_task(task_name)
        if self._local_trace_task_name is None:
            self._local_trace_task_name = _infer_task_name(query, task_name)
        try:
            response = super().respond(query)
        except Exception as exc:
            self._write_local_error_event(
                role="generator",
                content=query.prompt,
                error=exc,
            )
            self._write_playbook_file()
            if _is_empty_llm_response_error(exc):
                raise RuntimeError(f"LLM call failed: {exc}") from exc
            raise
        self._write_playbook_file()
        metadata = response.metadata if response.metadata is not None else {}
        metadata.update(
            {
                "system_type": "ace",
                "task_name": task_name,
                "memory_scope": "global_stream",
                "learning_enabled": self.learning_enabled,
                "provider_mode": self.provider_mode,
                "context_token_limit": self.context_token_limit,
                "max_output_tokens": self.max_tokens,
                "prompt_tokens_estimated": self._last_prompt_tokens_estimated,
                "prompt_playbook_bullet_count": self._last_prompt_playbook_bullets,
                "prompt_playbook_bullets_dropped": (
                    self._last_prompt_playbook_bullets_dropped
                ),
                "playbook_compaction_count": self.playbook_compaction_count,
                "playbook_compaction_enabled": False,
                "local_trace_dir": self._local_trace_path_value(),
                "playbook_file": self._playbook_path_value(),
            }
        )
        response.metadata = metadata
        self._latest_response_metadata = metadata
        return response

    def get_run_artifacts(self) -> dict[str, Any]:
        self._write_playbook_file()
        artifacts = super().get_run_artifacts() or {}
        artifacts.update(
            {
                "system_type": "ace",
                "task_name": self._active_task_name,
                "memory_scope": "global_stream",
                "learning_enabled": self.learning_enabled,
                "provider_mode": self.provider_mode,
                "context_token_limit": self.context_token_limit,
                "playbook_token_limit": self.playbook_token_limit,
                "playbook_compaction_count": self.playbook_compaction_count,
                "playbook_bullets_dropped": self.playbook_bullets_dropped,
                "playbook_compaction_enabled": False,
                "local_trace_dir": self._local_trace_path_value(),
                "playbook_file": self._playbook_path_value(),
            }
        )
        return artifacts

    def _load_initial_playbook(self, path_str: str) -> str:
        if not path_str:
            return EMPTY_PLAYBOOK
        return super()._load_initial_playbook(path_str)

    def _activate_task(self, task_name: str) -> None:
        if self._active_task_name is not None and self._active_task_name != task_name:
            raise ValueError("ace cannot mix supported tasks in one run")
        if self._active_task_name is not None:
            return
        self._active_task_name = task_name
        if self._custom_initial_playbook:
            return
        initial_playbook = EMPTY_PLAYBOOK
        if self.playbook != self._initial_playbook:
            return
        self._initial_playbook = initial_playbook
        self.playbook = initial_playbook
        self.next_global_id = get_next_global_id(self.playbook)

    def _ensure_initialized(self) -> None:
        if self._generator and self._reflector and self._curator:
            return

        if self.provider_mode == "litellm_chat":
            clients = [
                _LiteLLMACEClient(
                    max_tokens=self.max_tokens,
                    reasoning_effort=self.reasoning_effort,
                    enable_thinking=True,
                ),
                _LiteLLMACEClient(
                    max_tokens=self.max_tokens,
                    reasoning_effort=None,
                    enable_thinking=False,
                ),
                _LiteLLMACEClient(
                    max_tokens=self.max_tokens,
                    reasoning_effort=None,
                    enable_thinking=False,
                ),
            ]
            self._initialize_roles(clients)
            return

        if self.api_provider not in _OPENAI_COMPATIBLE_PROVIDERS:
            super()._ensure_initialized()
            self._initialize_roles(
                [
                    self._generator.api_client,
                    self._reflector.api_client,
                    self._curator.api_client,
                ]
            )
            return

        api_key = os.getenv(self.api_key_env, "") if self.api_key_env else ""
        if self.api_provider == "openrouter" and not api_key:
            raise ValueError(
                f"OpenRouter API key not found in environment variable {self.api_key_env!r}"
            )
        api_key = api_key or "not-needed"
        clients = [
            openai.OpenAI(api_key=api_key, base_url=self.api_base_url) for _ in range(3)
        ]
        self._initialize_roles(clients)

    def _initialize_roles(self, clients: list[Any]) -> None:
        self._generator = _ACEGenerator(
            clients[0],
            self.api_provider,
            self.generator_model,
            max_tokens=self.max_tokens,
            model_kwargs=self.generator_model_kwargs,
        )
        self._reflector = _ACEReflector(
            clients[1],
            self.api_provider,
            self.reflector_model,
            max_tokens=self.max_tokens,
            model_kwargs=self.reflector_model_kwargs,
        )
        self._curator = _ACECurator(
            clients[2],
            self.api_provider,
            self.curator_model,
            max_tokens=self.max_tokens,
            model_kwargs=self.curator_model_kwargs,
        )

    def _set_role_max_tokens(self) -> None:
        for role in (self._generator, self._reflector, self._curator):
            if role is not None:
                role.max_tokens = self.max_tokens

    def _generate_action(self, query: Query):
        schema_json = ""
        if query.response_schema is not None:
            schema_json = json.dumps(
                query.response_schema.model_json_schema(), indent=2
            )
        question = self._build_generator_question(query, schema_json)
        context = super()._build_generator_context(query)
        full_prompt = GENERATOR_PROMPT.format(
            self.playbook, "(empty)", question, context
        )
        self._last_prompt_playbook_bullets = self._count_playbook_bullets()
        self._last_prompt_playbook_bullets_dropped = 0
        self._last_prompt_tokens_estimated = count_tokens(
            self.generator_model, full_prompt
        )
        return super()._generate_action(query)

    def _parse_generator_response(
        self, raw_response: str, response_schema: type[BaseModel]
    ) -> tuple[BaseModel, str]:
        candidates = self._json_object_candidates(raw_response)

        # Thinking models often include draft/example JSON before the actual
        # answer. Prefer the final complete ACE wrapper instead of the first
        # object that happens to parse.
        for payload in reversed(candidates):
            if "final_answer" not in payload:
                continue
            try:
                return super()._parse_generator_response(
                    json.dumps(payload), response_schema
                )
            except (ValueError, ValidationError):
                continue

        # The shared LiteLLM structured-output path commonly returns the task
        # schema directly. Accept that shape as a formatting-only fallback.
        for payload in reversed(candidates):
            try:
                return response_schema.model_validate(payload), ""
            except ValidationError:
                continue

        return super()._parse_generator_response(raw_response, response_schema)

    def _repair_generator_response(
        self,
        query: Query,
        schema_json: str,
        base_context: str,
        raw_response: str,
        validation_error: str,
    ) -> str:
        visible_response = _strip_hidden_thinking(raw_response)
        repair_input_budget = max(
            1_000,
            (self.context_token_limit - self.max_tokens) // 3,
        )
        while (
            count_tokens(self.generator_model, visible_response) > repair_input_budget
        ):
            visible_response = visible_response[len(visible_response) // 2 :]
        try:
            return super()._repair_generator_response(
                query=query,
                schema_json=schema_json,
                base_context=base_context,
                raw_response=visible_response
                or "(no answer content after hidden reasoning)",
                validation_error=validation_error,
            )
        except Exception as exc:
            raise RuntimeError(
                f"LLM call failed: generator repair request failed: {exc}"
            ) from exc

    @staticmethod
    def _json_object_candidates(raw_response: str) -> list[dict[str, Any]]:
        return _json_object_candidates(raw_response)

    def _build_generator_question(self, query: Query, schema_json: str) -> str:
        profile = task_prompt_profile(self._active_task_name)
        specialized_instructions = "\n".join(
            [
                profile.actor_guidance,
                "The playbook is fallible memory derived from prior visible experience.",
                profile.memory_guidance,
                "Learn only from benchmark-visible task prompts, actions, observations, and feedback.",
            ]
        )
        return (
            specialized_instructions
            + "\n\n"
            + super()._build_generator_question(query, schema_json)
        )

    def _prompt_query_metadata(
        self, metadata: dict[str, Any] | None
    ) -> dict[str, Any] | None:
        """Keep benchmark-private identity and position data out of role prompts."""

        return None

    def _prompt_observation_metadata(
        self, metadata: dict[str, Any] | None
    ) -> dict[str, Any] | None:
        """Keep benchmark-private observation data out of role prompts."""

        return None

    def _build_reflection_question(self) -> str:
        if self._active_task_name == "exploitable_poker":
            return "\n".join(
                [
                    "Analyze one complete visible poker hand from exploitable_poker.",
                    "Use every decision, opponent action, showdown detail, and final reward in the episode transcript.",
                    "Separate opponent-specific exploits from general poker strategy and treat one hand as limited evidence.",
                    "Never infer hidden cards, hidden opponent code, or benchmark answers.",
                    super()._build_reflection_question(),
                ]
            )
        return "\n".join(
            [
                "Analyze one complete visible database question from database_exploration.",
                "Use every exploratory SQL action, visible query result, final answer, and correctness feedback in the episode transcript.",
                "Retain reusable schema discoveries and efficient SQL patterns, but treat remembered facts as fallible after schema drift.",
                "Never infer hidden database contents or benchmark-private metadata.",
                super()._build_reflection_question(),
            ]
        )

    def _format_reflection_trace(self) -> str:
        # The reflector receives final feedback in its own provider field.
        return super()._format_reflection_trace(include_terminal=False)

    def _format_question_context(self) -> str:
        profile = task_prompt_profile(self._active_task_name)
        prefix = "\n".join(
            [
                profile.memory_guidance,
                (
                    "Use the existing seven standard ACE playbook sections: "
                    "STRATEGIES & INSIGHTS, FORMULAS & CALCULATIONS, CODE SNIPPETS "
                    "& TEMPLATES, COMMON MISTAKES TO AVOID, PROBLEM-SOLVING "
                    "HEURISTICS, CONTEXT CLUES & INDICATORS, OTHERS."
                ),
            ]
        )
        return "\n".join([prefix, super()._format_question_context()])

    def _run_terminal_update(self, observation: Observation) -> None:
        if self.learning_enabled:
            super()._run_terminal_update(observation)
            return

        episode_turn_count = len(self.episode_transcript)
        self._record_terminal_observation(observation)
        self._last_update_reflection_ran = False
        self._last_update_curation_ran = False
        self._last_update_summary = (
            "Skipped ACE reflection and curation because learning is disabled."
        )
        self._latest_update_details = {
            "update_count": self.update_count,
            "episode_turn_count": episode_turn_count,
            "skipped": True,
            "skip_reason": "learning_disabled",
        }
        if self._latest_response_metadata is not None:
            self._latest_response_metadata["ace_terminal_update"] = (
                self._latest_update_details
            )
        self.episode_transcript = []

    def _curator_token_budget(self) -> int:
        return self.playbook_token_limit

    def observe(
        self, observation: Observation, next_query: Query | None = None
    ) -> None:
        playbook_before = self.playbook
        next_global_id_before = self.next_global_id
        update_count_before = self.update_count
        snapshot_count_before = len(self.playbook_snapshots)
        episode_turn_count = len(self.episode_transcript)
        try:
            super().observe(observation, next_query)
        except _ACELearningUpdateError as exc:
            self.playbook = playbook_before
            self.next_global_id = next_global_id_before
            self.update_count = update_count_before
            del self.playbook_snapshots[snapshot_count_before:]
            self.episode_transcript = []
            self._last_update_reflection_ran = False
            self._last_update_curation_ran = False
            context_budget_failed = isinstance(exc, _ACEContextBudgetError)
            if context_budget_failed:
                self._last_update_summary = (
                    f"Skipped playbook update because the {exc.role} input exceeded "
                    "the configured context budget."
                )
            else:
                self._last_update_summary = (
                    f"Skipped playbook update because {exc.role} failed after "
                    f"{_LEARNING_UPDATE_MAX_RETRIES} retries."
                )
            original_error = exc.original_error
            self._latest_update_details = {
                "update_count": update_count_before,
                "episode_turn_count": episode_turn_count,
                "failed": True,
                "skip_reason": (
                    "context_budget_exceeded"
                    if context_budget_failed
                    else "learning_update_failed"
                ),
                "failed_role": exc.role,
                "error_type": type(original_error).__name__,
                "error_message": str(original_error),
            }
            if self._latest_response_metadata is not None:
                self._latest_response_metadata["ace_terminal_update"] = (
                    self._latest_update_details
                )
            self._write_local_error_event(
                role=exc.role,
                content=observation.content,
                error=original_error,
            )
            self._write_playbook_file()
            return
        except Exception as exc:
            self._write_local_error_event(
                role="reflector_or_curator",
                content=observation.content,
                error=exc,
            )
            self._write_playbook_file()
            raise
        self._write_playbook_file()

    def reset(self) -> None:
        super().reset()
        self.playbook_compaction_count = 0
        self.playbook_bullets_dropped = 0
        self._last_prompt_playbook_bullets = 0
        self._last_prompt_playbook_bullets_dropped = 0
        self._last_prompt_tokens_estimated = 0
        self._local_trace_run_id = self._new_local_trace_run_id()
        self._local_trace_task_name = None
        self._local_trace_event_counter = 0
        self._local_trace_dir = None
        self._local_trace_scope_dir = "manual"
        self._local_trace_file_prefix = ""
        self._local_playbook_file = None
        self._active_task_name = None
        self._configured_task_name = None

    def configure_local_trace_context(
        self,
        *,
        task_name: str,
        run_group_id: str,
        phase: str,
        run_index: int | None = None,
        instance_index: int | None = None,
    ) -> None:
        self.learning_enabled = phase != "baseline"
        if task_name in _SUPPORTED_TASK_NAMES:
            self._configured_task_name = task_name
            self._activate_task(task_name)
        self._local_trace_task_name = task_name
        self._local_trace_run_id = run_group_id
        self._local_trace_event_counter = 0
        self._local_trace_dir = None
        self._local_playbook_file = None
        self._local_trace_scope_dir, self._local_trace_file_prefix = (
            _local_trace_scope_and_prefix(
                phase=phase,
                run_index=run_index,
                instance_index=instance_index,
            )
        )

    def _record_call_info_usage(self, call_info: dict[str, Any] | None) -> None:
        super()._record_call_info_usage(call_info)
        if not call_info or not self.save_local_traces:
            return
        self._local_trace_event_counter += 1
        trace_dir = self._ensure_local_trace_dir()
        response_text = call_info.get("response")
        payload = {
            "event_index": self._local_trace_event_counter,
            "kind": "ace_llm_call",
            "role": str(call_info.get("role") or "unknown"),
            "call_id": call_info.get("call_id"),
            "model": call_info.get("model"),
            "provider": call_info.get("provider") or self.api_provider,
            "messages": _json_safe(
                [{"role": "user", "content": str(call_info.get("prompt") or "")}]
            ),
            "response": _build_local_trace_response(
                response_json=None if response_text is None else str(response_text),
                error_type=None,
                error_message=None,
            ),
            "usage": {
                "input_tokens": call_info.get("prompt_num_tokens"),
                "output_tokens": call_info.get("response_num_tokens"),
                "total_tokens": call_info.get("total_num_tokens"),
                "cost_usd": call_info.get("cost_usd"),
            },
            "playbook_bullet_count": self._count_playbook_bullets(),
            "playbook_file": self._playbook_file_path().as_posix(),
        }
        trace_dir.mkdir(parents=True, exist_ok=True)
        _write_pretty_local_trace_files(
            trace_dir,
            self._local_trace_file_prefix,
            payload,
        )

    def _write_local_error_event(
        self, *, role: str, content: str, error: Exception
    ) -> None:
        if not self.save_local_traces:
            return
        self._local_trace_event_counter += 1
        trace_dir = self._ensure_local_trace_dir()
        payload = {
            "event_index": self._local_trace_event_counter,
            "kind": "ace_error",
            "role": role,
            "model": self.model,
            "provider": self.api_provider,
            "messages": [{"role": "user", "content": content}],
            "response": _build_local_trace_response(
                response_json=None,
                error_type=type(error).__name__,
                error_message=str(error),
            ),
            "playbook_bullet_count": self._count_playbook_bullets(),
            "playbook_file": self._playbook_file_path().as_posix(),
        }
        trace_dir.mkdir(parents=True, exist_ok=True)
        _write_pretty_local_trace_files(
            trace_dir,
            self._local_trace_file_prefix,
            payload,
        )

    def _write_playbook_file(self) -> None:
        if not self.save_local_traces:
            return
        path = self._playbook_file_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.playbook.rstrip() + "\n", encoding="utf-8")

    def _playbook_file_path(self) -> Path:
        if self._local_playbook_file is None:
            filename = (
                f"{self._local_trace_file_prefix}_playbook.md"
                if self._local_trace_file_prefix
                else "playbook.md"
            )
            self._local_playbook_file = self._ensure_local_trace_dir() / filename
        return self._local_playbook_file

    def _ensure_local_trace_dir(self) -> Path:
        if self._local_trace_dir is None:
            self._local_trace_dir = (
                self.local_trace_dir
                / _safe_path_segment(self._local_trace_task_name or "unknown_task")
                / _safe_path_segment(self._local_trace_run_id)
                / _safe_path_segment(self._local_trace_scope_dir)
            )
        return self._local_trace_dir

    def _local_trace_path_value(self) -> str | None:
        if not self.save_local_traces:
            return None
        return self._ensure_local_trace_dir().as_posix()

    def _playbook_path_value(self) -> str | None:
        if not self.save_local_traces:
            return None
        return self._playbook_file_path().as_posix()

    @staticmethod
    def _new_local_trace_run_id() -> str:
        return f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid4().hex[:8]}"

    def _validate_supported_query(self, query: Query) -> str:
        instance_id = str(query.instance_id or "")
        if self._configured_task_name == "database_exploration" or (
            self._configured_task_name is None
            and self._looks_like_database_exploration_query(query)
        ):
            task_name = "database_exploration"
            required_metadata = _DATABASE_EXPLORATION_REQUIRED_METADATA
        elif instance_id.startswith("poker:"):
            task_name = "exploitable_poker"
            required_metadata = _POKER_REQUIRED_METADATA
        else:
            raise ValueError("ACE stream requires a database or poker query")
        metadata = query.metadata or {}
        missing = [key for key in required_metadata if key not in metadata]
        if missing:
            raise ValueError(
                f"ace requires {task_name} query metadata fields: " + ", ".join(missing)
            )
        return task_name

    @staticmethod
    def _looks_like_database_exploration_query(query: Query) -> bool:
        return (
            getattr(query.response_schema, "__name__", "") == "DatabaseAction"
            and "sqlite database" in (query.prompt or "").lower()
        )

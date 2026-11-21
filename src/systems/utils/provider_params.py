"""Provider-specific adaptation of completion parameters.

Bedrock rejects the OpenAI-style ``reasoning_effort`` parameter outright, so
every call site used to drop it for any ``bedrock/`` model. That is broader
than necessary: Anthropic's newer models do expose a reasoning knob on
Bedrock, just through a different shape than the OpenAI one.

Measured against the Bedrock runtime:

===========================  ====================  =============================
model                        ``reasoning_effort``  ``thinking``/``output_config``
===========================  ====================  =============================
``claude-opus-5``            rejected (400)        accepted
``claude-fable-5``           rejected (400)        accepted
``claude-opus-4-8``          rejected (400)        accepted
``claude-sonnet-4-6``        rejected (400)        accepted
``claude-opus-4-5``          rejected (400)        rejected (400)
``claude-sonnet-4-5``        rejected (400)        rejected (400)
===========================  ====================  =============================

So the dividing line is the model version, not the model family: everything
from ``4-6`` onwards takes ``thinking={"type": "adaptive"}`` paired with
``output_config={"effort": ...}``, while ``4-5`` and older take no reasoning
knob in any shape.

The ``temperature``/``top_p`` rule has a *different* cutoff and is kept on its
own predicate: only generation-5 rejects them as deprecated, so the 4.x models
that gained adaptive effort still accept sampling parameters.

The translation has to happen here rather than being left to LiteLLM: as of
1.81.6 the Bedrock path maps ``reasoning_effort`` onto the legacy
``thinking={"type": "enabled", "budget_tokens": ...}`` shape, which
generation-5 rejects with ``"thinking.type.enabled" is not supported for this
model``.
"""

from __future__ import annotations

import re
from typing import Any

_BEDROCK_PREFIX = "bedrock/"

# ``claude-<family>-<major>[-<minor>]`` with the trailing date stamp ignored.
# The minor group is capped at two digits and guarded by a negative lookahead so
# the release date in ``claude-opus-5-20260101-v1:0`` is not read as a minor
# version, while ``claude-opus-4-5-20251101-v1:0`` still parses as (4, 5).
_CLAUDE_VERSION_RE = re.compile(r"claude-[a-z]+-(\d+)(?:-(\d{1,2})(?!\d))?")

# First version that accepts ``thinking``/``output_config``.
_MIN_ADAPTIVE_EFFORT_VERSION = (4, 6)

_ADAPTIVE_THINKING: dict[str, Any] = {"type": "adaptive"}


def is_bedrock_model(model: str) -> bool:
    """True when the model routes through LiteLLM's Bedrock provider."""
    return model.lower().startswith(_BEDROCK_PREFIX)


def _claude_version(model: str) -> tuple[int, int] | None:
    """Parse ``(major, minor)`` out of a Claude model id, ``None`` if absent.

    An id without a minor version (``claude-opus-5``) reads as ``(5, 0)``, which
    orders correctly against both ``(4, 6)`` and ``(5, 1)``.
    """
    match = _CLAUDE_VERSION_RE.search(model.lower())
    if match is None:
        return None
    return int(match.group(1)), int(match.group(2) or 0)


def supports_adaptive_effort(model: str) -> bool:
    """True for Bedrock Claude models that take the adaptive-effort API."""
    if not is_bedrock_model(model):
        return False
    version = _claude_version(model)
    return version is not None and version >= _MIN_ADAPTIVE_EFFORT_VERSION


def is_bedrock_gen5_claude(model: str) -> bool:
    """True for Bedrock Claude models in the generation-5 line."""
    if not is_bedrock_model(model):
        return False
    version = _claude_version(model)
    return version is not None and version[0] >= 5


def supports_sampling_params(model: str) -> bool:
    """False where the provider rejects ``temperature``/``top_p`` as deprecated.

    Narrower than :func:`supports_adaptive_effort`: the 4.x models that accept
    adaptive effort still accept sampling parameters.
    """
    return not is_bedrock_gen5_claude(model)


def apply_reasoning_effort(
    params: dict[str, Any],
    model: str,
    reasoning_effort: str | None,
) -> dict[str, Any]:
    """Attach the reasoning knob in whichever shape ``model``'s provider accepts.

    Mutates ``params`` in place and returns it. Passing ``None`` removes the
    knob entirely, which is how callers disable reasoning.
    """
    allowed = [
        param
        for param in (params.get("allowed_openai_params") or [])
        if param != "reasoning_effort"
    ]
    params.pop("reasoning_effort", None)

    if reasoning_effort is None:
        pass
    elif supports_adaptive_effort(model):
        params.setdefault("thinking", dict(_ADAPTIVE_THINKING))
        params["output_config"] = {"effort": reasoning_effort}
    elif is_bedrock_model(model):
        # 4-5 and older on Bedrock expose no reasoning knob in any shape.
        pass
    else:
        params["reasoning_effort"] = reasoning_effort
        allowed.append("reasoning_effort")

    if allowed:
        params["allowed_openai_params"] = allowed
    else:
        params.pop("allowed_openai_params", None)
    return params

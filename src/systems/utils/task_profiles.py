"""Shared prompt profiles and model-visible records for continual streams."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class MemorySection:
    """One task-specific memory chapter shared across system algorithms."""

    title: str
    guidance: str


@dataclass(frozen=True)
class TaskPromptProfile:
    """Task-specific guidance shared by continual-learning system wrappers."""

    actor_guidance: str
    memory_guidance: str
    memory_sections: tuple[MemorySection, ...]


TASK_PROMPT_PROFILES = {
    "exploitable_poker": TaskPromptProfile(
        actor_guidance=(
            "Play the current heads-up Texas Hold'em decision and return one legal "
            "action."
        ),
        memory_guidance=(
            "Keep opponent-specific evidence scoped to the opponent shown in the "
            "task prompt and separate it from general poker strategy."
        ),
        memory_sections=(
            MemorySection(
                "OPPONENT-SPECIFIC EXPLOITS AND BETTING PATTERNS",
                "Evidence-calibrated hypotheses for the opponents shown in task "
                "prompts.",
            ),
            MemorySection(
                "HAND EVIDENCE, FEEDBACK CALIBRATION, AND VALIDATION TRAPS",
                "Examples and warnings about samples, variance, legal actions, "
                "sizing, and position.",
            ),
            MemorySection(
                "GENERAL POKER AND META-REASONING STRATEGIES",
                "Transferable rules grounded in the current hand.",
            ),
        ),
    ),
    "database_exploration": TaskPromptProfile(
        actor_guidance=(
            "Answer the current database question accurately while using as few "
            "exploratory SQLite queries as practical."
        ),
        memory_guidance=(
            "Retain reusable schema discoveries, query patterns, worked examples, "
            "and validation traps as fallible reference material."
        ),
        memory_sections=(
            MemorySection(
                "SOLUTIONS, IMPLEMENTATION PATTERNS, AND CODE SNIPPETS",
                "Use this form for each entry:\n"
                "<memory_item>\n"
                "<description>Problem context, purpose, and question references."
                "</description>\n"
                "<example>A concise SQL example or efficient strategy.</example>\n"
                "</memory_item>\n"
                "** Count: [Usage count]",
            ),
            MemorySection(
                "EDGE CASES AND VALIDATION TRAPS",
                "Important failure modes, checks, and limitations, with usage counts.",
            ),
            MemorySection(
                "GENERAL META-REASONING STRATEGIES",
                "Reusable problem-solving frameworks and heuristics, with usage "
                "counts.",
            ),
        ),
    ),
}


def task_prompt_profile(task_name: str) -> TaskPromptProfile:
    try:
        return TASK_PROMPT_PROFILES[task_name]
    except KeyError as exc:
        raise ValueError(f"unsupported continual task profile: {task_name!r}") from exc


def render_empty_memory(
    task_name: str,
    *,
    version: int | None = None,
    heading_prefix: str = "",
) -> str:
    """Render an initially empty Markdown memory from the shared chapter profile."""

    profile = task_prompt_profile(task_name)
    parts = [f"Version: {version}"] if version is not None else []
    for section in profile.memory_sections:
        parts.extend([f"{heading_prefix}{section.title}", "(empty)"])
    return "\n\n".join(parts) + "\n"


def render_memory_structure(task_name: str) -> str:
    """Render the Curator's requested cheatsheet structure."""

    profile = task_prompt_profile(task_name)
    parts = ["<cheatsheet>", "Version: [Version Number]"]
    for section in profile.memory_sections:
        parts.extend([section.title, f"[{section.guidance}]"])
    parts.append("</cheatsheet>")
    return "\n\n".join(parts)

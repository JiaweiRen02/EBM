"""Shared local-trace helpers for systems with custom interaction loops."""

import json
from pathlib import Path
import re
from typing import Any

from pydantic import BaseModel

from ...interface import Query


def _build_local_trace_response(
    *,
    response_json: str | None,
    error_type: str | None,
    error_message: str | None,
    error_evidence: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if error_type is not None:
        payload = {
            "format": "error",
            "type": error_type,
            "message": error_message or "",
        }
        if error_evidence is not None:
            payload["evidence"] = _json_safe(error_evidence)
        return payload
    if response_json is not None:
        try:
            return {
                "format": "json",
                "content": json.loads(response_json),
            }
        except (json.JSONDecodeError, TypeError):
            return {
                "format": "txt",
                "content": response_json,
            }
    return {
        "format": "txt",
        "content": "",
    }


def _write_pretty_local_trace_files(
    trace_dir: Path,
    file_prefix: str,
    payload: dict[str, Any],
) -> None:
    event_name = f"event_{payload['event_index']:04d}"
    stem = f"{file_prefix}_{event_name}" if file_prefix else event_name
    json_path = trace_dir / f"{stem}.json"
    txt_path = trace_dir / f"{stem}.txt"
    json_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    txt_path.write_text(_format_local_trace_text(payload), encoding="utf-8")


def _format_local_trace_text(payload: dict[str, Any]) -> str:
    lines: list[str] = [f"event_index: {payload['event_index']}", "", "MESSAGES"]
    for index, message in enumerate(payload.get("messages", []), start=1):
        role = str(message.get("role", "unknown")).upper()
        content = str(message.get("content", ""))
        lines.extend(["", f"[{index}] {role}", content])

    response = payload.get("response", {})
    response_format = response.get("format", "txt")
    lines.extend(["", "RESPONSE", f"format: {response_format}", ""])
    if response_format == "json":
        lines.append(json.dumps(response.get("content"), ensure_ascii=False, indent=2))
    elif response_format == "error":
        lines.append(f"{response.get('type', 'Error')}: {response.get('message', '')}")
        if response.get("evidence") is not None:
            lines.extend(
                [
                    "",
                    "STRUCTURED OUTPUT EVIDENCE",
                    json.dumps(response["evidence"], ensure_ascii=False, indent=2),
                ]
            )
    else:
        lines.append(str(response.get("content", "")))
    return "\n".join(lines).rstrip() + "\n"


def _local_trace_scope_and_prefix(
    *,
    phase: str,
    run_index: int | None,
    instance_index: int | None,
) -> tuple[str, str]:
    if phase == "baseline":
        if instance_index is None:
            prefix = ""
        else:
            prefix = f"baseline_instance_{instance_index + 1:06d}"
        return "baseline", prefix
    if run_index is None:
        return _safe_path_segment(phase), ""
    return f"run_{run_index + 1:06d}", ""


def _query_id(query: Query | None) -> str:
    if query is None:
        return "q_unknown"
    metadata = query.metadata or {}
    if query.instance_id and str(query.instance_id).startswith(
        "blind_spectrum_monitoring:"
    ):
        raw_scan = metadata.get("active_instance_index", query.instance_index)
        if isinstance(raw_scan, int):
            return f"scan{raw_scan + 1}"
    raw = metadata.get("question_num") or query.instance_index
    if isinstance(raw, int):
        return f"q{raw + 1 if raw == query.instance_index else raw}"
    if raw is not None:
        return re.sub(r"[^a-zA-Z0-9_]+", "_", str(raw)).strip("_") or "q_unknown"
    if query.instance_id:
        return re.sub(r"[^a-zA-Z0-9_]+", "_", query.instance_id).strip("_")
    return "q_unknown"


def _json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Path):
        return value.as_posix()
    if isinstance(value, BaseModel):
        return _json_safe(value.model_dump())
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    if isinstance(value, tuple):
        return [_json_safe(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if hasattr(value, "__dict__"):
        return _json_safe(
            {key: item for key, item in vars(value).items() if not key.startswith("_")}
        )
    return str(value)


def _infer_task_name(query: Query, fallback: str = "unknown_task") -> str:
    metadata = query.metadata or {}
    for key in ("task_name", "task"):
        value = metadata.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    if str(query.instance_id or "").startswith("poker:"):
        return "exploitable_poker"
    if getattr(query.response_schema, "__name__", "") == "DatabaseAction":
        return "database_exploration"
    return fallback


def _safe_path_segment(value: str) -> str:
    safe = re.sub(r"[^a-zA-Z0-9_.-]+", "_", value).strip("._-")
    return safe or "unknown_task"

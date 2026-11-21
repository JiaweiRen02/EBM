"""Deterministic guard for proposer-generated SQLite verification queries."""

from __future__ import annotations

import re
import sqlite3


_READ_ONLY_PREFIXES = frozenset({"SELECT", "WITH", "PRAGMA", "EXPLAIN"})
_WRITE_KEYWORDS = re.compile(
    r"\b(?:INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|REPLACE|ATTACH|DETACH|"
    r"VACUUM|REINDEX|ANALYZE|BEGIN|COMMIT|ROLLBACK|SAVEPOINT|RELEASE)\b",
    re.IGNORECASE,
)


def validate_read_only_sql(sql: str) -> str:
    """Return normalized SQL or raise ValueError for unsafe/multiple statements."""
    normalized = sql.strip()
    if not normalized:
        raise ValueError("verification SQL must not be empty")
    if _contains_multiple_statements(normalized):
        raise ValueError("verification SQL must contain exactly one statement")
    visible = _strip_literals_and_comments(normalized).strip()
    match = re.match(r"([A-Za-z]+)", visible)
    if match is None or match.group(1).upper() not in _READ_ONLY_PREFIXES:
        raise ValueError("verification SQL must be a read-only SQLite statement")
    if match.group(1).upper() == "PRAGMA" and "=" in visible:
        raise ValueError("verification PRAGMA must not assign a value")
    if _WRITE_KEYWORDS.search(visible):
        raise ValueError("verification SQL contains a mutating SQLite keyword")
    return normalized


def _contains_multiple_statements(sql: str) -> bool:
    for index, character in enumerate(sql):
        if character != ";":
            continue
        if not sqlite3.complete_statement(sql[: index + 1]):
            continue
        if _strip_literals_and_comments(sql[index + 1 :]).strip(" ;\t\r\n"):
            return True
    return False


def _strip_literals_and_comments(sql: str) -> str:
    output: list[str] = []
    index = 0
    while index < len(sql):
        if sql.startswith("--", index):
            end = sql.find("\n", index + 2)
            if end == -1:
                break
            output.append("\n")
            index = end + 1
            continue
        if sql.startswith("/*", index):
            end = sql.find("*/", index + 2)
            if end == -1:
                break
            output.append(" ")
            index = end + 2
            continue
        if sql[index] in {"'", '"'}:
            quote = sql[index]
            output.append(" ")
            index += 1
            while index < len(sql):
                if sql[index] == quote:
                    if index + 1 < len(sql) and sql[index + 1] == quote:
                        index += 2
                        continue
                    index += 1
                    break
                index += 1
            continue
        output.append(sql[index])
        index += 1
    return "".join(output)

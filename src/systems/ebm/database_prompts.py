"""Database role prompts and output contracts."""

import re

from .roles import (
    VALIDATED_MEMORY_PROMPT,
    UNVALIDATED_MEMORY_PROMPT,
    compose_prompt,
)
from .database_roles import (
    PROPOSER_COMMON_PROMPT,
    VALIDATOR_COMMON_PROMPT,
    SOLVER_COMMON_PROMPT,
)

DATABASE_CHANGE_NOTICE_PROMPT = (
    "Pay attention to the database change notice; previous beliefs may no longer "
    "be reliable after change."
)

_PROPOSER_OUTPUT_PROMPT = r"""OUTPUT FORMAT
Return exactly one JSON object with keys "actions" and "rationale". Return no
Markdown, code fence, commentary, or extra keys. actions contains 1 to 5 items.
At most one item may have verification non-null. The following are the only
legal item shapes; repeat the complete object and use JSON null where shown.

ADD from historical evidence:
{"action":"add","mutation_id":"m1","claim":{"scope":"dataset/table/column","claim_key":"stable.scoped.property","statement":"one atomic fact"},"evidence_id":"e000001","verification":null,"rationale":"why this evidence supports a reusable current fact"}

ADD as the one active hypothesis:
{"action":"add","mutation_id":"m1","claim":{"scope":"dataset/table/column","claim_key":"stable.scoped.property","statement":"one atomic hypothesis"},"evidence_id":null,"verification":{"sql":"SELECT ...","purpose":"test this claim","support_interpretation":"result pattern that supports it","refute_interpretation":"result pattern that refutes it"},"rationale":"why this uncertainty matters"}

REVISE/revalidate (claim may be null to reuse the existing content exactly):
{"action":"revise","mutation_id":"m1","target_claim_id":"c0001","revision_mode":"revalidate","claim":null,"evidence_id":"e000001","verification":null,"rationale":"why the existing claim should be checked with this evidence"}

REVISE/replace:
{"action":"revise","mutation_id":"m1","target_claim_id":"c0001","revision_mode":"replace","claim":{"scope":"dataset/table/column","claim_key":"same.semantic.slot","statement":"corrected atomic fact"},"evidence_id":"e000001","verification":null,"rationale":"why this is a correction of the same fact"}

REVISE/invalidate:
{"action":"revise","mutation_id":"m1","target_claim_id":"c0001","revision_mode":"invalidate","claim":null,"evidence_id":"e000001","verification":null,"rationale":"why the old claim is unusable without asserting a replacement"}

Any ADD or REVISE may use the active-hypothesis evidence form by setting
evidence_id to null and verification to the four-field object shown above, but
only one action in the whole batch may do so.

NOOP (must be the sole action):
{"actions":[{"action":"noop","mutation_id":"m1","reason":"no relevant reusable claim is justified"}],"rationale":""}

For a non-NOOP batch, wrap the item objects exactly as:
{"actions":[<one to five legal action objects>],"rationale":"brief batch rationale"}
"""

_VALIDATOR_OUTPUT_PROMPT = r"""OUTPUT FORMAT
Return exactly one JSON object with only the key "decisions". Return no Markdown,
code fence, commentary, or extra keys. Produce exactly one decision for every
supplied non-NOOP mutation and no others. Use this exact shape:
{"decisions":[{"mutation_id":"m1","target_claim_id":null,"verdict":"support","resulting_status":"SUPPORTED","apply_revision":true,"duplicate_of_claim_id":null,"conflicting_claim_ids":[],"rationale":"what the cited SQL result directly establishes"}]}
"""


def _proposer_interface_prompt(*, enable_stale: bool) -> str:
    stale_policy = (
        "- STALE was learned before drift; it is not known false, but needs post-drift\n"
        "  evidence before material use.\n"
        if enable_stale
        else ""
    )
    return (
        DATABASE_CHANGE_NOTICE_PROMPT + "\n\n"
        "Each non-active mutation must cite exactly one evidence_id from a supplied\n"
        "historical SQL/query-result record. At most one mutation per batch may instead\n"
        "use an active verification query through the normal task interface.\n\n"
        "STATUS MEANINGS:\n"
        "- HYPOTHESIS may be wrong and needs evidence.\n"
        "- SUPPORTED has usable evidence in the current database.\n"
        + stale_policy
        + "- CONTRADICTED has been directly refuted.\n\n"
        + _PROPOSER_OUTPUT_PROMPT
    )


def _validator_interface_prompt(*, enable_stale: bool) -> str:
    statuses = ['"HYPOTHESIS"', '"SUPPORTED"', '"CONTRADICTED"']
    stale_policy = ""
    if enable_stale:
        statuses.append('"STALE"')
        stale_policy = (
            "An inconclusive revalidation preserves STALE when the target is STALE.\n"
        )
    return (
        DATABASE_CHANGE_NOTICE_PROMPT + "\n\n"
        "Each mutation cites exactly one supplied SQL/query-result evidence record.\n"
        + stale_policy
        + "\n"
        + _VALIDATOR_OUTPUT_PROMPT
        + "\nFor REVISE, target_claim_id must equal the supplied target. verdict must be one\n"
        'of "support", "refute", "inconclusive". resulting_status must be one of\n'
        + ", ".join(statuses)
        + ". Never cite a mutation,\n"
        "claim, duplicate, conflict, or evidence that was not supplied in the input.\n"
    )


PROPOSER_INTERFACE_PROMPT = _proposer_interface_prompt(enable_stale=True)
VALIDATOR_INTERFACE_PROMPT = _validator_interface_prompt(enable_stale=True)


SOLVER_INTERFACE_PROMPT = (
    DATABASE_CHANGE_NOTICE_PROMPT
    + "\n\n"
    + r"""Every QUERY, including any proposer verification already present in the current
trajectory, consumes the shared query budget.

OUTPUT FORMAT
Return exactly one JSON object and no Markdown, code fence, explanation, or extra
keys. The only legal forms are:
{"action":"QUERY","content":"<exactly one read-only SQLite statement>"}
{"action":"ANSWER","content":"<exact final value only>"}

Do not put multiple SQL statements in QUERY. Do not put derivations, labels, or
explanations in ANSWER.
"""
)


MEMORY_STATUS_PROMPT = VALIDATED_MEMORY_PROMPT

STALE_MEMORY_STATUS_PROMPT = (
    VALIDATED_MEMORY_PROMPT
    + """
- STALE was learned before database drift. STALE does not mean false, but verify
  it with post-drift evidence before materially relying on it.
"""
)


def without_solver_status_policy(prompt: str) -> str:
    """Replace label-based memory guidance in current and historical solvers."""
    prompt = prompt.replace(
        "Follow the supplied memory-status policy",
        "Treat supplied claims as fallible leads",
    )
    return re.sub(
        r"(?m)^MEMORY STATUS POLICY:\n(?:-[^\n]*(?:\n[ \t]+[^\n]*)*\n|[ \t]*\n)*",
        "MEMORY POLICY:\n"
        "All supplied claims are fallible leads. Check their scope against the current\n"
        "question and verify them with current evidence when materially relevant.\n"
        "Do not infer confidence from a claim's presence in memory.\n\n",
        prompt,
    )


def build_system_prompts(*, enable_stale: bool = True) -> dict[str, str]:
    """Build instance-local role prompts without dropping interface constraints."""
    prompts = {
        "proposer": compose_prompt(
            PROPOSER_COMMON_PROMPT,
            _proposer_interface_prompt(enable_stale=enable_stale),
        ),
        "validator": compose_prompt(
            VALIDATOR_COMMON_PROMPT,
            _validator_interface_prompt(enable_stale=enable_stale),
        ),
        "solver": compose_prompt(
            SOLVER_COMMON_PROMPT,
            (STALE_MEMORY_STATUS_PROMPT if enable_stale else MEMORY_STATUS_PROMPT)
            + "\n"
            + SOLVER_INTERFACE_PROMPT,
        ),
    }
    prompts["direct_solver"] = compose_prompt(
        SOLVER_COMMON_PROMPT,
        UNVALIDATED_MEMORY_PROMPT + "\n" + SOLVER_INTERFACE_PROMPT,
    )
    return prompts


_DEFAULT_PROMPTS = build_system_prompts()
PROPOSER_SYSTEM_PROMPT = _DEFAULT_PROMPTS["proposer"]
VALIDATOR_SYSTEM_PROMPT = _DEFAULT_PROMPTS["validator"]
SOLVER_SYSTEM_PROMPT = _DEFAULT_PROMPTS["solver"]
DIRECT_SOLVER_SYSTEM_PROMPT = _DEFAULT_PROMPTS["direct_solver"]

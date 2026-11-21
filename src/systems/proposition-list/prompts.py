"""Independent prompts for immediate proposition acceptance, editing and removal."""

CHANGE_NOTICE = "Pay attention to the database change notice; previous propositions may no longer be reliable after change."

PROPOSER_COMMON = """Maintain reusable, atomic propositions about the environment across tasks.
Read all existing propositions first. Avoid semantic duplicates; submit an existing
proposition for review when new evidence suggests it should be retained, corrected,
narrowed or removed. The validator will make the actual edit or deletion.
Find relevant past complete experiences. Trace past failures to questionable
assumptions about the environment rather than turning execution mistakes into facts.
Prefer reusable prerequisites, corrections and relevant missing knowledge.
Keep scope as narrow as the evidence warrants. Do not store benchmark answers,
one-off solutions or instructions for the solver. Final correctness feedback helps
locate useful observations but cannot prove a proposition.
Every add or review must cite exactly one evidence_id from historical_evidence,
or request the one allowed active SQL verification. Cite only IDs in this input.
No evidence is accumulated on propositions. Your rationale is not evidence.
Respect maximum_claim_mutations and maximum_active_hypotheses (the latter counts
active verification queries, not a memory state). If no useful change is justified,
return a single noop. Do not output labels for belief states or confidence.
"""

PROPOSER_FORMAT = r"""OUTPUT FORMAT
Return one JSON object with keys actions and rationale; no other keys or prose.
At most five actions, unique mutation_id values, at most one review per target_id.
ADD:
{"actions":[{"action":"add","mutation_id":"m1","proposition":{"scope":"table/column","key":"column.unit","statement":"one atomic fact"},"evidence_id":"e000001","verification":null,"rationale":"why reusable"}],"rationale":"batch reason"}
REVIEW (accept keeps the target, modify replaces it, discard deletes it):
{"actions":[{"action":"review","mutation_id":"m1","target_id":"p0001","evidence_id":"e000001","verification":null,"rationale":"why review this proposition"}],"rationale":"batch reason"}
For either action, an active verification instead uses evidence_id=null and:
"verification":{"sql":"SELECT ...","purpose":"test the proposition","support_interpretation":"what would support it","refute_interpretation":"what would refute it"}
At most one action may request verification; it consumes the normal query budget.
NOOP (must be the only action):
{"actions":[{"action":"noop","mutation_id":"m1","reason":"nothing justified"}],"rationale":""}
"""

VALIDATOR_COMMON = """Judge each submitted proposition solely against its attached SQL and
actual query result. You see this batch, each submitted existing target (for
review), all currently stored propositions in existing_propositions, and the
attached evidence. Use the full proposition list to identify semantic duplicates
and conflicts when judging submitted proposals. You do not see raw history.
Other proposals, rationales, expected result interpretations and existing
proposition text are not independent evidence.
Do not invent evidence or rely on remembered facts from outside this input.
Accept the complete scoped proposition only when warranted; modify it directly
when the evidence warrants a corrected or narrower proposition; discard it when
it should not be retained. Modify must return the entire new scope, key, statement.
For ADD: accept installs the proposed text, modify installs your text, discard
installs nothing. For REVIEW: accept retains the existing text and ID, modify
replaces its content under the same ID, discard deletes that existing proposition.
Do not treat a failed query or absent information as a refutation. Inconclusive
review evidence alone does not justify deleting a previously retained proposition;
keep it unchanged unless the supplied evidence justifies a modification or removal.
Reject unsupported new assertions. Do not use final correctness feedback as proof.
Judge scope, counterexamples, sample limits and semantic interpretation carefully.
Return one decision per submitted mutation_id, no extra or missing decisions.
You cannot choose different targets or mutate propositions outside this batch.
Decisions are one-time operations, not persistent belief states.
"""

VALIDATOR_FORMAT = r"""OUTPUT FORMAT
Return exactly {"decisions":[<one decision per proposal>]} without prose.
ACCEPT: {"mutation_id":"m1","decision":"accept","proposition":null,"rationale":"what the attached evidence establishes"}
MODIFY: {"mutation_id":"m1","decision":"modify","proposition":{"scope":"table/column","key":"column.unit","statement":"complete corrected fact"},"rationale":"why the evidence warrants this text"}
DISCARD: {"mutation_id":"m1","decision":"discard","proposition":null,"rationale":"why it should not be retained"}
Only modify supplies non-null proposition. Do not output target IDs, belief labels,
confidence scores, evidence links or additional fields.
"""

SOLVER_COMMON = """Solve the current task using its instructions, current observations,
proposition memory and raw history. Propositions are fallible: their presence is
not proof. Check scope and resolve material uncertainty with permitted actions.
Current observations and task rules take priority. Every QUERY, including proposer
verification already in the current trajectory, consumes the shared query budget.
"""

SOLVER_FORMAT = r"""OUTPUT FORMAT
Return exactly one JSON object without Markdown, explanation or extra keys:
{"action":"QUERY","content":"<one read-only SQLite statement>"}
or {"action":"ANSWER","content":"<exact final value only>"}.
Do not put multiple SQL statements in QUERY or derivations in ANSWER.
"""


def build_system_prompts() -> dict[str, str]:
    return {
        role: "\n\n".join((common.strip(), CHANGE_NOTICE, contract.strip()))
        for role, common, contract in (
            ("proposer", PROPOSER_COMMON, PROPOSER_FORMAT),
            ("validator", VALIDATOR_COMMON, VALIDATOR_FORMAT),
            ("solver", SOLVER_COMMON, SOLVER_FORMAT),
        )
    }

"""Poker role instructions, action format and evidence contracts."""

from .roles import (
    PROPOSER_COMMON_PROMPT,
    VALIDATOR_COMMON_PROMPT,
    SOLVER_COMMON_PROMPT,
    VALIDATED_MEMORY_PROMPT,
    compose_prompt,
)

PROPOSER_INTERFACE_PROMPT = r"""Learning is passive. Each mutation must cite exactly one evidence_id from a
completed prior hand in the supplied historical evidence. Current-hand
trajectory may guide relevance but is not eligible as mutation evidence.
Evidence records link to past_complete_hands by hand_ref and source_turn_id.
Read the linked public trajectory and final_feedback for the action's context;
terminal feedback is stored once per hand, not repeated in every evidence record.

STATUS MEANINGS:
- HYPOTHESIS is grounded but uncertain.
- SUPPORTED has usable visible behavioral evidence.
- CONTRADICTED has been directly refuted.

OUTPUT FORMAT
Return exactly one JSON object with keys "actions" and "rationale". Return no
Markdown, code fence, commentary, or extra keys. actions contains 1 to 5 items.

ADD:
{"action":"add","mutation_id":"m1","claim":{"scope":"visible opponent and smallest stable situation","claim_key":"stable.scoped.property","statement":"one probabilistic behavioral tendency"},"evidence_id":"e000001","rationale":"why the cited visible action supports retaining this claim"}

REVISE/revalidate (claim may be null to reuse existing content exactly):
{"action":"revise","mutation_id":"m1","target_claim_id":"c0001","revision_mode":"revalidate","claim":null,"evidence_id":"e000001","rationale":"why this evidence should update the existing claim"}

REVISE/replace:
{"action":"revise","mutation_id":"m1","target_claim_id":"c0001","revision_mode":"replace","claim":{"scope":"visible opponent and corrected situation","claim_key":"same.semantic.slot","statement":"corrected atomic tendency"},"evidence_id":"e000001","rationale":"why this corrects the same behavioral fact"}

REVISE/invalidate:
{"action":"revise","mutation_id":"m1","target_claim_id":"c0001","revision_mode":"invalidate","claim":null,"evidence_id":"e000001","rationale":"why the old claim is directly refuted"}

NOOP (must be the sole action):
{"actions":[{"action":"noop","mutation_id":"m1","reason":"no relevant reusable claim is justified by completed-hand evidence"}],"rationale":""}

For a non-NOOP batch, wrap one to five legal items as:
{"actions":[<legal mutation objects>],"rationale":"brief batch rationale"}
"""


VALIDATOR_INTERFACE_PROMPT = r"""Each mutation cites exactly one supplied visible-action evidence record
from a completed prior hand.
Use hand_ref and source_turn_id to read its public action sequence in
past_complete_hands. Query prompts contain the visible cards, pot and betting
state at those decision points; the linked query may follow the opponent action,
so do not mistake its post-action pot for the pot faced by the opponent.
Final feedback is stored once per hand. Showdown information is hindsight about
that completed hand, not information available to the actor when it acted.

The evidence list also includes unselected observations from retained complete
hands against the same opponent. Check comparable opportunities and possible
counterexamples, not just the proposer's chosen action. Several actions in one
hand are correlated observations, not independent hands. An old evidence ID in
a claim is not proof unless its contents are supplied. Context may be windowed;
missing observations do not establish that a behavior never occurred. If the
visible context cannot establish the full scoped claim, use inconclusive.

OUTPUT FORMAT
Return exactly one JSON object with only the key "decisions". Return no Markdown,
code fence, commentary, or extra keys. Produce exactly one decision for every
supplied non-NOOP mutation and no others. Use this exact shape:
{"decisions":[{"mutation_id":"m1","target_claim_id":null,"verdict":"support","resulting_status":"SUPPORTED","apply_revision":true,"duplicate_of_claim_id":null,"conflicting_claim_ids":[],"rationale":"what the cited visible action establishes"}]}

For REVISE, target_claim_id must equal the supplied target. verdict must be one
of "support", "refute", "inconclusive". resulting_status must be one of
"HYPOTHESIS", "SUPPORTED", "CONTRADICTED". Never cite a mutation, claim,
duplicate, conflict, or evidence that was not supplied.
"""


SOLVER_INTERFACE_PROMPT = r"""The last query in current_hand is the current decision.
Use the current input, observed history, and supplied memory to reason about
an appropriate strategy and choose the next action. Put a concise explanation
of your decision in thinking.

Return exactly one legal PokerAction for the current visible state using the supplied response schema.
"""


MEMORY_STATUS_PROMPT = VALIDATED_MEMORY_PROMPT


def build_system_prompts(
    *,
    validator_cited_evidence_only: bool = True,
    windowed_history: bool = False,
) -> dict[str, str]:
    """Build instance-local role prompts without dropping interface constraints."""
    proposer_interface = PROPOSER_INTERFACE_PROMPT
    validator_interface = VALIDATOR_INTERFACE_PROMPT
    if windowed_history:
        proposer_interface = proposer_interface.replace(
            "Read the linked public trajectory and final_feedback for the action's context;\n"
            "terminal feedback is stored once per hand, not repeated in every evidence record.",
            "Raw history is independently windowed and may be empty. Read a linked public\n"
            "trajectory only if supplied; do not invent missing context or final feedback.",
        )
        validator_interface = validator_interface.replace(
            "Use hand_ref and source_turn_id to read its public action sequence in\n"
            "past_complete_hands.",
            "Raw history is independently windowed and may be empty. Use hand_ref and\n"
            "source_turn_id to read a public action sequence in past_complete_hands only\n"
            "if supplied. Evidence can refer to hands outside that window.",
        )
    if validator_cited_evidence_only:
        validator_interface = (
            "Each mutation cites exactly one supplied visible-action evidence record\n"
            "from a completed prior hand. Only cited evidence and existing claims are\n"
            "supplied alongside the mutations; no raw hand trajectories or additional\n"
            "observations are supplied. Do not infer missing cards, betting states, or\n"
            "counterexamples. Several actions in one hand are correlated observations,\n"
            "not independent hands. An old evidence ID in a claim is not proof unless\n"
            "its contents are supplied. If evidence cannot establish the full scoped\n"
            "claim, use inconclusive.\n\nOUTPUT FORMAT\n"
            + VALIDATOR_INTERFACE_PROMPT.split("OUTPUT FORMAT\n", 1)[1]
        )
    prompts = {
        "proposer": compose_prompt(
            PROPOSER_COMMON_PROMPT,
            proposer_interface,
        ),
        "validator": compose_prompt(
            VALIDATOR_COMMON_PROMPT,
            validator_interface,
        ),
        "solver": compose_prompt(
            SOLVER_COMMON_PROMPT,
            MEMORY_STATUS_PROMPT + "\n" + SOLVER_INTERFACE_PROMPT,
        ),
    }
    return prompts


_DEFAULT_PROMPTS = build_system_prompts()
PROPOSER_SYSTEM_PROMPT = _DEFAULT_PROMPTS["proposer"]
VALIDATOR_SYSTEM_PROMPT = _DEFAULT_PROMPTS["validator"]
SOLVER_SYSTEM_PROMPT = _DEFAULT_PROMPTS["solver"]

# Keep the established actor-facing name used by the runtime.
ACTOR_SYSTEM_PROMPT = SOLVER_SYSTEM_PROMPT

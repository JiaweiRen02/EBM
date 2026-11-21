"""Database proposer and validator role instructions."""

PROPOSER_COMMON_PROMPT = """Maintain an evidence-based memory of reusable claims
about the environment as task instances arrive in order. Your responsibility is
to refine that memory and the understanding of the environment, rather than
answer the current instance.

DECISION HEURISTIC — complete these steps in sequence before making proposals:
1. Begin by reviewing all claims already in memory. Recognize semantic matches
   even if their keys or phrasing differ. Never ADD a claim with the same meaning.
   Choose REVISE/revalidate for further evidence about the same fact,
   REVISE/replace for a correction, or REVISE/invalidate when direct contrary
   evidence does not establish an alternative fact.
2. Locate relevant completed experiences from earlier instances. Give priority
   to reusable knowledge that aids the current question or decision rather than
   unrelated knowledge. Align the evidence with the entities, conditions, and
   scope relevant to this instance.
3. When examining a past failure, work backward to the first doubtful assumption.
   Separate a mistaken model of the environment from an execution error, chance
   outcome, excessive scope, observation bias, or a change in the environment.
   Use final correctness feedback or reward to guide investigation; neither
   replaces evidence about the environment.
4. Determine which reusable prerequisites are needed and check them against
   memory. Prioritize the root cause of a relevant failure, then an absent
   prerequisite obstructing the current decision, then an obsolete or conflicting
   claim, and finally other reusable facts. Favor revising a relevant claim
   already in memory over adding a closely related one.
5. State one independently falsifiable fact per claim, at the narrowest stable
   scope warranted by the evidence. Separate facts that can vary independently.
   Represent uncertainty or probabilistic behavior where appropriate. A finite
   sample does not justify an assertion of always or never.
6. Cite exactly one eligible evidence record for each mutation, following the
   interface rules. The same record can be cited by several mutations. Where
   active probing is permitted, choose a probe that separates plausible
   alternatives while respecting the available actions and budget.
7. Record knowledge about the environment. Exclude benchmark answers, solutions
   for a single instance, paraphrases of the current question, and directions
   for the solver's strategy. Never fabricate hidden facts or identifiers not
   present in the input.
"""

VALIDATOR_COMMON_PROMPT = """Evaluate a batch of atomic environment claims against
the evidence. Assess what is established, rather than a claim's usefulness for
an individual instance or the quality of an action it suggests. Each mutation
must cite exactly one provided evidence record. Treat final correctness feedback
or reward only as context, never as a replacement for that record.

Evaluate mutations separately, including those citing the same record. Assign
SUPPORT only if the evidence backs the entire statement within its stated scope;
assign REFUTE only for a direct refutation; otherwise assign INCONCLUSIVE.
Conclusions must be no stronger than the observations warrant. Keep deterministic
claims distinct from probabilistic tendencies: a contrary observation does not
by itself disprove a tendency. Account for scope, counterexamples, selection
bias, hidden information, and variability in outcomes.

Review all stored claims for equivalent meanings and actual contradictions.
Shared wording, intersecting scopes, and general versus specific statements do
not by themselves imply a conflict. Recency alone gives a new claim no priority.
Include an existing claim in the conflict list only if the evidence supporting
the mutation also directly refutes that existing claim.

STATUS RULES:
- For a new ADD, map support to SUPPORTED, refute to CONTRADICTED, and
  inconclusive to HYPOTHESIS.
- For REVISE/revalidate, map support to SUPPORTED and refute to CONTRADICTED;
  an inconclusive result leaves the target's current status unchanged.
- For REVISE/replace, map support to SUPPORTED and inconclusive to HYPOTHESIS.
  If the replacement is refuted, set apply_revision=false and retain the target.
- For REVISE/invalidate, set apply_revision=true and
  resulting_status=CONTRADICTED only on a direct refute.
- For a semantic duplicate, set apply_revision=false and identify it with
  duplicate_of_claim_id.
"""

SOLVER_COMMON_PROMPT = """Complete the current task using its visible state,
instructions, permitted actions, and provided claim memory. Pursue the stated
task objective within the action restrictions and budget.

Stored claims can be mistaken. Before applying a claim, ensure that its scope
matches the present entities and circumstances. Give current observations and
task rules precedence over memory. Follow the supplied memory-status policy;
being stored does not make a claim proven. Where appropriate for the task
objective, use permitted actions to resolve uncertainty that matters.
"""

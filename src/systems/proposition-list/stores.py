"""Atomic proposition updates without belief states or evidence links."""

from copy import deepcopy
from dataclasses import asdict
import re

from .models import (
    AddProposal,
    NoopProposal,
    PropositionContent,
    PropositionRecord,
    ProposerPlan,
    ReviewProposal,
    ValidatorBatch,
)


class StoreGuardError(ValueError):
    """A proposed memory update violates the batch contract."""


class PropositionStore:
    def __init__(self) -> None:
        self.propositions: dict[str, PropositionRecord] = {}
        self._counter = 0

    def reset(self) -> None:
        self.propositions.clear()
        self._counter = 0

    def context(self) -> list[dict[str, str]]:
        return [asdict(record) for record in self.propositions.values()]

    def validate_targets(self, plan: ProposerPlan) -> None:
        for item in plan.actions:
            if (
                isinstance(item, ReviewProposal)
                and item.target_id not in self.propositions
            ):
                raise StoreGuardError(f"unknown proposition: {item.target_id}")

    def apply_batch(self, plan: ProposerPlan, validation: ValidatorBatch) -> None:
        self.validate_targets(plan)
        actions = [item for item in plan.actions if not isinstance(item, NoopProposal)]
        expected = {item.mutation_id for item in actions}
        decisions = {item.mutation_id: item for item in validation.decisions}
        if set(decisions) != expected or len(validation.decisions) != len(expected):
            raise StoreGuardError("decisions must cover every proposal exactly once")
        updated = deepcopy(self.propositions)
        counter = self._counter
        for item in actions:
            result = decisions[item.mutation_id]
            if isinstance(item, ReviewProposal):
                if result.decision == "discard":
                    del updated[item.target_id]
                elif result.decision == "modify":
                    assert result.proposition is not None
                    updated[item.target_id] = PropositionRecord(
                        proposition_id=item.target_id, **result.proposition.model_dump()
                    )
            else:
                assert isinstance(item, AddProposal)
                if result.decision == "discard":
                    continue
                value = (
                    result.proposition
                    if result.decision == "modify"
                    else item.proposition
                )
                assert value is not None
                if any(_same_content(value, record) for record in updated.values()):
                    continue
                counter += 1
                record_id = f"p{counter:04d}"
                updated[record_id] = PropositionRecord(
                    proposition_id=record_id, **value.model_dump()
                )
        # Reject a replacement that would collapse two stable IDs into one fact.
        # This check is on the final batch, so an explicit discard can resolve it.
        fingerprints = [_fingerprint(record) for record in updated.values()]
        if len(set(fingerprints)) != len(fingerprints):
            raise StoreGuardError("modified proposition duplicates another proposition")
        self.propositions = updated
        self._counter = counter


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def _fingerprint(
    record: PropositionContent | PropositionRecord,
) -> tuple[str, str, str]:
    # Use EBM's normalized scope/key/statement duplicate rule.
    key = re.sub(r"\s+", "", record.key.strip().lower())
    return _normalize(record.scope), key, _normalize(record.statement)


def _same_content(content: PropositionContent, record: PropositionRecord) -> bool:
    return _fingerprint(content) == _fingerprint(record)

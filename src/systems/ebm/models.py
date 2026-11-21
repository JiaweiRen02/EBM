"""Common claim, revision and validation records for EBM."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class StrictModel(BaseModel):
    """Base model that rejects fields not present in the advertised format."""

    model_config = ConfigDict(extra="forbid")


class ClaimStatus(str, Enum):
    HYPOTHESIS = "HYPOTHESIS"
    SUPPORTED = "SUPPORTED"
    CONTRADICTED = "CONTRADICTED"
    STALE = "STALE"


class RevisionMode(str, Enum):
    REVALIDATE = "revalidate"
    REPLACE = "replace"
    INVALIDATE = "invalidate"


class ValidatorVerdict(str, Enum):
    SUPPORT = "support"
    REFUTE = "refute"
    INCONCLUSIVE = "inconclusive"


@dataclass
class ClaimRevision:
    revision: int
    action: str
    revision_mode: str | None
    previous_content: dict[str, str] | None
    proposed_content: dict[str, str] | None
    previous_status: ClaimStatus | None
    resulting_status: ClaimStatus | None
    accepted: bool
    evidence_id: str | None
    rationale: str
    guard_reason: str | None
    instance_id: str


@dataclass
class ClaimRecord:
    claim_id: str
    scope: str
    claim_key: str
    statement: str
    status: ClaimStatus
    first_seen_instance_id: str
    last_updated_instance_id: str
    evidence_ids: list[str] = field(default_factory=list)
    conflicting_claim_ids: list[str] = field(default_factory=list)
    revisions: list[ClaimRevision] = field(default_factory=list)


class ValidatorDecision(StrictModel):
    mutation_id: str = Field(min_length=1)
    target_claim_id: str | None = None
    verdict: ValidatorVerdict
    resulting_status: ClaimStatus
    apply_revision: bool
    duplicate_of_claim_id: str | None = None
    conflicting_claim_ids: list[str] = Field(default_factory=list)
    rationale: str = Field(min_length=1)


class ValidatorBatch(StrictModel):
    decisions: list[ValidatorDecision] = Field(default_factory=list)

    @model_validator(mode="after")
    def unique_mutations(self) -> ValidatorBatch:
        mutation_ids = [decision.mutation_id for decision in self.decisions]
        if len(mutation_ids) != len(set(mutation_ids)):
            raise ValueError("validator decisions must have unique mutation_id values")
        return self


class CurrentValidatorDecision(ValidatorDecision):
    """Validator output when only evidence-based claim statuses are enabled."""

    resulting_status: Literal[
        ClaimStatus.HYPOTHESIS, ClaimStatus.SUPPORTED, ClaimStatus.CONTRADICTED
    ]


class CurrentValidatorBatch(ValidatorBatch):
    decisions: list[CurrentValidatorDecision] = Field(default_factory=list)

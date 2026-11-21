"""Database-specific claims, evidence and action schemas."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Annotated, Any, Literal

from pydantic import Field, model_validator
from .models import (
    StrictModel as StrictModel,
    ClaimStatus as ClaimStatus,
    RevisionMode as RevisionMode,
    ValidatorVerdict as ValidatorVerdict,
    ClaimRevision as ClaimRevision,
    ClaimRecord as ClaimRecord,
    ValidatorDecision as ValidatorDecision,
    ValidatorBatch as ValidatorBatch,
    CurrentValidatorDecision as CurrentValidatorDecision,
    CurrentValidatorBatch as CurrentValidatorBatch,
)


class ClaimContent(StrictModel):
    """One atomic and independently falsifiable database fact."""

    scope: str = Field(min_length=1)
    claim_key: str = Field(min_length=1)
    statement: str = Field(min_length=1)


class VerificationSpec(StrictModel):
    """One active diagnostic query for a claim without historical evidence."""

    sql: str = Field(min_length=1)
    purpose: str = Field(min_length=1)
    support_interpretation: str = Field(min_length=1)
    refute_interpretation: str = Field(min_length=1)


class AddMutation(StrictModel):
    action: Literal["add"]
    mutation_id: str = Field(min_length=1)
    claim: ClaimContent
    evidence_id: str | None = None
    verification: VerificationSpec | None = None
    rationale: str = Field(min_length=1)

    @model_validator(mode="after")
    def require_one_evidence_source(self) -> AddMutation:
        if (self.evidence_id is None) == (self.verification is None):
            raise ValueError("add requires exactly one of evidence_id or verification")
        return self


class ReviseMutation(StrictModel):
    action: Literal["revise"]
    mutation_id: str = Field(min_length=1)
    target_claim_id: str = Field(min_length=1)
    revision_mode: RevisionMode
    claim: ClaimContent | None = None
    evidence_id: str | None = None
    verification: VerificationSpec | None = None
    rationale: str = Field(min_length=1)

    @model_validator(mode="after")
    def validate_revision_shape(self) -> ReviseMutation:
        if (self.evidence_id is None) == (self.verification is None):
            raise ValueError(
                "revise requires exactly one of evidence_id or verification"
            )
        if self.revision_mode is RevisionMode.REPLACE and self.claim is None:
            raise ValueError("replace requires claim")
        if self.revision_mode is RevisionMode.INVALIDATE and self.claim is not None:
            raise ValueError("invalidate requires claim=null")
        return self


class NoopMutation(StrictModel):
    action: Literal["noop"]
    mutation_id: str = Field(min_length=1)
    reason: str = Field(min_length=1)


ClaimMutation = Annotated[
    AddMutation | ReviseMutation | NoopMutation,
    Field(discriminator="action"),
]


class ProposerPlan(StrictModel):
    """One proposer batch for an instance."""

    actions: list[ClaimMutation] = Field(min_length=1, max_length=5)
    rationale: str = ""

    @model_validator(mode="after")
    def validate_batch(self) -> ProposerPlan:
        mutation_ids = [action.mutation_id for action in self.actions]
        if len(mutation_ids) != len(set(mutation_ids)):
            raise ValueError("mutation_id values must be unique")
        noops = [action for action in self.actions if action.action == "noop"]
        if noops and len(self.actions) != 1:
            raise ValueError("noop must be the only action")
        verifications = [
            action
            for action in self.actions
            if getattr(action, "verification", None) is not None
        ]
        if len(verifications) > 1:
            raise ValueError("at most one active hypothesis is allowed")
        targets = [
            action.target_claim_id
            for action in self.actions
            if isinstance(action, ReviseMutation)
        ]
        if len(targets) != len(set(targets)):
            raise ValueError("a claim may be revised at most once per batch")
        return self


@dataclass
class EvidenceRecord:
    evidence_id: str
    instance_id: str
    instance_index: int | None
    interaction_index: int
    stage: str
    sql: str
    query_feedback: str
    successful: bool
    error_kind: str | None
    result_truncated: bool = False
    final_feedback: str | None = None
    derived_claim_ids: list[str] = field(default_factory=list)


@dataclass
class ExperienceRecord:
    instance_id: str
    instance_index: int | None
    question: str
    proposer_plan: dict[str, Any] | None = None
    trajectory: list[dict[str, Any]] = field(default_factory=list)
    final_feedback: str | None = None


@dataclass
class PendingVerification:
    mutation_id: str
    evidence_id: str
    sql: str

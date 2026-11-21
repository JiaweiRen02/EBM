"""Status-free proposals and transient validation decisions."""

from dataclasses import dataclass, field
from typing import Annotated, Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class PropositionContent(StrictModel):
    scope: str = Field(min_length=1)
    key: str = Field(min_length=1)
    statement: str = Field(min_length=1)


class VerificationSpec(StrictModel):
    sql: str = Field(min_length=1)
    purpose: str = Field(min_length=1)
    support_interpretation: str = Field(min_length=1)
    refute_interpretation: str = Field(min_length=1)


class EvidenceProposal(StrictModel):
    mutation_id: str = Field(min_length=1)
    evidence_id: str | None = None
    verification: VerificationSpec | None = None
    rationale: str = Field(min_length=1)

    @model_validator(mode="after")
    def one_evidence_source(self) -> Self:
        if (self.evidence_id is None) == (self.verification is None):
            raise ValueError("exactly one evidence_id or verification is required")
        return self


class AddProposal(EvidenceProposal):
    action: Literal["add"]
    proposition: PropositionContent


class ReviewProposal(EvidenceProposal):
    action: Literal["review"]
    target_id: str = Field(min_length=1)


class NoopProposal(StrictModel):
    action: Literal["noop"]
    mutation_id: str = Field(min_length=1)
    reason: str = Field(min_length=1)


Proposal = Annotated[
    AddProposal | ReviewProposal | NoopProposal, Field(discriminator="action")
]


class ProposerPlan(StrictModel):
    actions: list[Proposal] = Field(min_length=1, max_length=5)
    rationale: str = ""

    @model_validator(mode="after")
    def check_batch(self) -> Self:
        ids = [item.mutation_id for item in self.actions]
        if len(set(ids)) != len(ids):
            raise ValueError("mutation IDs must be unique")
        if (
            any(isinstance(item, NoopProposal) for item in self.actions)
            and len(self.actions) != 1
        ):
            raise ValueError("noop must be the only action")
        targets = [
            item.target_id for item in self.actions if isinstance(item, ReviewProposal)
        ]
        if len(set(targets)) != len(targets):
            raise ValueError("each proposition may be reviewed only once per batch")
        if (
            sum(
                getattr(item, "verification", None) is not None for item in self.actions
            )
            > 1
        ):
            raise ValueError("at most one active verification query is allowed")
        return self


class ValidatorDecision(StrictModel):
    mutation_id: str = Field(min_length=1)
    decision: Literal["accept", "modify", "discard"]
    proposition: PropositionContent | None = None
    rationale: str = Field(min_length=1)

    @model_validator(mode="after")
    def modification_content(self) -> Self:
        if (self.decision == "modify") != (self.proposition is not None):
            raise ValueError("only modify requires complete proposition content")
        return self


class ValidatorBatch(StrictModel):
    decisions: list[ValidatorDecision] = Field(default_factory=list)

    @model_validator(mode="after")
    def unique_decisions(self) -> Self:
        ids = [item.mutation_id for item in self.decisions]
        if len(set(ids)) != len(ids):
            raise ValueError("decision mutation IDs must be unique")
        return self


@dataclass
class PropositionRecord:
    proposition_id: str
    scope: str
    key: str
    statement: str


@dataclass
class ExperienceRecord:
    instance_id: str
    instance_index: int | None
    question: str
    trajectory: list[dict[str, Any]] = field(default_factory=list)
    final_feedback: str | None = None


@dataclass
class PendingVerification:
    mutation_id: str
    evidence_id: str
    sql: str

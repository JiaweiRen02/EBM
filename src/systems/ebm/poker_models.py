"""Typed public and internal records for symbolic poker memory."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Annotated, Any, Literal, TypeAliasType

from pydantic import BaseModel, ConfigDict, Field, model_validator
from .models import (
    StrictModel as StrictModel,
    ClaimStatus as ClaimStatus,
    RevisionMode as RevisionMode,
    ValidatorVerdict as ValidatorVerdict,
    ClaimRevision as ClaimRevision,
    ClaimRecord as ClaimRecord,
    ValidatorDecision as SharedValidatorDecision,
    ValidatorBatch as SharedValidatorBatch,
)


class ProposerModel(BaseModel):
    """Parse required proposer fields and discard unrecognized metadata."""

    model_config = ConfigDict(extra="ignore")


class PokerStreet(str, Enum):
    PREFLOP = "PREFLOP"
    FLOP = "FLOP"
    TURN = "TURN"
    RIVER = "RIVER"


class PokerTrigger(str, Enum):
    FACING_SYSTEM_AGGRESSION = "FACING_SYSTEM_AGGRESSION"
    AFTER_SYSTEM_CHECK = "AFTER_SYSTEM_CHECK"
    OPPONENT_INITIATIVE = "OPPONENT_INITIATIVE"


class PokerPosition(str, Enum):
    IN_POSITION = "IN_POSITION"
    OUT_OF_POSITION = "OUT_OF_POSITION"
    ANY = "ANY"


class ClaimContent(ProposerModel):
    """One atomic and independently falsifiable opponent-behavior claim."""

    scope: str = Field(min_length=1)
    claim_key: str = Field(min_length=1)
    statement: str = Field(min_length=1)


class AddMutation(ProposerModel):
    action: Literal["add"]
    mutation_id: str = Field(min_length=1)
    claim: ClaimContent
    evidence_id: str = Field(min_length=1)
    rationale: str = Field(min_length=1)


class ReviseMutation(ProposerModel):
    action: Literal["revise"]
    mutation_id: str = Field(min_length=1)
    target_claim_id: str = Field(min_length=1)
    revision_mode: RevisionMode
    claim: ClaimContent | None = None
    evidence_id: str = Field(min_length=1)
    rationale: str = Field(min_length=1)

    @model_validator(mode="after")
    def validate_revision_shape(self) -> ReviseMutation:
        if self.revision_mode is RevisionMode.REPLACE and self.claim is None:
            raise ValueError("replace requires claim")
        if self.revision_mode is RevisionMode.INVALIDATE and self.claim is not None:
            raise ValueError("invalidate requires claim=null")
        return self


class NoopMutation(ProposerModel):
    action: Literal["noop"]
    mutation_id: str = Field(min_length=1)
    reason: str = Field(min_length=1)


ClaimMutation = Annotated[
    AddMutation | ReviseMutation | NoopMutation,
    Field(discriminator="action"),
]


class ProposerPlan(ProposerModel):
    """One proposer mutation batch for a hand."""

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
    hand_ref: str
    source_turn_id: str
    opponent_name: str
    street: PokerStreet
    trigger: PokerTrigger
    position: PokerPosition
    action: str
    chips_delta: int
    bet_to: int | None
    chips_to_call_before: int
    visible_event: dict[str, Any]
    final_feedback: str | None = None
    derived_claim_ids: list[str] = field(default_factory=list)


@dataclass
class ExperienceRecord:
    hand_ref: str
    instance_id: str
    instance_index: int | None
    opponent_name: str
    proposer_plan: dict[str, Any] | None = None
    trajectory: list[dict[str, Any]] = field(default_factory=list)
    final_feedback: str | None = None


# Compatibility names for code that imported the former poker-prefixed status.
PokerClaimStatus = ClaimStatus

# The provider sees the original three-state enum; the store receives shared statuses.
_PokerDecisionStatus = TypeAliasType(
    "ClaimStatus",
    Annotated[
        Literal[
            ClaimStatus.HYPOTHESIS, ClaimStatus.SUPPORTED, ClaimStatus.CONTRADICTED
        ],
        Field(title="ClaimStatus"),
    ],
)


class ValidatorDecision(SharedValidatorDecision):
    resulting_status: _PokerDecisionStatus


class ValidatorBatch(SharedValidatorBatch):
    decisions: list[ValidatorDecision] = Field(default_factory=list)

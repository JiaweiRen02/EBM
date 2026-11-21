"""Guarded claim and evidence stores shared by both EBM tasks."""

from __future__ import annotations

import copy
from dataclasses import asdict
import re
from typing import Any, Iterable

from . import database_models as db
from . import poker_models as poker
from .models import (
    ClaimRecord,
    ClaimRevision,
    ClaimStatus,
    RevisionMode,
    ValidatorBatch,
    ValidatorDecision,
    ValidatorVerdict,
)

type AddMutation = db.AddMutation | poker.AddMutation
type ReviseMutation = db.ReviseMutation | poker.ReviseMutation
type ClaimContent = db.ClaimContent | poker.ClaimContent
type EvidenceRecord = db.EvidenceRecord | poker.EvidenceRecord
type ProposerPlan = db.ProposerPlan | poker.ProposerPlan


class StoreGuardError(ValueError):
    """Raised when model output attempts an illegal memory mutation."""


class EvidenceStore:
    """Keep cited observations and attach final feedback when the instance ends."""

    def __init__(self) -> None:
        self.records: dict[str, EvidenceRecord] = {}

    def add(self, record: EvidenceRecord) -> None:
        if record.evidence_id in self.records:
            raise StoreGuardError(f"duplicate evidence id: {record.evidence_id}")
        self.records[record.evidence_id] = record

    def get(self, evidence_id: str) -> EvidenceRecord:
        try:
            return self.records[evidence_id]
        except KeyError as exc:
            raise StoreGuardError(f"unknown evidence id: {evidence_id}") from exc

    def complete_instance(self, instance_id: str, final_feedback: str) -> None:
        for record in self.records.values():
            if record.instance_id == instance_id:
                record.final_feedback = final_feedback

    def historical_context(
        self,
        current_instance_id: str,
        *,
        allowed_instance_ids: set[str] | None = None,
    ) -> list[EvidenceRecord]:
        return [
            record
            for record in self.records.values()
            if record.instance_id != current_instance_id
            and record.final_feedback is not None
            and (
                allowed_instance_ids is None
                or record.instance_id in allowed_instance_ids
            )
        ]

    def serialize(self) -> list[dict[str, Any]]:
        return [asdict(record) for record in self.records.values()]


class ClaimStore:
    """Stable-ID claim memory with guarded revision and status transitions."""

    def __init__(self) -> None:
        self.claims: dict[str, ClaimRecord] = {}
        self._claim_counter = 0
        self.guard_rejections: list[dict[str, Any]] = []

    def reset(self) -> None:
        self.claims = {}
        self._claim_counter = 0
        self.guard_rejections = []

    def context(self) -> list[dict[str, Any]]:
        return [self._context_record(claim) for claim in self.claims.values()]

    def solver_context(self) -> list[dict[str, str]]:
        return [
            {
                "claim_id": claim.claim_id,
                "scope": claim.scope,
                "claim_key": claim.claim_key,
                "statement": claim.statement,
                "status": claim.status.value,
            }
            for claim in self.claims.values()
            if claim.status is not ClaimStatus.CONTRADICTED
        ]

    def serialize(self) -> list[dict[str, Any]]:
        return [asdict(claim) for claim in self.claims.values()]

    def validate_plan_targets(self, plan: ProposerPlan) -> None:
        for action in plan.actions:
            if action.action != "revise":
                continue
            if action.target_claim_id not in self.claims:
                raise StoreGuardError(
                    f"unknown revise target: {action.target_claim_id}"
                )
            target = self.claims[action.target_claim_id]
            if (
                target.status is ClaimStatus.CONTRADICTED
                and action.revision_mode is not RevisionMode.REPLACE
            ):
                raise StoreGuardError(
                    "CONTRADICTED claims can only re-enter through replace"
                )

    def mark_stale(self, *, instance_id: str) -> list[str]:
        changed: list[str] = []
        for claim in self.claims.values():
            if claim.status not in {
                ClaimStatus.HYPOTHESIS,
                ClaimStatus.SUPPORTED,
            }:
                continue
            previous_status = claim.status
            claim.status = ClaimStatus.STALE
            claim.last_updated_instance_id = instance_id
            claim.revisions.append(
                ClaimRevision(
                    revision=len(claim.revisions) + 1,
                    action="drift",
                    revision_mode=None,
                    previous_content=_content_dict(claim),
                    proposed_content=_content_dict(claim),
                    previous_status=previous_status,
                    resulting_status=ClaimStatus.STALE,
                    accepted=True,
                    evidence_id=None,
                    rationale="Task reported an environment change.",
                    guard_reason=None,
                    instance_id=instance_id,
                )
            )
            changed.append(claim.claim_id)
        return changed

    def apply_batch(
        self,
        *,
        plan: ProposerPlan,
        validation: ValidatorBatch,
        evidence_store: EvidenceStore,
        instance_id: str,
    ) -> list[str]:
        actions = [action for action in plan.actions if action.action != "noop"]
        expected = {action.mutation_id for action in actions}
        received = {decision.mutation_id for decision in validation.decisions}
        if expected != received or len(validation.decisions) != len(expected):
            raise StoreGuardError(
                "validator decisions must cover every non-noop mutation exactly once"
            )

        decisions = {
            decision.mutation_id: decision for decision in validation.decisions
        }
        claims_before = copy.deepcopy(self.claims)
        evidence_before = copy.deepcopy(evidence_store.records)
        counter_before = self._claim_counter
        rejection_count = len(self.guard_rejections)
        applied: list[str] = []
        try:
            for action in actions:
                decision = decisions[action.mutation_id]
                evidence_id = getattr(action, "evidence_id", None)
                if evidence_id is None:
                    raise StoreGuardError(
                        f"mutation {action.mutation_id} has unresolved evidence"
                    )
                evidence_store.get(evidence_id)
                if action.action == "add":
                    claim_id = self._apply_add(
                        action, decision, evidence_id, instance_id
                    )
                else:
                    assert action.action == "revise"
                    claim_id = self._apply_revise(
                        action, decision, evidence_id, instance_id
                    )
                if claim_id is not None:
                    applied.append(claim_id)
                    evidence = evidence_store.get(evidence_id)
                    if claim_id not in evidence.derived_claim_ids:
                        evidence.derived_claim_ids.append(claim_id)
        except Exception:
            self.claims = claims_before
            evidence_store.records = evidence_before
            self._claim_counter = counter_before
            del self.guard_rejections[rejection_count:]
            raise
        return applied

    def _apply_add(
        self,
        action: AddMutation,
        decision: ValidatorDecision,
        evidence_id: str,
        instance_id: str,
    ) -> str | None:
        if decision.target_claim_id is not None:
            return self._reject(action, "add decision must have target_claim_id=null")
        duplicate = self._exact_duplicate(action.claim)
        if duplicate is not None:
            return self._reject(
                action, f"claim duplicates existing claim {duplicate.claim_id}"
            )
        if decision.duplicate_of_claim_id is not None:
            if decision.duplicate_of_claim_id not in self.claims:
                return self._reject(action, "validator cited unknown duplicate claim")
            return self._reject(
                action,
                f"semantic duplicate of {decision.duplicate_of_claim_id}",
            )
        status, reason = _new_status(decision)
        if reason is not None:
            return self._reject(action, reason)
        if not decision.apply_revision:
            return self._reject(action, "validator declined to apply add")

        self._claim_counter += 1
        claim_id = f"c{self._claim_counter:04d}"
        claim = ClaimRecord(
            claim_id=claim_id,
            scope=action.claim.scope.strip(),
            claim_key=action.claim.claim_key.strip(),
            statement=action.claim.statement.strip(),
            status=status,
            first_seen_instance_id=instance_id,
            last_updated_instance_id=instance_id,
            evidence_ids=[evidence_id],
        )
        claim.revisions.append(
            ClaimRevision(
                revision=1,
                action="add",
                revision_mode=None,
                previous_content=None,
                proposed_content=action.claim.model_dump(),
                previous_status=None,
                resulting_status=status,
                accepted=True,
                evidence_id=evidence_id,
                rationale=decision.rationale,
                guard_reason=None,
                instance_id=instance_id,
            )
        )
        self.claims[claim_id] = claim
        self._apply_conflicts(claim, decision, evidence_id, instance_id)
        return claim_id

    def _apply_revise(
        self,
        action: ReviseMutation,
        decision: ValidatorDecision,
        evidence_id: str,
        instance_id: str,
    ) -> str | None:
        claim = self.claims.get(action.target_claim_id)
        if claim is None:
            return self._reject(action, "unknown revise target")
        if decision.target_claim_id != claim.claim_id:
            return self._reject(action, "validator target does not match mutation")
        if decision.duplicate_of_claim_id is not None:
            if decision.duplicate_of_claim_id not in self.claims:
                return self._reject(action, "validator cited unknown duplicate claim")
            return self._reject(
                action,
                f"revision duplicates {decision.duplicate_of_claim_id}",
            )

        if action.revision_mode is RevisionMode.INVALIDATE:
            if (
                decision.verdict is not ValidatorVerdict.REFUTE
                or decision.resulting_status is not ClaimStatus.CONTRADICTED
                or not decision.apply_revision
            ):
                return self._record_failed_revision(
                    claim,
                    action,
                    decision,
                    evidence_id,
                    instance_id,
                    "invalidate requires an applied refute/CONTRADICTED decision",
                )
            return self._install_revision(
                claim,
                action,
                decision,
                evidence_id,
                instance_id,
                content=None,
                status=ClaimStatus.CONTRADICTED,
            )

        if action.revision_mode is RevisionMode.REVALIDATE:
            if action.claim is not None and not _same_content(action.claim, claim):
                return self._record_failed_revision(
                    claim,
                    action,
                    decision,
                    evidence_id,
                    instance_id,
                    "revalidate may not change claim content",
                )
            status, reason = _revalidated_status(claim.status, decision)
            if reason is not None or not decision.apply_revision:
                return self._record_failed_revision(
                    claim,
                    action,
                    decision,
                    evidence_id,
                    instance_id,
                    reason or "validator declined to apply revalidation",
                )
            return self._install_revision(
                claim,
                action,
                decision,
                evidence_id,
                instance_id,
                content=None,
                status=status,
            )

        assert action.revision_mode is RevisionMode.REPLACE
        assert action.claim is not None
        if not decision.apply_revision:
            return self._record_failed_revision(
                claim,
                action,
                decision,
                evidence_id,
                instance_id,
                "validator declined to apply replacement",
            )
        if decision.verdict is ValidatorVerdict.REFUTE:
            return self._record_failed_revision(
                claim,
                action,
                decision,
                evidence_id,
                instance_id,
                "refuted replacement cannot become the current revision",
            )
        expected = (
            ClaimStatus.SUPPORTED
            if decision.verdict is ValidatorVerdict.SUPPORT
            else ClaimStatus.HYPOTHESIS
        )
        if decision.resulting_status is not expected:
            return self._record_failed_revision(
                claim,
                action,
                decision,
                evidence_id,
                instance_id,
                f"replacement verdict requires {expected.value}",
            )
        return self._install_revision(
            claim,
            action,
            decision,
            evidence_id,
            instance_id,
            content=action.claim,
            status=expected,
        )

    def _install_revision(
        self,
        claim: ClaimRecord,
        action: ReviseMutation,
        decision: ValidatorDecision,
        evidence_id: str,
        instance_id: str,
        *,
        content: ClaimContent | None,
        status: ClaimStatus,
    ) -> str:
        previous_content = _content_dict(claim)
        previous_status = claim.status
        if content is not None:
            claim.scope = content.scope.strip()
            claim.claim_key = content.claim_key.strip()
            claim.statement = content.statement.strip()
        claim.status = status
        claim.last_updated_instance_id = instance_id
        claim.evidence_ids = _dedupe([*claim.evidence_ids, evidence_id])
        claim.revisions.append(
            ClaimRevision(
                revision=len(claim.revisions) + 1,
                action="revise",
                revision_mode=action.revision_mode.value,
                previous_content=previous_content,
                proposed_content=_content_dict(claim),
                previous_status=previous_status,
                resulting_status=status,
                accepted=True,
                evidence_id=evidence_id,
                rationale=decision.rationale,
                guard_reason=None,
                instance_id=instance_id,
            )
        )
        self._apply_conflicts(claim, decision, evidence_id, instance_id)
        return claim.claim_id

    def _record_failed_revision(
        self,
        claim: ClaimRecord,
        action: ReviseMutation,
        decision: ValidatorDecision,
        evidence_id: str,
        instance_id: str,
        reason: str,
    ) -> None:
        claim.revisions.append(
            ClaimRevision(
                revision=len(claim.revisions) + 1,
                action="revise",
                revision_mode=action.revision_mode.value,
                previous_content=_content_dict(claim),
                proposed_content=action.claim.model_dump()
                if action.claim is not None
                else None,
                previous_status=claim.status,
                resulting_status=decision.resulting_status,
                accepted=False,
                evidence_id=evidence_id,
                rationale=decision.rationale,
                guard_reason=reason,
                instance_id=instance_id,
            )
        )
        self._reject(action, reason)
        return None

    def _apply_conflicts(
        self,
        claim: ClaimRecord,
        decision: ValidatorDecision,
        evidence_id: str,
        instance_id: str,
    ) -> None:
        conflict_ids = _dedupe(decision.conflicting_claim_ids)
        if not conflict_ids:
            return
        if (
            decision.verdict is not ValidatorVerdict.SUPPORT
            or claim.status is not ClaimStatus.SUPPORTED
        ):
            raise StoreGuardError(
                "conflicts require a supported mutation with direct refutation"
            )
        for conflict_id in conflict_ids:
            other = self.claims.get(conflict_id)
            if other is None or other is claim:
                raise StoreGuardError(f"invalid conflicting claim id: {conflict_id}")
            if conflict_id not in claim.conflicting_claim_ids:
                claim.conflicting_claim_ids.append(conflict_id)
            if claim.claim_id not in other.conflicting_claim_ids:
                other.conflicting_claim_ids.append(claim.claim_id)
            if other.status is ClaimStatus.CONTRADICTED:
                continue
            previous_status = other.status
            other.status = ClaimStatus.CONTRADICTED
            other.last_updated_instance_id = instance_id
            other.evidence_ids = _dedupe([*other.evidence_ids, evidence_id])
            other.revisions.append(
                ClaimRevision(
                    revision=len(other.revisions) + 1,
                    action="conflict",
                    revision_mode="invalidate",
                    previous_content=_content_dict(other),
                    proposed_content=_content_dict(other),
                    previous_status=previous_status,
                    resulting_status=ClaimStatus.CONTRADICTED,
                    accepted=True,
                    evidence_id=evidence_id,
                    rationale=(
                        f"Directly refuted by evidence supporting {claim.claim_id}: "
                        f"{decision.rationale}"
                    ),
                    guard_reason=None,
                    instance_id=instance_id,
                )
            )

    def _exact_duplicate(self, content: ClaimContent) -> ClaimRecord | None:
        for claim in self.claims.values():
            if (
                _normalize(claim.scope) == _normalize(content.scope)
                and _normalize_key(claim.claim_key) == _normalize_key(content.claim_key)
                and _normalize(claim.statement) == _normalize(content.statement)
            ):
                return claim
        return None

    def _reject(self, action: Any, reason: str) -> None:
        self.guard_rejections.append(
            {"mutation_id": action.mutation_id, "reason": reason}
        )
        return None

    @staticmethod
    def _context_record(claim: ClaimRecord) -> dict[str, Any]:
        return {
            "claim_id": claim.claim_id,
            "scope": claim.scope,
            "claim_key": claim.claim_key,
            "statement": claim.statement,
            "status": claim.status.value,
            "evidence_ids": list(claim.evidence_ids),
            "conflicting_claim_ids": list(claim.conflicting_claim_ids),
        }


def _new_status(decision: ValidatorDecision) -> tuple[ClaimStatus, str | None]:
    expected = {
        ValidatorVerdict.SUPPORT: ClaimStatus.SUPPORTED,
        ValidatorVerdict.REFUTE: ClaimStatus.CONTRADICTED,
        ValidatorVerdict.INCONCLUSIVE: ClaimStatus.HYPOTHESIS,
    }[decision.verdict]
    if decision.resulting_status is not expected:
        return expected, f"{decision.verdict.value} requires {expected.value}"
    return expected, None


def _revalidated_status(
    current: ClaimStatus,
    decision: ValidatorDecision,
) -> tuple[ClaimStatus, str | None]:
    if decision.verdict is ValidatorVerdict.SUPPORT:
        expected = ClaimStatus.SUPPORTED
    elif decision.verdict is ValidatorVerdict.REFUTE:
        expected = ClaimStatus.CONTRADICTED
    else:
        expected = ClaimStatus.STALE if current is ClaimStatus.STALE else current
    if decision.resulting_status is not expected:
        return expected, f"revalidation verdict requires {expected.value}"
    return expected, None


def _content_dict(claim: ClaimRecord) -> dict[str, str]:
    return {
        "scope": claim.scope,
        "claim_key": claim.claim_key,
        "statement": claim.statement,
    }


def _same_content(content: ClaimContent, claim: ClaimRecord) -> bool:
    return (
        _normalize(content.scope) == _normalize(claim.scope)
        and _normalize_key(content.claim_key) == _normalize_key(claim.claim_key)
        and _normalize(content.statement) == _normalize(claim.statement)
    )


def _normalize(value: str) -> str:
    return re.sub(r"\s+", " ", value.strip().lower())


def _normalize_key(value: str) -> str:
    return re.sub(r"\s+", "", value.strip().lower())


def _dedupe(values: Iterable[str]) -> list[str]:
    return list(dict.fromkeys(values))

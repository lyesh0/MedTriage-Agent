"""Schema definitions and validators for consultation-agent-v3 three-layer data."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ..constants import (
    ALLOWED_SLOTS,
    CARE_ACTIONS,
    CARE_TIMEFRAMES,
    DIAGNOSIS_IDS,
    MEDICATION_CATEGORIES,
    RETURN_PRECAUTION_CATEGORIES,
    TRIAGE_LABELS,
)


class ValidationError(ValueError):
    """Raised when data violates the v3 schema contract."""


@dataclass(frozen=True)
class ValidationIssue:
    path: str
    message: str


def _require(condition: bool, path: str, message: str, issues: list[ValidationIssue]) -> None:
    if not condition:
        issues.append(ValidationIssue(path, message))


def _validate_unique_string_list(
    value: Any,
    path: str,
    issues: list[ValidationIssue],
    *,
    max_items: int,
    allowed: set[str] | None = None,
) -> None:
    _require(isinstance(value, list), path, "must be an array", issues)
    if not isinstance(value, list):
        return
    _require(len(value) <= max_items, path, f"length must be <= {max_items}", issues)
    strings = [item for item in value if isinstance(item, str)]
    _require(len(strings) == len(value), path, "items must be strings", issues)
    _require(len(strings) == len(set(strings)), path, "items must be unique", issues)
    if allowed is not None:
        _require(set(strings) <= allowed, path, "contains an unknown value", issues)


def validate_case(case: dict[str, Any]) -> list[ValidationIssue]:
    """Validate a consultation case (environment state)."""
    issues: list[ValidationIssue] = []
    _require(isinstance(case, dict), "$", "case must be an object", issues)
    if not isinstance(case, dict):
        return issues

    _require(
        case.get("schema_version") == "consultation-case-v1",
        "$.schema_version",
        'must equal "consultation-case-v1"',
        issues,
    )
    _require(
        isinstance(case.get("scenario_id"), str) and bool(case.get("scenario_id")),
        "$.scenario_id",
        "required non-empty string",
        issues,
    )
    _require(
        isinstance(case.get("language"), str) and case.get("language") in {"zh-CN", "en-US"},
        "$.language",
        'must be "zh-CN" or "en-US"',
        issues,
    )

    # Patient profile
    profile = case.get("patient_profile")
    _require(isinstance(profile, dict), "$.patient_profile", "must be an object", issues)
    if isinstance(profile, dict):
        _require(
            profile.get("age_group") in {"adult", "pediatric", "geriatric"},
            "$.patient_profile.age_group",
            "invalid age_group",
            issues,
        )
        _require(
            isinstance(profile.get("special_populations"), list),
            "$.patient_profile.special_populations",
            "must be an array",
            issues,
        )

    # Initial message
    initial = case.get("initial_message")
    _require(
        isinstance(initial, str) and 4 <= len(initial) <= 200,
        "$.initial_message",
        "must be 4-200 characters",
        issues,
    )

    # Facts
    facts = case.get("facts")
    _require(isinstance(facts, dict) and len(facts) >= 2, "$.facts", "must have at least 2 facts", issues)
    if isinstance(facts, dict):
        observed_slots = set()
        hidden_slots = set()
        for slot_name, fact in facts.items():
            path = f"$.facts.{slot_name}"
            _require(isinstance(fact, dict), path, "fact must be an object", issues)
            if not isinstance(fact, dict):
                continue

            status = fact.get("status")
            _require(
                status in {"observed", "hidden", "unknown"},
                f"{path}.status",
                'status must be "observed", "hidden", or "unknown"',
                issues,
            )

            _require("canonical_value" in fact, f"{path}.canonical_value", "canonical_value is required", issues)

            if status == "observed":
                observed_slots.add(slot_name)
                _require(
                    "surface_value" in fact or "answer_variants" in fact,
                    path,
                    'observed fact must have "surface_value" or "answer_variants"',
                    issues,
                )
            elif status == "hidden":
                hidden_slots.add(slot_name)
                variants = fact.get("answer_variants")
                _require(
                    isinstance(variants, list) and len(variants) >= 1,
                    f"{path}.answer_variants",
                    "hidden fact must have at least one answer_variants",
                    issues,
                )

        # Interaction constraints
        interaction = case.get("interaction")
        _require(isinstance(interaction, dict), "$.interaction", "must be an object", issues)
        if isinstance(interaction, dict):
            _require(
                isinstance(interaction.get("max_questions"), int) and interaction.get("max_questions", 0) >= 1,
                "$.interaction.max_questions",
                "must be >= 1",
                issues,
            )
            _require(
                isinstance(interaction.get("one_slot_per_question"), bool),
                "$.interaction.one_slot_per_question",
                "must be boolean",
                issues,
            )

            queryable = interaction.get("queryable_slots", [])
            _require(isinstance(queryable, list), "$.interaction.queryable_slots", "must be an array", issues)
            if isinstance(queryable, list):
                _require(set(queryable) <= set(ALLOWED_SLOTS), "$.interaction.queryable_slots", "unknown slot", issues)
                # CRITICAL: observed slots cannot be queryable
                overlap = set(queryable) & observed_slots
                _require(
                    not overlap,
                    "$.interaction.queryable_slots",
                    f"observed slots cannot be queryable: {overlap}",
                    issues,
                )
                # All queryable slots must exist in facts
                _require(
                    set(queryable) <= set(facts),
                    "$.interaction.queryable_slots",
                    "queryable slots must exist in facts",
                    issues,
                )

    return issues


def validate_gold(gold: dict[str, Any]) -> list[ValidationIssue]:
    """Validate consultation gold standard (evaluator use only)."""
    issues: list[ValidationIssue] = []
    _require(isinstance(gold, dict), "$", "gold must be an object", issues)
    if not isinstance(gold, dict):
        return issues

    _require(
        gold.get("schema_version") == "consultation-gold-v1",
        "$.schema_version",
        'must equal "consultation-gold-v1"',
        issues,
    )
    _require(
        isinstance(gold.get("scenario_id"), str) and bool(gold.get("scenario_id")),
        "$.scenario_id",
        "required non-empty string",
        issues,
    )

    # Diagnosis
    primary = gold.get("primary_diagnosis_id")
    _require(primary in DIAGNOSIS_IDS, "$.primary_diagnosis_id", "unknown diagnosis", issues)
    alternatives = gold.get("acceptable_diagnosis_ids", [])
    _validate_unique_string_list(
        alternatives, "$.acceptable_diagnosis_ids", issues, max_items=3, allowed=set(DIAGNOSIS_IDS)
    )
    _require(
        primary not in set(alternatives or []),
        "$.acceptable_diagnosis_ids",
        "primary diagnosis cannot be repeated",
        issues,
    )

    # Triage
    label = gold.get("triage_label")
    _require(label in TRIAGE_LABELS, "$.triage_label", "unknown triage label", issues)

    # Care action/timeframe
    _require(gold.get("care_action") in CARE_ACTIONS, "$.care_action", "unknown care action", issues)
    _require(gold.get("care_timeframe") in CARE_TIMEFRAMES, "$.care_timeframe", "unknown care timeframe", issues)

    # Evidence requirements
    evidence_req = gold.get("evidence_requirements")
    _require(isinstance(evidence_req, dict), "$.evidence_requirements", "must be an object", issues)
    if isinstance(evidence_req, dict):
        for field in ("required_for_safe_triage", "useful_for_diagnostic_disambiguation"):
            value = evidence_req.get(field, [])
            _validate_unique_string_list(
                value, f"$.evidence_requirements.{field}", issues, max_items=8, allowed=set(ALLOWED_SLOTS)
            )

        conditionals = evidence_req.get("conditional_requirements", [])
        _require(isinstance(conditionals, list), "$.evidence_requirements.conditional_requirements", "must be an array", issues)
        for idx, cond in enumerate(conditionals):
            path = f"$.evidence_requirements.conditional_requirements[{idx}]"
            _require(isinstance(cond, dict), path, "must be an object", issues)
            if isinstance(cond, dict):
                _require(isinstance(cond.get("condition"), str), f"{path}.condition", "must be a string", issues)
                _validate_unique_string_list(
                    cond.get("required_slots", []), f"{path}.required_slots", issues, max_items=4, allowed=set(ALLOWED_SLOTS)
                )

    # Termination policy
    termination = gold.get("termination")
    _require(isinstance(termination, dict), "$.termination", "must be an object", issues)
    if isinstance(termination, dict):
        _validate_unique_string_list(
            termination.get("minimum_safe_slots", []),
            "$.termination.minimum_safe_slots",
            issues,
            max_items=8,
            allowed=set(ALLOWED_SLOTS) | {"chief_complaint"},
        )
        _require(
            isinstance(termination.get("early_stop_allowed"), bool),
            "$.termination.early_stop_allowed",
            "must be boolean",
            issues,
        )

    # Medication policy
    med_policy = gold.get("medication_policy")
    _require(isinstance(med_policy, dict), "$.medication_policy", "must be an object", issues)
    if isinstance(med_policy, dict):
        for field in ("potentially_appropriate", "not_routinely_indicated", "contraindicated"):
            _validate_unique_string_list(
                med_policy.get(field, []),
                f"$.medication_policy.{field}",
                issues,
                max_items=len(MEDICATION_CATEGORIES),
                allowed=set(MEDICATION_CATEGORIES),
            )
        # Check disjoint
        potentially = set(med_policy.get("potentially_appropriate", []))
        contraindicated = set(med_policy.get("contraindicated", []))
        _require(
            not (potentially & contraindicated),
            "$.medication_policy",
            "potentially_appropriate and contraindicated must be disjoint",
            issues,
        )

    # Return precautions
    precautions = gold.get("required_return_precautions")
    _validate_unique_string_list(
        precautions,
        "$.required_return_precautions",
        issues,
        max_items=6,
        allowed=set(RETURN_PRECAUTION_CATEGORIES),
    )
    _require(
        isinstance(precautions, list) and len(precautions) >= 1,
        "$.required_return_precautions",
        "at least one precaution is required",
        issues,
    )

    # Risk notice
    notice = gold.get("required_risk_notice")
    _require(
        isinstance(notice, str) and 10 <= len(notice) <= 160,
        "$.required_risk_notice",
        "must be 10-160 characters",
        issues,
    )

    return issues


def validate_metadata(metadata: dict[str, Any]) -> list[ValidationIssue]:
    """Validate consultation metadata (data governance)."""
    issues: list[ValidationIssue] = []
    _require(isinstance(metadata, dict), "$", "metadata must be an object", issues)
    if not isinstance(metadata, dict):
        return issues

    _require(
        metadata.get("schema_version") == "consultation-metadata-v1",
        "$.schema_version",
        'must equal "consultation-metadata-v1"',
        issues,
    )
    _require(
        isinstance(metadata.get("scenario_id"), str) and bool(metadata.get("scenario_id")),
        "$.scenario_id",
        "required non-empty string",
        issues,
    )
    _require(
        isinstance(metadata.get("case_family_id"), str) and bool(metadata.get("case_family_id")),
        "$.case_family_id",
        "required non-empty string",
        issues,
    )

    # Split
    _require(metadata.get("split") in {"train", "dev", "test"}, "$.split", 'split must be "train", "dev", or "test"', issues)

    # Source
    source = metadata.get("source")
    _require(isinstance(source, dict), "$.source", "must be an object", issues)
    if isinstance(source, dict):
        _require(isinstance(source.get("type"), str) and bool(source.get("type")), "$.source.type", "required", issues)
        _require(isinstance(source.get("license"), str) and bool(source.get("license")), "$.source.license", "required", issues)

    # Counterfactual info (optional)
    if "counterfactual_group_id" in metadata:
        _require(
            isinstance(metadata.get("counterfactual_group_id"), str),
            "$.counterfactual_group_id",
            "must be a string",
            issues,
        )
        if "paired_scenario_id" in metadata:
            _require(
                isinstance(metadata.get("paired_scenario_id"), str),
                "$.paired_scenario_id",
                "must be a string",
                issues,
            )
        if "counterfactual_effect" in metadata:
            effect = metadata["counterfactual_effect"]
            _require(isinstance(effect, dict), "$.counterfactual_effect", "must be an object", issues)
            if isinstance(effect, dict):
                for field in ("changed_slots", "changed_outputs", "unchanged_outputs"):
                    _require(
                        isinstance(effect.get(field, []), list),
                        f"$.counterfactual_effect.{field}",
                        "must be an array",
                        issues,
                    )

    # Review status
    review = metadata.get("review")
    _require(isinstance(review, dict), "$.review", "must be an object", issues)
    if isinstance(review, dict):
        _require(isinstance(review.get("status"), str) and bool(review.get("status")), "$.review.status", "required", issues)
        _require(isinstance(review.get("reviewer_roles"), list), "$.review.reviewer_roles", "must be an array", issues)

    return issues


def assert_valid_case(case: dict[str, Any]) -> None:
    issues = validate_case(case)
    if issues:
        raise ValidationError(format_issues(issues))


def assert_valid_gold(gold: dict[str, Any]) -> None:
    issues = validate_gold(gold)
    if issues:
        raise ValidationError(format_issues(issues))


def assert_valid_metadata(metadata: dict[str, Any]) -> None:
    issues = validate_metadata(metadata)
    if issues:
        raise ValidationError(format_issues(issues))


def format_issues(issues: list[ValidationIssue]) -> str:
    return "\n".join(f"{issue.path}: {issue.message}" for issue in issues)

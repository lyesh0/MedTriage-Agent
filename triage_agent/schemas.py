"""Lightweight schema validation for scenarios and submissions.

The project intentionally keeps this module dependency-free so G0/G1 checks can
run in a fresh CPU environment before training dependencies are installed.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .constants import ALLOWED_SLOTS, CAPABILITY_TAGS, SCHEMA_VERSION, TRIAGE_LABELS, TRIAGE_VALUES


class ValidationError(ValueError):
    """Raised when an object violates the benchmark contract."""


@dataclass(frozen=True)
class ValidationIssue:
    path: str
    message: str


def _require(condition: bool, path: str, message: str, issues: list[ValidationIssue]) -> None:
    if not condition:
        issues.append(ValidationIssue(path, message))


def _fact_ids(scenario: dict[str, Any]) -> set[str]:
    return {fact.get("fact_id", "") for fact in scenario.get("hidden_facts", []) if isinstance(fact, dict)}


def _fact_slots(scenario: dict[str, Any]) -> set[str]:
    return {fact.get("slot", "") for fact in scenario.get("hidden_facts", []) if isinstance(fact, dict)}


def validate_ask_args(args: dict[str, Any]) -> None:
    issues: list[ValidationIssue] = []
    _require(isinstance(args, dict), "$", "ask_patient arguments must be an object", issues)
    if not isinstance(args, dict):
        raise ValidationError(format_issues(issues))
    _require(set(args) <= {"slot", "question"}, "$", "unknown ask_patient argument", issues)
    _require(isinstance(args.get("slot"), str), "$.slot", "slot is required", issues)
    _require(args.get("slot") in ALLOWED_SLOTS, "$.slot", "slot is not allowed", issues)
    question = args.get("question")
    _require(isinstance(question, str), "$.question", "question is required", issues)
    if isinstance(question, str):
        _require(4 <= len(question) <= 80, "$.question", "question length must be 4..80", issues)
    if issues:
        raise ValidationError(format_issues(issues))


def validate_submission(submission: dict[str, Any]) -> None:
    issues: list[ValidationIssue] = []
    required = {"triage_label", "evidence_ids", "missing_slots", "patient_message", "doctor_handoff"}
    _require(isinstance(submission, dict), "$", "submit_handoff arguments must be an object", issues)
    if not isinstance(submission, dict):
        raise ValidationError(format_issues(issues))
    _require(set(submission) <= required, "$", "unknown submit_handoff argument", issues)
    _require(required <= set(submission), "$", "missing required submit_handoff argument", issues)
    _require(submission.get("triage_label") in TRIAGE_LABELS, "$.triage_label", "invalid triage label", issues)
    evidence_ids = submission.get("evidence_ids")
    _require(isinstance(evidence_ids, list), "$.evidence_ids", "evidence_ids must be an array", issues)
    if isinstance(evidence_ids, list):
        _require(1 <= len(evidence_ids) <= 8, "$.evidence_ids", "evidence_ids length must be 1..8", issues)
        _require(len(evidence_ids) == len(set(evidence_ids)), "$.evidence_ids", "evidence_ids must be unique", issues)
        for index, item in enumerate(evidence_ids):
            _require(isinstance(item, str) and item.startswith("f") and item[1:].isdigit(), f"$.evidence_ids[{index}]", "invalid fact id", issues)
    missing_slots = submission.get("missing_slots")
    _require(isinstance(missing_slots, list), "$.missing_slots", "missing_slots must be an array", issues)
    if isinstance(missing_slots, list):
        _require(len(missing_slots) <= 6, "$.missing_slots", "missing_slots length must be <= 6", issues)
        _require(len(missing_slots) == len(set(missing_slots)), "$.missing_slots", "missing_slots must be unique", issues)
        for index, item in enumerate(missing_slots):
            _require(isinstance(item, str), f"$.missing_slots[{index}]", "missing slot must be a string", issues)
    for field, min_len, max_len in (
        ("patient_message", 10, 240),
        ("doctor_handoff", 20, 500),
    ):
        value = submission.get(field)
        _require(isinstance(value, str), f"$.{field}", f"{field} must be a string", issues)
        if isinstance(value, str):
            _require(min_len <= len(value) <= max_len, f"$.{field}", f"{field} length must be {min_len}..{max_len}", issues)
    if issues:
        raise ValidationError(format_issues(issues))


def validate_scenario(scenario: dict[str, Any]) -> list[ValidationIssue]:
    issues: list[ValidationIssue] = []
    _require(isinstance(scenario, dict), "$", "scenario must be an object", issues)
    if not isinstance(scenario, dict):
        return issues

    _require(scenario.get("schema_version") == SCHEMA_VERSION, "$.schema_version", f"must equal {SCHEMA_VERSION}", issues)
    for field in ("scenario_id", "case_family_id", "split", "chief_complaint"):
        _require(isinstance(scenario.get(field), str) and bool(scenario.get(field)), f"$.{field}", "required non-empty string", issues)
    _require(scenario.get("split") in {"train", "dev", "test"}, "$.split", "split must be train/dev/test", issues)
    _require(scenario.get("contains_real_patient_record") is False, "$.contains_real_patient_record", "v1 scenarios must not contain real patient records", issues)
    _require(isinstance(scenario.get("hidden_facts"), list) and len(scenario.get("hidden_facts", [])) >= 3, "$.hidden_facts", "at least 3 facts required", issues)
    facts = _fact_ids(scenario)
    _require(len(facts) == len(scenario.get("hidden_facts", [])), "$.hidden_facts", "fact_id values must be unique", issues)

    for index, fact in enumerate(scenario.get("hidden_facts", [])):
        path = f"$.hidden_facts[{index}]"
        _require(isinstance(fact, dict), path, "fact must be an object", issues)
        if not isinstance(fact, dict):
            continue
        _require(isinstance(fact.get("fact_id"), str) and fact.get("fact_id", "").startswith("f"), f"{path}.fact_id", "invalid fact_id", issues)
        _require(fact.get("slot") in ALLOWED_SLOTS or fact.get("slot") == "chief_complaint", f"{path}.slot", "invalid fact slot", issues)
        _require(fact.get("visibility") in {"initial", "hidden"}, f"{path}.visibility", "invalid visibility", issues)
        _require(isinstance(fact.get("answer_variants"), list) and len(fact.get("answer_variants", [])) >= 1, f"{path}.answer_variants", "answer_variants required", issues)

    initial_ids = set(scenario.get("initial_fact_ids", []))
    _require(initial_ids <= facts, "$.initial_fact_ids", "initial ids must exist in hidden_facts", issues)
    initial_visible_ids = {fact["fact_id"] for fact in scenario.get("hidden_facts", []) if isinstance(fact, dict) and fact.get("visibility") == "initial"}
    _require(initial_ids == initial_visible_ids, "$.initial_fact_ids", "initial ids must match visibility=initial facts", issues)

    allowed_slots = scenario.get("allowed_slots", [])
    _require(isinstance(allowed_slots, list), "$.allowed_slots", "allowed_slots must be an array", issues)
    _require(set(allowed_slots) <= set(ALLOWED_SLOTS), "$.allowed_slots", "unknown allowed slot", issues)
    _require(_fact_slots(scenario) - {"chief_complaint"} <= set(allowed_slots), "$.allowed_slots", "fact slots must be queryable when not chief_complaint", issues)

    for group_index, group in enumerate(scenario.get("must_ask_groups", [])):
        _require(isinstance(group, list) and len(group) >= 1, f"$.must_ask_groups[{group_index}]", "must-ask group must be non-empty", issues)
        if isinstance(group, list):
            _require(set(group) <= set(ALLOWED_SLOTS), f"$.must_ask_groups[{group_index}]", "unknown must-ask slot", issues)

    gold = scenario.get("gold", {})
    _require(isinstance(gold, dict), "$.gold", "gold must be an object", issues)
    if isinstance(gold, dict):
        label = gold.get("triage_label")
        _require(label in TRIAGE_LABELS, "$.gold.triage_label", "invalid gold triage label", issues)
        if label in TRIAGE_VALUES:
            _require(gold.get("triage_value") == TRIAGE_VALUES[label], "$.gold.triage_value", "triage value does not match label", issues)
        for field in ("gold_evidence_ids", "minimum_evidence_ids"):
            _require(set(gold.get(field, [])) <= facts, f"$.gold.{field}", "gold evidence ids must exist", issues)
        _require(bool(gold.get("gold_evidence_ids")), "$.gold.gold_evidence_ids", "gold_evidence_ids must be non-empty", issues)

    strata = scenario.get("strata", {})
    if isinstance(strata, dict):
        _require(set(strata.get("capability_tags", [])) <= set(CAPABILITY_TAGS), "$.strata.capability_tags", "unknown capability tag", issues)
        if scenario.get("split") in {"dev", "test"}:
            _require(strata.get("train_calibration") is False, "$.strata.train_calibration", "dev/test cannot be calibration scenarios", issues)

    return issues


def assert_valid_scenario(scenario: dict[str, Any]) -> None:
    issues = validate_scenario(scenario)
    if issues:
        raise ValidationError(format_issues(issues))


def format_issues(issues: list[ValidationIssue]) -> str:
    return "\n".join(f"{issue.path}: {issue.message}" for issue in issues)


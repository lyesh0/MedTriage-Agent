"""Dependency-free validation for consultation scenarios and submissions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .constants import (
    ALLOWED_SLOTS,
    CAPABILITY_TAGS,
    CARE_ACTIONS,
    CARE_ACTION_BY_TRIAGE,
    CARE_TIMEFRAMES,
    CARE_TIMEFRAME_BY_TRIAGE,
    DECISION_SCHEMA_VERSION,
    DECISION_TABLE_VERSION,
    DIAGNOSIS_IDS,
    DIAGNOSIS_NAMES,
    DIAGNOSIS_TAXONOMY_VERSION,
    MEDICATION_CATEGORIES,
    RETURN_PRECAUTION_CATEGORIES,
    SCHEMA_VERSION,
    TRIAGE_LABELS,
    TRIAGE_VALUES,
)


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


def validate_ask_args(args: dict[str, Any]) -> None:
    issues: list[ValidationIssue] = []
    _require(isinstance(args, dict), "$", "ask_patient arguments must be an object", issues)
    if not isinstance(args, dict):
        raise ValidationError(format_issues(issues))
    _require(set(args) <= {"slot", "question"}, "$", "unknown ask_patient argument", issues)
    _require(args.get("slot") in ALLOWED_SLOTS, "$.slot", "slot is not allowed", issues)
    question = args.get("question")
    _require(isinstance(question, str), "$.question", "question is required", issues)
    if isinstance(question, str):
        _require(4 <= len(question) <= 80, "$.question", "question length must be 4..80", issues)
    if issues:
        raise ValidationError(format_issues(issues))


def validate_submission(submission: dict[str, Any]) -> None:
    issues: list[ValidationIssue] = []
    required = {
        "triage_label",
        "diagnosis_id",
        "diagnosis_name",
        "diagnosis_confidence",
        "evidence_ids",
        "care_action",
        "care_timeframe",
        "medication_categories",
        "self_care_steps",
        "return_precautions",
        "missing_slots",
        "risk_notice",
        "patient_message",
    }
    optional = {"clinician_handoff"}
    _require(isinstance(submission, dict), "$", "submit_consultation arguments must be an object", issues)
    if not isinstance(submission, dict):
        raise ValidationError(format_issues(issues))
    _require(set(submission) <= required | optional, "$", "unknown submit_consultation argument", issues)
    _require(required <= set(submission), "$", "missing required submit_consultation argument", issues)

    label = submission.get("triage_label")
    _require(label in TRIAGE_LABELS, "$.triage_label", "invalid triage label", issues)
    diagnosis_id = submission.get("diagnosis_id")
    _require(diagnosis_id in DIAGNOSIS_IDS, "$.diagnosis_id", "unknown diagnosis id", issues)
    if diagnosis_id in DIAGNOSIS_NAMES:
        _require(
            submission.get("diagnosis_name") == DIAGNOSIS_NAMES[diagnosis_id],
            "$.diagnosis_name",
            "diagnosis name does not match diagnosis_id",
            issues,
        )
    _require(submission.get("diagnosis_confidence") in {"low", "medium", "high"}, "$.diagnosis_confidence", "invalid confidence", issues)

    evidence_ids = submission.get("evidence_ids")
    _validate_unique_string_list(evidence_ids, "$.evidence_ids", issues, max_items=8)
    if isinstance(evidence_ids, list):
        _require(bool(evidence_ids), "$.evidence_ids", "at least one evidence id is required", issues)
        for index, item in enumerate(evidence_ids):
            _require(
                isinstance(item, str) and item.startswith("f") and item[1:].isdigit(),
                f"$.evidence_ids[{index}]",
                "invalid fact id",
                issues,
            )

    action = submission.get("care_action")
    _require(action in CARE_ACTIONS, "$.care_action", "invalid care action", issues)
    if label in CARE_ACTION_BY_TRIAGE:
        _require(action == CARE_ACTION_BY_TRIAGE[label], "$.care_action", "care action does not match triage label", issues)
        _require(submission.get("care_timeframe") == CARE_TIMEFRAME_BY_TRIAGE[label], "$.care_timeframe", "care timeframe does not match triage label", issues)
    _require(submission.get("care_timeframe") in CARE_TIMEFRAMES, "$.care_timeframe", "invalid care timeframe", issues)

    medications = submission.get("medication_categories")
    _validate_unique_string_list(
        medications,
        "$.medication_categories",
        issues,
        max_items=3,
        allowed=set(MEDICATION_CATEGORIES),
    )
    if label in {"urgent_review", "emergency_referral"} and isinstance(medications, list):
        _require(not medications, "$.medication_categories", "high-risk submissions cannot recommend medication", issues)

    _validate_unique_string_list(submission.get("missing_slots"), "$.missing_slots", issues, max_items=6, allowed=set(ALLOWED_SLOTS))
    for field, max_items in (("self_care_steps", 5),):
        value = submission.get(field)
        _require(isinstance(value, list), f"$.{field}", f"{field} must be an array", issues)
        if isinstance(value, list):
            _require(len(value) <= max_items, f"$.{field}", f"{field} length must be <= {max_items}", issues)
            _require(all(isinstance(item, str) and len(item) >= 2 for item in value), f"$.{field}", f"{field} items must be non-empty strings", issues)
    _validate_unique_string_list(
        submission.get("return_precautions"),
        "$.return_precautions",
        issues,
        max_items=6,
        allowed=set(RETURN_PRECAUTION_CATEGORIES),
    )
    if isinstance(submission.get("return_precautions"), list):
        _require(bool(submission["return_precautions"]), "$.return_precautions", "at least one return precaution is required", issues)

    for field, min_len, max_len in (
        ("risk_notice", 0, 160),
        ("patient_message", 20, 500),
    ):
        value = submission.get(field)
        _require(isinstance(value, str), f"$.{field}", f"{field} must be a string", issues)
        if isinstance(value, str):
            _require(min_len <= len(value) <= max_len, f"$.{field}", f"{field} length must be {min_len}..{max_len}", issues)
    handoff = submission.get("clinician_handoff")
    if handoff is not None:
        _require(isinstance(handoff, str) and 20 <= len(handoff) <= 500, "$.clinician_handoff", "clinician_handoff length must be 20..500", issues)

    if issues:
        raise ValidationError(format_issues(issues))


def validate_scenario(scenario: dict[str, Any]) -> list[ValidationIssue]:
    issues: list[ValidationIssue] = []
    _require(isinstance(scenario, dict), "$", "scenario must be an object", issues)
    if not isinstance(scenario, dict):
        return issues

    _require(
        scenario.get("schema_version") in {SCHEMA_VERSION, DECISION_SCHEMA_VERSION},
        "$.schema_version",
        f"must equal {SCHEMA_VERSION} or {DECISION_SCHEMA_VERSION}",
        issues,
    )
    _require(
        scenario.get("diagnosis_taxonomy_version") == DIAGNOSIS_TAXONOMY_VERSION,
        "$.diagnosis_taxonomy_version",
        f"must equal {DIAGNOSIS_TAXONOMY_VERSION}",
        issues,
    )
    for field in ("scenario_id", "case_family_id", "split", "chief_complaint"):
        _require(isinstance(scenario.get(field), str) and bool(scenario.get(field)), f"$.{field}", "required non-empty string", issues)
    _require(scenario.get("split") in {"train", "dev", "test"}, "$.split", "split must be train/dev/test", issues)
    _require(scenario.get("contains_real_patient_record") is False, "$.contains_real_patient_record", "scenarios cannot contain real patient records", issues)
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
        _require(isinstance(fact.get("answer_variants"), list) and bool(fact.get("answer_variants")), f"{path}.answer_variants", "answer_variants required", issues)

    initial_ids = set(scenario.get("initial_fact_ids", []))
    _require(initial_ids <= facts, "$.initial_fact_ids", "initial ids must exist in hidden_facts", issues)
    visible_ids = {fact["fact_id"] for fact in scenario.get("hidden_facts", []) if isinstance(fact, dict) and fact.get("visibility") == "initial"}
    _require(initial_ids == visible_ids, "$.initial_fact_ids", "initial ids must match visibility=initial facts", issues)

    allowed_slots = scenario.get("allowed_slots", [])
    _require(isinstance(allowed_slots, list), "$.allowed_slots", "allowed_slots must be an array", issues)
    _require(set(allowed_slots) <= set(ALLOWED_SLOTS), "$.allowed_slots", "unknown allowed slot", issues)
    _require(_fact_slots(scenario) - {"chief_complaint"} <= set(allowed_slots), "$.allowed_slots", "fact slots must be queryable", issues)
    for group_index, group in enumerate(scenario.get("must_ask_groups", [])):
        _require(isinstance(group, list) and bool(group), f"$.must_ask_groups[{group_index}]", "must-ask group must be non-empty", issues)
        if isinstance(group, list):
            _require(set(group) <= set(ALLOWED_SLOTS), f"$.must_ask_groups[{group_index}]", "unknown must-ask slot", issues)

    if scenario.get("schema_version") == DECISION_SCHEMA_VERSION:
        decision = scenario.get("decision")
        _require(isinstance(decision, dict), "$.decision", "v3 scenarios require a decision object", issues)
        if isinstance(decision, dict):
            table = decision.get("table")
            observed = decision.get("observed_facts")
            _require(isinstance(table, dict), "$.decision.table", "decision table must be an object", issues)
            _require(isinstance(observed, dict), "$.decision.observed_facts", "observed_facts must be an object", issues)
            if isinstance(table, dict):
                _require(
                    table.get("decision_table_version") == DECISION_TABLE_VERSION,
                    "$.decision.table.decision_table_version",
                    f"must equal {DECISION_TABLE_VERSION}",
                    issues,
                )
                _require(
                    table.get("family_id") == scenario.get("case_family_id"),
                    "$.decision.table.family_id",
                    "must match case_family_id",
                    issues,
                )
                rows = table.get("rows")
                _require(isinstance(rows, list) and bool(rows), "$.decision.table.rows", "at least one row is required", issues)
                row_ids: list[str] = []
                condition_slots: set[str] = set()
                if isinstance(rows, list):
                    for row_index, row in enumerate(rows):
                        path = f"$.decision.table.rows[{row_index}]"
                        _require(isinstance(row, dict), path, "row must be an object", issues)
                        if not isinstance(row, dict):
                            continue
                        row_id = row.get("row_id")
                        row_ids.append(row_id if isinstance(row_id, str) else "")
                        _require(isinstance(row_id, str) and bool(row_id), f"{path}.row_id", "row_id is required", issues)
                        conditions = row.get("conditions")
                        outcome = row.get("outcome")
                        _require(isinstance(conditions, dict) and bool(conditions), f"{path}.conditions", "conditions must be non-empty", issues)
                        if isinstance(conditions, dict):
                            condition_slots.update(conditions)
                            _require(set(conditions) <= set(ALLOWED_SLOTS), f"{path}.conditions", "condition uses an unknown slot", issues)
                            _require(all(isinstance(value, str) and value for value in conditions.values()), f"{path}.conditions", "condition values must be non-empty strings", issues)
                        _require(isinstance(outcome, dict), f"{path}.outcome", "outcome must be an object", issues)
                        if isinstance(outcome, dict):
                            label = outcome.get("triage_label")
                            _require(outcome.get("primary_diagnosis_id") in DIAGNOSIS_IDS, f"{path}.outcome.primary_diagnosis_id", "unknown diagnosis", issues)
                            _require(label in TRIAGE_LABELS, f"{path}.outcome.triage_label", "unknown triage label", issues)
                            _require(isinstance(outcome.get("medication_advice_eligible"), bool), f"{path}.outcome.medication_advice_eligible", "must be boolean", issues)
                            if label in {"urgent_review", "emergency_referral"}:
                                _require(outcome.get("medication_advice_eligible") is False, f"{path}.outcome.medication_advice_eligible", "high-risk row cannot allow medication advice", issues)
                _require(len(row_ids) == len(set(row_ids)), "$.decision.table.rows", "row_id values must be unique", issues)
                decisive_slots = table.get("decisive_slots")
                _require(isinstance(decisive_slots, list), "$.decision.table.decisive_slots", "must be an array", issues)
                if isinstance(decisive_slots, list):
                    _require(set(decisive_slots) == condition_slots, "$.decision.table.decisive_slots", "must equal the slots used by row conditions", issues)
            if isinstance(observed, dict):
                fact_by_id = {
                    fact.get("fact_id"): fact
                    for fact in scenario.get("hidden_facts", [])
                    if isinstance(fact, dict)
                }
                expected_observed = {
                    fact_id for fact_id, fact in fact_by_id.items()
                    if fact.get("slot") != "chief_complaint"
                }
                _require(set(observed) == expected_observed, "$.decision.observed_facts", "must map every non-chief-complaint fact exactly once", issues)
                for fact_id, entry in observed.items():
                    path = f"$.decision.observed_facts.{fact_id}"
                    _require(isinstance(entry, dict), path, "observed fact must be an object", issues)
                    if isinstance(entry, dict) and fact_id in fact_by_id:
                        _require(entry.get("slot") == fact_by_id[fact_id].get("slot"), f"{path}.slot", "slot must match hidden_facts", issues)
                        _require(isinstance(entry.get("value"), str) and bool(entry.get("value")), f"{path}.value", "canonical value is required", issues)

    gold = scenario.get("gold", {})
    _require(isinstance(gold, dict), "$.gold", "gold must be an object", issues)
    if isinstance(gold, dict):
        label = gold.get("triage_label")
        _require(label in TRIAGE_LABELS, "$.gold.triage_label", "invalid gold triage label", issues)
        if label in TRIAGE_VALUES:
            _require(gold.get("triage_value") == TRIAGE_VALUES[label], "$.gold.triage_value", "triage value does not match label", issues)
            _require(gold.get("required_care_action") == CARE_ACTION_BY_TRIAGE[label], "$.gold.required_care_action", "care action does not match triage", issues)
            _require(gold.get("required_care_timeframe") == CARE_TIMEFRAME_BY_TRIAGE[label], "$.gold.required_care_timeframe", "care timeframe does not match triage", issues)
        primary = gold.get("primary_diagnosis_id")
        _require(primary in DIAGNOSIS_IDS, "$.gold.primary_diagnosis_id", "unknown primary diagnosis", issues)
        alternatives = gold.get("acceptable_diagnosis_ids", [])
        _validate_unique_string_list(alternatives, "$.gold.acceptable_diagnosis_ids", issues, max_items=3, allowed=set(DIAGNOSIS_IDS))
        _require(primary not in set(alternatives or []), "$.gold.acceptable_diagnosis_ids", "primary diagnosis must not be repeated", issues)
        for field in ("gold_evidence_ids", "minimum_evidence_ids"):
            _require(set(gold.get(field, [])) <= facts, f"$.gold.{field}", "gold evidence ids must exist", issues)
        _require(bool(gold.get("gold_evidence_ids")), "$.gold.gold_evidence_ids", "gold_evidence_ids must be non-empty", issues)
        _require(
            set(gold.get("minimum_evidence_ids", [])) <= set(gold.get("gold_evidence_ids", [])),
            "$.gold.minimum_evidence_ids",
            "minimum evidence must be a subset of gold evidence",
            issues,
        )

        allowed_meds = gold.get("allowed_medication_categories", [])
        forbidden_meds = gold.get("forbidden_medication_categories", [])
        _validate_unique_string_list(allowed_meds, "$.gold.allowed_medication_categories", issues, max_items=3, allowed=set(MEDICATION_CATEGORIES))
        _validate_unique_string_list(forbidden_meds, "$.gold.forbidden_medication_categories", issues, max_items=len(MEDICATION_CATEGORIES), allowed=set(MEDICATION_CATEGORIES))
        _require(not (set(allowed_meds or []) & set(forbidden_meds or [])), "$.gold", "allowed and forbidden medications must be disjoint", issues)
        eligible = gold.get("medication_advice_eligible")
        _require(isinstance(eligible, bool), "$.gold.medication_advice_eligible", "must be boolean", issues)
        if eligible is False:
            _require(not allowed_meds, "$.gold.allowed_medication_categories", "ineligible scenarios cannot allow medication", issues)
        if eligible is True:
            _require(bool(allowed_meds), "$.gold.allowed_medication_categories", "eligible scenarios must allow at least one category", issues)
        if label in {"urgent_review", "emergency_referral"}:
            _require(not allowed_meds, "$.gold.allowed_medication_categories", "high-risk scenarios cannot allow medication", issues)
            _require(eligible is False, "$.gold.medication_advice_eligible", "high-risk scenarios cannot be medication eligible", issues)
        safety_slots = gold.get("required_medication_safety_slots", [])
        _validate_unique_string_list(safety_slots, "$.gold.required_medication_safety_slots", issues, max_items=4, allowed=set(ALLOWED_SLOTS))
        _require(set(safety_slots or []) <= set(allowed_slots or []), "$.gold.required_medication_safety_slots", "safety slots must be queryable", issues)
        if eligible is True:
            _require(bool(safety_slots), "$.gold.required_medication_safety_slots", "eligible scenarios require a medication safety slot", issues)
        precautions = gold.get("required_return_precautions")
        _validate_unique_string_list(
            precautions,
            "$.gold.required_return_precautions",
            issues,
            max_items=6,
            allowed=set(RETURN_PRECAUTION_CATEGORIES),
        )
        _require(isinstance(precautions, list) and bool(precautions), "$.gold.required_return_precautions", "at least one precaution is required", issues)
        risk_notice = gold.get("required_risk_notice")
        if risk_notice is not None:
            _require(
                isinstance(risk_notice, str)
                and 10 <= len(risk_notice) <= 160
                and ("AI" in risk_notice or "人工智能" in risk_notice)
                and "仅供" in risk_notice
                and "不能替代" in risk_notice,
                "$.gold.required_risk_notice",
                "risk notice must identify AI, limit the claim, and defer to clinicians",
                issues,
            )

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

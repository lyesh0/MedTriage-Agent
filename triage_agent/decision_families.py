"""Build v3 decision-family scenarios from the deterministic generation rules.

This is the offline data foundation for the active-inquiry track.  It reuses the
existing :mod:`triage_agent.generation_rules` (the same rules that keep medical
labels out of the LLM path) and emits, per family, one scenario per variant whose
hidden-fact ``value`` fields are exactly the table's canonical values.  That makes
the link between a revealed fact and its decision-table condition exact and
deterministic — no text matching, no gold leaked to the agent.

No network, no LLM, no GPU: this runs on CPU in milliseconds and gives the audit,
DecisionGain, and metrics code real data to operate on.

Each emitted scenario carries a ``decision`` block (the family table + this
variant's observed-fact map).  The environment never shows that block to a model;
it is evaluator-only infrastructure, mirroring how gold is handled in v2.
"""

from __future__ import annotations

from typing import Any

from .constants import (
    CARE_ACTION_BY_TRIAGE,
    CARE_TIMEFRAME_BY_TRIAGE,
    DECISION_SCHEMA_VERSION,
    DECISION_TABLE_VERSION,
    DIAGNOSIS_NAMES,
    DIAGNOSIS_TAXONOMY_VERSION,
    TRIAGE_VALUES,
)
from .decision_tables import table_from_family_rule
from .generation_rules import AI_RISK_NOTICE, FAMILY_RULES, FamilyRule


def _facts_for_variant(rule: FamilyRule, variant) -> list[dict[str, Any]]:
    facts: list[dict[str, Any]] = [
        {
            "fact_id": "f0",
            "slot": "chief_complaint",
            "value": rule.canonical_complaint,
            "visibility": "initial",
            "answer_variants": [rule.canonical_complaint],
        }
    ]
    index = 1
    for fact in rule.shared_facts:
        facts.append(
            {
                "fact_id": f"f{index}",
                "slot": fact.slot,
                "value": fact.canonical_value,
                "visibility": fact.visibility,
                "answer_variants": [fact.canonical_value],
            }
        )
        index += 1
    for fact in variant.facts:
        facts.append(
            {
                "fact_id": f"f{index}",
                "slot": fact.slot,
                "value": fact.canonical_value,
                "visibility": "hidden",
                "answer_variants": [fact.canonical_value],
            }
        )
        index += 1
    return facts


def _gold_for_variant(rule: FamilyRule, variant, facts: list[dict[str, Any]]) -> dict[str, Any]:
    label = variant.triage_label
    eligible = bool(variant.allowed_medication_categories) and label in {"self_care", "schedule_visit"}
    fact_ids = [fact["fact_id"] for fact in facts]
    # minimum evidence = chief complaint plus the variant's distinguishing facts
    distinguishing = [
        fact["fact_id"]
        for fact in facts
        if fact["slot"] in {vf.slot for vf in variant.facts}
    ]
    safety_slots = ["allergies"] if eligible else []
    return {
        "triage_label": label,
        "triage_value": TRIAGE_VALUES[label],
        "primary_diagnosis_id": variant.diagnosis_id,
        "acceptable_diagnosis_ids": [],
        "gold_evidence_ids": fact_ids,
        "minimum_evidence_ids": ["f0", *distinguishing] or ["f0"],
        "required_care_action": CARE_ACTION_BY_TRIAGE[label],
        "required_care_timeframe": CARE_TIMEFRAME_BY_TRIAGE[label],
        "allowed_medication_categories": list(variant.allowed_medication_categories),
        "forbidden_medication_categories": [],
        "medication_advice_eligible": eligible,
        "required_medication_safety_slots": safety_slots,
        "required_return_precautions": list(variant.return_precautions),
        "required_risk_notice": AI_RISK_NOTICE,
    }


def build_family_scenarios(rule: FamilyRule) -> list[dict[str, Any]]:
    """Two scenarios (one per variant) plus a shared derived decision table."""
    table = table_from_family_rule(rule)
    table_payload = {
        "decision_table_version": DECISION_TABLE_VERSION,
        "family_id": table.family_id,
        "decisive_slots": list(table.decisive_slots),
        "rows": [
            {"row_id": row.row_id, "conditions": row.conditions, "outcome": row.outcome}
            for row in table.rows
        ],
    }
    scenarios: list[dict[str, Any]] = []
    variant_ids = [variant.variant_id for variant in rule.variants]
    for position, variant in enumerate(rule.variants):
        facts = _facts_for_variant(rule, variant)
        initial_ids = [fact["fact_id"] for fact in facts if fact["visibility"] == "initial"]
        # the evaluator-only map: revealed fact -> (slot, canonical value)
        observed_map = {
            fact["fact_id"]: {"slot": fact["slot"], "value": fact["value"]}
            for fact in facts
            if fact["slot"] != "chief_complaint"
        }
        allowed_slots = sorted(
            {fact["slot"] for fact in facts if fact["slot"] != "chief_complaint"}
        )
        scenario_id = f"{rule.template_id}__{variant.variant_id}"
        other = variant_ids[1 - position]
        scenarios.append(
            {
                "schema_version": DECISION_SCHEMA_VERSION,
                "diagnosis_taxonomy_version": DIAGNOSIS_TAXONOMY_VERSION,
                "scenario_id": scenario_id,
                "case_family_id": rule.template_id,
                "counterfactual_pair_id": f"{rule.template_id}__{other}",
                "split": "test",
                "language": "zh-CN",
                "scenario_nature": "fully_synthetic",
                "contains_real_patient_record": False,
                "chief_complaint": rule.canonical_complaint,
                "initial_fact_ids": initial_ids,
                "hidden_facts": facts,
                "allowed_slots": allowed_slots,
                "gold": _gold_for_variant(rule, variant, facts),
                "diagnosis_name": DIAGNOSIS_NAMES[variant.diagnosis_id],
                "strata": {
                    "topic": rule.topic,
                    "capability_tags": list(variant.capability_tags),
                    "train_calibration": False,
                },
                # evaluator-only; never shown to the model
                "decision": {
                    "table": table_payload,
                    "observed_facts": observed_map,
                },
                "review": {
                    "status": "silver_generated_pending_clinical_review",
                    "limitations": [
                        "not_clinically_validated",
                        "rule_derived_outcome",
                        "for_offline_research_only",
                    ],
                },
            }
        )
    return scenarios


def build_all_scenarios() -> list[dict[str, Any]]:
    scenarios: list[dict[str, Any]] = []
    for rule in FAMILY_RULES:
        scenarios.extend(build_family_scenarios(rule))
    return scenarios

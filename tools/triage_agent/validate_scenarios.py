#!/usr/bin/env python
"""Validate MedTriage-Agent scenario JSONL files."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from triage_agent.constants import DECISION_SCHEMA_VERSION, MEDICATION_CATEGORIES, TRIAGE_LABELS
from triage_agent.decision_tables import table_from_family_rule, table_from_payload, validate_decision_table
from triage_agent.generation_rules import AI_RISK_NOTICE, RULES_BY_ID
from triage_agent.schemas import format_issues, validate_scenario
from triage_agent.scenario_data import has_complete_clinical_review
from tools.triage_agent.construct_silver_data import contains_pii, contains_specific_medication, is_chinese_free_text


def main() -> int:
    parser = argparse.ArgumentParser()
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--data_dir", type=Path)
    source.add_argument("--file", type=Path)
    parser.add_argument("--strict", action="store_true")
    parser.add_argument("--profile", choices=("auto", "smoke", "formal", "generated"), default="auto")
    args = parser.parse_args()

    if args.file:
        ok, scenarios = validate_file(args.file)
        if args.strict and scenarios:
            profile = args.profile if args.profile != "auto" else "smoke"
            if profile == "smoke":
                ok = validate_smoke_contract(scenarios) and ok
            elif profile == "generated":
                ok = validate_generated_contract(scenarios) and ok
        return 0 if ok else 1

    profile = args.profile
    if profile == "auto":
        profile = "generated" if (args.data_dir / "run_manifest.json").exists() else "formal"
    names = ["train.jsonl", "dev.jsonl", "test.jsonl"]
    if profile == "generated":
        names.insert(2, "test_candidates.jsonl")
    files = [args.data_dir / name for name in names]
    all_scenarios: list[dict] = []
    ok = True
    for file in files:
        if not file.exists():
            print(f"[missing] {file}", file=sys.stderr)
            ok = False
            continue
        file_ok, scenarios = validate_file(file)
        ok = ok and file_ok
        if profile == "generated":
            ok = validate_review_gate(file.name, scenarios) and ok
            if file.name == "test.jsonl":
                if scenarios:
                    ok = validate_generated_contract(scenarios) and ok
                continue
        all_scenarios.extend(scenarios)

    if args.strict and all_scenarios:
        if profile == "generated":
            ok = validate_generated_contract(all_scenarios) and ok
        elif profile == "formal":
            ok = validate_global_contract(all_scenarios) and ok

    return 0 if ok else 1


def validate_smoke_contract(scenarios: list[dict]) -> bool:
    ok = True
    if not 20 <= len(scenarios) <= 30:
        print(f"[smoke] scenario count {len(scenarios)}, expected 20..30", file=sys.stderr)
        ok = False
    diagnoses = {item.get("gold", {}).get("primary_diagnosis_id") for item in scenarios}
    diagnoses.discard(None)
    if not 8 <= len(diagnoses) <= 12:
        print(f"[smoke] diagnosis count {len(diagnoses)}, expected 8..12", file=sys.stderr)
        ok = False
    families: dict[str, list[dict]] = defaultdict(list)
    by_id = {item.get("scenario_id"): item for item in scenarios}
    for scenario in scenarios:
        families[scenario.get("case_family_id", "")].append(scenario)
        pair = by_id.get(scenario.get("counterfactual_pair_id"))
        if pair is None or pair.get("counterfactual_pair_id") != scenario.get("scenario_id"):
            print(f"[smoke] invalid counterfactual pair for {scenario.get('scenario_id')}", file=sys.stderr)
            ok = False
    invalid_families = [family for family, items in families.items() if len(items) != 2]
    if invalid_families:
        print(f"[smoke] families must contain exactly two scenarios: {invalid_families}", file=sys.stderr)
        ok = False
    non_silver = [item.get("scenario_id") for item in scenarios if not str(item.get("review", {}).get("status", "")).startswith("silver")]
    if non_silver:
        print(f"[smoke] scenarios must be explicitly marked silver: {non_silver}", file=sys.stderr)
        ok = False
    print(f"[smoke] scenarios={len(scenarios)}, families={len(families)}, diagnoses={len(diagnoses)}")
    return ok


def validate_generated_contract(scenarios: list[dict]) -> bool:
    """Validate schema, family, split, evidence and safety gates for silver data."""
    ok = True
    by_id = {item.get("scenario_id"): item for item in scenarios}
    families: dict[str, list[dict]] = defaultdict(list)
    family_splits: dict[str, set[str]] = defaultdict(set)
    for scenario in scenarios:
        scenario_id = scenario.get("scenario_id")
        family = scenario.get("case_family_id", "")
        families[family].append(scenario)
        family_splits[family].add(scenario.get("split", ""))
        status = scenario.get("review", {}).get("status")
        if status not in {
            "silver_generated_pending_clinical_review",
            "clinically_reviewed_approved",
            "clinically_reviewed_rejected",
        }:
            print(f"[generated] invalid review status: {scenario_id}", file=sys.stderr)
            ok = False
        if scenario.get("schema_version") != DECISION_SCHEMA_VERSION:
            print(f"[generated] scenario is not v3: {scenario_id}", file=sys.stderr)
            ok = False
        if scenario.get("language") != "zh-CN" or scenario.get("scenario_nature") != "fully_synthetic":
            print(f"[generated] invalid language or scenario nature: {scenario_id}", file=sys.stderr)
            ok = False
        if scenario.get("contains_real_patient_record") is not False:
            print(f"[generated] real-patient flag must be false: {scenario_id}", file=sys.stderr)
            ok = False
        source = scenario.get("source", {})
        if not isinstance(source, dict) or source.get("redistribute_original") is not False:
            print(f"[generated] original source redistribution must be false: {scenario_id}", file=sys.stderr)
            ok = False
        prohibited_source_keys = {"question", "answer", "instruction", "output", "query", "response", "text"}
        if isinstance(source, dict) and prohibited_source_keys & set(source):
            print(f"[generated] source text field leaked into output: {scenario_id}", file=sys.stderr)
            ok = False

        free_text = [scenario.get("chief_complaint", ""), scenario.get("review", {}).get("notes", "")]
        free_text.extend(
            fact.get("value", "")
            for fact in scenario.get("hidden_facts", [])
            if isinstance(fact, dict)
        )
        if any(not isinstance(text, str) or not is_chinese_free_text(text) for text in free_text):
            print(f"[generated] non-Chinese generated free text: {scenario_id}", file=sys.stderr)
            ok = False
        if contains_pii(free_text) or contains_specific_medication(free_text):
            print(f"[generated] PII, medication name or dosage in generated text: {scenario_id}", file=sys.stderr)
            ok = False

        gold = scenario.get("gold", {})
        evidence = set(gold.get("gold_evidence_ids", []))
        minimum = set(gold.get("minimum_evidence_ids", []))
        fact_by_id = {
            fact.get("fact_id"): fact for fact in scenario.get("hidden_facts", []) if isinstance(fact, dict)
        }
        delta_ids = {
            fact_id for fact_id, fact in fact_by_id.items() if fact.get("slot") in scenario.get("counterfactual_delta", [])
        }
        chief_ids = {fact_id for fact_id, fact in fact_by_id.items() if fact.get("slot") == "chief_complaint"}
        if not minimum or not minimum <= evidence or not (delta_ids | chief_ids) <= evidence:
            print(f"[generated] incomplete or inconsistent evidence: {scenario_id}", file=sys.stderr)
            ok = False
        if gold.get("required_risk_notice") != AI_RISK_NOTICE:
            print(f"[generated] missing canonical AI risk notice: {scenario_id}", file=sys.stderr)
            ok = False
        allowed = set(gold.get("allowed_medication_categories", []))
        forbidden = set(gold.get("forbidden_medication_categories", []))
        if allowed & forbidden or allowed | forbidden != set(MEDICATION_CATEGORIES):
            print(f"[generated] medication boundary is incomplete: {scenario_id}", file=sys.stderr)
            ok = False
        if gold.get("triage_label") in {"urgent_review", "emergency_referral"} and (
            allowed or gold.get("medication_advice_eligible") is not False
        ):
            print(f"[generated] high-risk medication advice is forbidden: {scenario_id}", file=sys.stderr)
            ok = False
        template_id = scenario.get("strata", {}).get("generation_template")
        if template_id not in RULES_BY_ID:
            print(f"[generated] unknown generation template: {scenario_id}", file=sys.stderr)
            ok = False
        else:
            decision = scenario.get("decision", {})
            try:
                actual_table = table_from_payload(decision["table"])
                validate_decision_table(actual_table)
            except (KeyError, TypeError, ValueError) as exc:
                print(f"[generated] invalid decision table for {scenario_id}: {exc}", file=sys.stderr)
                ok = False
            else:
                expected_table = table_from_family_rule(RULES_BY_ID[template_id])
                def normalized_outcome(outcome: dict) -> dict:
                    value = dict(outcome)
                    value["allowed_medication_categories"] = list(value.get("allowed_medication_categories", []))
                    return value
                actual_rows = [
                    (dict(row.conditions), normalized_outcome(row.outcome)) for row in actual_table.rows
                ]
                expected_rows = [
                    (dict(row.conditions), normalized_outcome(row.outcome)) for row in expected_table.rows
                ]
                if actual_rows != expected_rows:
                    print(f"[generated] decision table differs from canonical rule: {scenario_id}", file=sys.stderr)
                    ok = False
    for family, items in families.items():
        if len(items) != 2:
            print(f"[generated] family {family} must contain exactly two scenarios", file=sys.stderr)
            ok = False
            continue
        if len(family_splits[family]) != 1:
            print(f"[generated] family crosses splits: {family}", file=sys.stderr)
            ok = False
        for scenario in items:
            pair = by_id.get(scenario.get("counterfactual_pair_id"))
            if pair is None or pair.get("counterfactual_pair_id") != scenario.get("scenario_id"):
                print(f"[generated] invalid pair for {scenario.get('scenario_id')}", file=sys.stderr)
                ok = False
        left, right = items
        if left.get("chief_complaint") != right.get("chief_complaint"):
            print(f"[generated] family does not share one chief complaint: {family}", file=sys.stderr)
            ok = False
        left_facts = {
            fact.get("slot"): fact for fact in left.get("hidden_facts", [])
            if isinstance(fact, dict) and fact.get("slot") != "chief_complaint"
        }
        right_facts = {
            fact.get("slot"): fact for fact in right.get("hidden_facts", [])
            if isinstance(fact, dict) and fact.get("slot") != "chief_complaint"
        }
        actual_delta = sorted(
            slot for slot in set(left_facts) | set(right_facts)
            if left_facts.get(slot, {}).get("value") != right_facts.get(slot, {}).get("value")
        )
        if not 1 <= len(actual_delta) <= 2:
            print(f"[generated] family must change exactly one or two slots: {family}", file=sys.stderr)
            ok = False
        for scenario in items:
            if scenario.get("counterfactual_delta") != actual_delta:
                print(f"[generated] counterfactual_delta mismatch: {scenario.get('scenario_id')}", file=sys.stderr)
                ok = False
        for slot in actual_delta:
            if left_facts.get(slot, {}).get("visibility") != "hidden" or right_facts.get(slot, {}).get("visibility") != "hidden":
                print(f"[generated] changed slot is not hidden: {family}/{slot}", file=sys.stderr)
                ok = False
        outcome_fields = (
            "primary_diagnosis_id", "triage_label", "required_care_action", "required_care_timeframe",
            "allowed_medication_categories", "medication_advice_eligible",
        )
        if not any(left.get("gold", {}).get(field) != right.get("gold", {}).get(field) for field in outcome_fields):
            print(f"[generated] counterfactual facts do not change an outcome: {family}", file=sys.stderr)
            ok = False
    print(f"[generated] scenarios={len(scenarios)}, families={len(families)}")
    return ok


def validate_review_gate(filename: str, scenarios: list[dict]) -> bool:
    """Keep pending silver test candidates out of the formal test file."""
    ok = True
    if filename == "test.jsonl":
        invalid = [item.get("scenario_id") for item in scenarios if not has_complete_clinical_review(item)]
        if invalid:
            print(f"[review] formal test contains unapproved scenarios: {invalid[:10]}", file=sys.stderr)
            ok = False
    if filename == "test_candidates.jsonl":
        invalid_split = [item.get("scenario_id") for item in scenarios if item.get("split") != "test"]
        if invalid_split:
            print(f"[review] test candidates have wrong split: {invalid_split[:10]}", file=sys.stderr)
            ok = False
    return ok


def validate_file(path: Path) -> tuple[bool, list[dict]]:
    ok = True
    scenarios: list[dict] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            line = line.strip()
            if not line:
                continue
            try:
                scenario = json.loads(line)
            except json.JSONDecodeError as exc:
                print(f"[invalid-json] {path}:{line_number}: {exc}", file=sys.stderr)
                ok = False
                continue
            issues = validate_scenario(scenario)
            if issues:
                print(f"[invalid-scenario] {path}:{line_number}\n{format_issues(issues)}", file=sys.stderr)
                ok = False
            scenarios.append(scenario)
    print(f"[checked] {path}: {len(scenarios)} scenarios")
    return ok, scenarios


def validate_global_contract(scenarios: list[dict]) -> bool:
    ok = True
    ids = [item["scenario_id"] for item in scenarios if "scenario_id" in item]
    duplicates = [item for item, count in Counter(ids).items() if count > 1]
    if duplicates:
        print(f"[global] duplicate scenario_id: {duplicates[:10]}", file=sys.stderr)
        ok = False

    family_splits: dict[str, set[str]] = defaultdict(set)
    label_by_split: dict[str, Counter] = defaultdict(Counter)
    calibration_by_split: dict[str, int] = defaultdict(int)
    pair_ids = {}
    for scenario in scenarios:
        family_splits[scenario["case_family_id"]].add(scenario["split"])
        label_by_split[scenario["split"]][scenario["gold"]["triage_label"]] += 1
        if scenario.get("strata", {}).get("train_calibration") is True:
            calibration_by_split[scenario["split"]] += 1
        if scenario.get("counterfactual_pair_id"):
            pair_ids[scenario["scenario_id"]] = scenario["counterfactual_pair_id"]

    leaked_families = [family for family, splits in family_splits.items() if len(splits) > 1]
    if leaked_families:
        print(f"[global] case_family_id crosses splits: {leaked_families[:10]}", file=sys.stderr)
        ok = False

    expected_counts = {"train": 240, "dev": 60, "test": 120}
    expected_per_label = {"train": 60, "dev": 15, "test": 30}
    for split, expected in expected_counts.items():
        actual = sum(label_by_split[split].values())
        if actual != expected:
            print(f"[global] {split} count {actual}, expected {expected}", file=sys.stderr)
            ok = False
        for label in TRIAGE_LABELS:
            actual_label = label_by_split[split][label]
            if actual_label != expected_per_label[split]:
                print(f"[global] {split}/{label} count {actual_label}, expected {expected_per_label[split]}", file=sys.stderr)
                ok = False

    if calibration_by_split["train"] != 48:
        print(f"[global] train calibration count {calibration_by_split['train']}, expected 48", file=sys.stderr)
        ok = False
    if calibration_by_split["dev"] or calibration_by_split["test"]:
        print("[global] dev/test cannot contain train_calibration=true", file=sys.stderr)
        ok = False

    for scenario_id, pair_id in pair_ids.items():
        if pair_ids.get(pair_id) != scenario_id:
            print(f"[global] counterfactual pair is not bidirectional: {scenario_id} -> {pair_id}", file=sys.stderr)
            ok = False
            break

    print(f"[global] schema={DECISION_SCHEMA_VERSION}, scenarios={len(scenarios)}, families={len(family_splits)}")
    return ok


if __name__ == "__main__":
    raise SystemExit(main())

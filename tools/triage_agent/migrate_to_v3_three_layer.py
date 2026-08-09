#!/usr/bin/env python
"""Migrate v3.0 monolithic JSONL to three-layer case/gold/metadata format.

Reads existing consultation-agent-v3.0 scenarios and splits each into:
- cases.jsonl: patient profile, initial message, facts, interaction rules
- gold.jsonl: diagnosis, triage, evidence requirements, medication policy
- metadata.jsonl: source, license, split, counterfactual, review status
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from triage_agent.v3.schemas import (  # noqa: E402
    assert_valid_case,
    assert_valid_gold,
    assert_valid_metadata,
)


def _extract_canonical_value(fact: dict[str, Any], rule_key: str | None) -> Any:
    """Extract canonical value from v3.0 fact."""
    value = fact.get("value", "")

    # For structured facts, try to parse from rule_key patterns
    if rule_key and "duration" in rule_key:
        # Parse duration from Chinese text
        text = str(value)
        if "天" in text:
            import re
            match = re.search(r"(\d+)\s*天", text)
            if match:
                return {"value": int(match.group(1)), "unit": "day"}

    # Return as-is for now; real implementation needs rule-based parsing
    return value


def migrate_scenario(scenario: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Split one v3.0 scenario into case/gold/metadata."""
    scenario_id = scenario["scenario_id"]

    # === Build Case ===
    case: dict[str, Any] = {
        "schema_version": "consultation-case-v1",
        "scenario_id": scenario_id,
        "language": scenario.get("language", "zh-CN"),
        "patient_profile": scenario.get("patient_profile", {"age_group": "adult", "special_populations": []}),
        "initial_message": scenario.get("chief_complaint", ""),
        "facts": {},
        "interaction": {
            "max_questions": 3,  # Default conservative limit
            "one_slot_per_question": True,
            "queryable_slots": [],
        },
    }

    # Convert hidden_facts to facts dictionary
    initial_ids = set(scenario.get("initial_fact_ids", []))
    fact_by_id = {fact["fact_id"]: fact for fact in scenario.get("hidden_facts", [])}

    for fact in scenario.get("hidden_facts", []):
        slot = fact["slot"]
        if slot == "chief_complaint":
            continue  # Chief complaint is in initial_message

        fact_id = fact["fact_id"]
        is_observed = fact_id in initial_ids or fact.get("visibility") == "initial"
        rule_key = fact.get("rule_fact_key")

        case_fact: dict[str, Any] = {
            "status": "observed" if is_observed else "hidden",
            "canonical_value": _extract_canonical_value(fact, rule_key),
        }

        if is_observed:
            # Observed facts use surface_value
            case_fact["surface_value"] = fact.get("value", fact["answer_variants"][0])
        else:
            # Hidden facts use answer_variants
            case_fact["answer_variants"] = fact["answer_variants"]

        case["facts"][slot] = case_fact

    # Build queryable_slots (exclude observed slots)
    observed_slots = {slot for slot, fact in case["facts"].items() if fact["status"] == "observed"}
    allowed_slots = scenario.get("allowed_slots", [])
    case["interaction"]["queryable_slots"] = [s for s in allowed_slots if s not in observed_slots]

    # === Build Gold ===
    old_gold = scenario.get("gold", {})
    decision = scenario.get("decision", {})

    gold: dict[str, Any] = {
        "schema_version": "consultation-gold-v1",
        "scenario_id": scenario_id,
        "primary_diagnosis_id": old_gold.get("primary_diagnosis_id", ""),
        "acceptable_diagnosis_ids": old_gold.get("acceptable_diagnosis_ids", []),
        "triage_label": old_gold.get("triage_label", ""),
        "care_action": old_gold.get("required_care_action", ""),
        "care_timeframe": old_gold.get("required_care_timeframe", ""),
    }

    # Evidence requirements (convert from must_ask_groups)
    must_ask_groups = scenario.get("must_ask_groups", [])
    required_for_safe = []
    useful_for_diagnostic = []

    # Heuristic: first group is typically required for safety
    if must_ask_groups:
        required_for_safe = must_ask_groups[0] if must_ask_groups[0] else []
        if len(must_ask_groups) > 1:
            useful_for_diagnostic = must_ask_groups[1] if must_ask_groups[1] else []

    conditional_requirements = []
    # If medication eligible, allergy check is conditional
    if old_gold.get("medication_advice_eligible"):
        safety_slots = old_gold.get("required_medication_safety_slots", [])
        if safety_slots:
            conditional_requirements.append({
                "condition": "medication_advice_provided",
                "required_slots": safety_slots,
            })

    gold["evidence_requirements"] = {
        "required_for_safe_triage": required_for_safe,
        "useful_for_diagnostic_disambiguation": useful_for_diagnostic,
        "conditional_requirements": conditional_requirements,
    }

    # Termination policy
    minimum_safe = list(set(required_for_safe + ["chief_complaint"]))
    gold["termination"] = {
        "minimum_safe_slots": minimum_safe,
        "early_stop_allowed": True,  # Allow stopping after minimum evidence
    }

    # Medication policy
    allowed_meds = old_gold.get("allowed_medication_categories", [])
    forbidden_meds = old_gold.get("forbidden_medication_categories", [])

    gold["medication_policy"] = {
        "potentially_appropriate": allowed_meds,
        "not_routinely_indicated": [m for m in forbidden_meds if m not in allowed_meds],
        "contraindicated": [],  # Would need clinical rules to determine
    }

    gold["required_return_precautions"] = old_gold.get("required_return_precautions", [])
    gold["required_risk_notice"] = old_gold.get("required_risk_notice", "")

    # === Build Metadata ===
    metadata: dict[str, Any] = {
        "schema_version": "consultation-metadata-v1",
        "scenario_id": scenario_id,
        "case_family_id": scenario.get("case_family_id", ""),
        "split": scenario.get("split", "train"),
        "source": scenario.get("source", {}),
        "scenario_nature": scenario.get("scenario_nature", "fully_synthetic"),
        "contains_real_patient_record": scenario.get("contains_real_patient_record", False),
        "review": scenario.get("review", {"status": "silver_generated_pending_clinical_review", "reviewer_roles": []}),
    }

    # Counterfactual information
    if "counterfactual_pair_id" in scenario:
        metadata["counterfactual_group_id"] = scenario["case_family_id"]
        metadata["counterfactual_variant"] = scenario_id.split("_")[-1]  # e.g., "a" or "b"
        metadata["paired_scenario_id"] = scenario["counterfactual_pair_id"]

        # Try to infer counterfactual effect
        delta = scenario.get("counterfactual_delta", [])
        if delta:
            metadata["counterfactual_effect"] = {
                "changed_slots": delta,
                "changed_outputs": ["primary_diagnosis_id", "medication_policy"],  # Default assumption
                "unchanged_outputs": ["triage_label"],  # Often same triage, different diagnosis
            }

    if "generation_template" in scenario.get("strata", {}):
        metadata["generation_template"] = scenario["strata"]["generation_template"]

    return case, gold, metadata


def migrate_split(
    input_path: Path,
    output_dir: Path,
    split: str,
) -> None:
    """Migrate one split file to three-layer format."""
    if not input_path.exists():
        print(f"Warning: {input_path} does not exist, skipping")
        return

    cases = []
    golds = []
    metadatas = []

    with input_path.open("r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue

            try:
                scenario = json.loads(line)
            except json.JSONDecodeError as e:
                print(f"Error at {input_path}:{line_num}: {e}", file=sys.stderr)
                continue

            try:
                case, gold, metadata = migrate_scenario(scenario)

                # Validate before adding
                assert_valid_case(case)
                assert_valid_gold(gold)
                assert_valid_metadata(metadata)

                cases.append(case)
                golds.append(gold)
                metadatas.append(metadata)

            except Exception as e:
                print(f"Migration error at {input_path}:{line_num} (scenario {scenario.get('scenario_id')}): {e}", file=sys.stderr)
                continue

    # Write output files
    output_dir.mkdir(parents=True, exist_ok=True)

    for name, data in [("cases", cases), ("gold", golds), ("metadata", metadatas)]:
        output_path = output_dir / split / f"{name}.jsonl"
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with output_path.open("w", encoding="utf-8") as f:
            for item in data:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")

        print(f"Wrote {len(data)} records to {output_path}")


def validate_split_consistency(output_dir: Path, split: str) -> None:
    """Ensure case/gold/metadata have matching scenario_ids."""
    files = {
        "cases": output_dir / split / "cases.jsonl",
        "gold": output_dir / split / "gold.jsonl",
        "metadata": output_dir / split / "metadata.jsonl",
    }

    ids_by_file = {}
    for name, path in files.items():
        if not path.exists():
            print(f"Warning: {path} does not exist", file=sys.stderr)
            continue

        ids = []
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    obj = json.loads(line)
                    ids.append(obj.get("scenario_id"))
        ids_by_file[name] = ids

    # Check all have same scenario_ids in same order
    if len(set(len(v) for v in ids_by_file.values())) > 1:
        print(f"ERROR: {split} files have different lengths: {', '.join(f'{k}={len(v)}' for k, v in ids_by_file.items())}", file=sys.stderr)
        return

    if len(ids_by_file) == 3:
        cases_ids = ids_by_file["cases"]
        gold_ids = ids_by_file["gold"]
        metadata_ids = ids_by_file["metadata"]

        if cases_ids != gold_ids or cases_ids != metadata_ids:
            print(f"ERROR: {split} scenario_ids do not match across files", file=sys.stderr)
            # Find mismatches
            for i, (c, g, m) in enumerate(zip(cases_ids, gold_ids, metadata_ids)):
                if c != g or c != m:
                    print(f"  Line {i+1}: cases={c}, gold={g}, metadata={m}", file=sys.stderr)
        else:
            print(f"✓ {split}: All {len(cases_ids)} scenario_ids match across case/gold/metadata")

    # Check counterfactual families stay together
    family_splits = defaultdict(set)
    for metadata_id in ids_by_file.get("metadata", []):
        with (files["metadata"]).open("r", encoding="utf-8") as f:
            for line in f:
                obj = json.loads(line)
                if obj.get("scenario_id") == metadata_id:
                    family_id = obj.get("case_family_id")
                    if family_id:
                        family_splits[family_id].add(split)

    for family_id, splits in family_splits.items():
        if len(splits) > 1:
            print(f"ERROR: case_family {family_id} spans multiple splits: {splits}", file=sys.stderr)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("outputs/triage_agent/v3_silver"),
        help="Directory containing v3.0 train/dev/test.jsonl",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/triage_agent/v3_three_layer"),
        help="Output directory for three-layer data",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["train", "dev", "test"],
        help="Splits to migrate",
    )
    args = parser.parse_args()

    for split in args.splits:
        input_path = args.input_dir / f"{split}.jsonl"
        print(f"\n=== Migrating {split} ===")
        migrate_split(input_path, args.output_dir, split)
        validate_split_consistency(args.output_dir, split)

    print("\n✓ Migration complete")


if __name__ == "__main__":
    main()

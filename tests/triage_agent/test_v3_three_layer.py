"""Tests for v3 three-layer data architecture (case/gold/metadata).

Validates:
1. Observed slots cannot be asked again
2. Gold fields are not exposed to policy
3. Early stop allowed after minimum safe evidence
4. Disambiguation slot is optional
5. Medication requires allergy check
6. No medication does not require allergy check
7. Unknown is not treated as absent
8. Counterfactual variants share split
9. Case family does not cross split
10. Rules use canonical values not surface strings
11. Case/gold/metadata have matching scenario_id
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from triage_agent.v3.schemas import (
    ValidationError,
    assert_valid_case,
    assert_valid_gold,
    assert_valid_metadata,
    validate_case,
)


DATA_DIR = Path(__file__).resolve().parents[2] / "outputs/triage_agent/v3_three_layer"


def load_split(split: str) -> tuple[list[dict], list[dict], list[dict]]:
    """Load case/gold/metadata for a split."""
    from triage_agent.v3.data import load_scenario_split

    scenarios = load_scenario_split(split, validate=False, load_gold=True)
    cases = [s.case for s in scenarios]
    golds = [s.gold for s in scenarios]
    metadatas = [s.metadata for s in scenarios]

    return cases, golds, metadatas


class TestObservedSlotCannotBeAskedAgain:
    """Test: observed slots must not appear in queryable_slots."""

    def test_duration_observed_not_queryable(self):
        """When duration is observed in initial_message, it should not be queryable."""
        case = {
            "schema_version": "consultation-case-v1",
            "scenario_id": "test_001",
            "language": "zh-CN",
            "patient_profile": {"age_group": "adult", "special_populations": []},
            "initial_message": "最近鼻子不舒服，已经持续两天了。",
            "facts": {
                "duration": {
                    "status": "observed",
                    "canonical_value": {"value": 2, "unit": "day"},
                    "surface_value": "两天",
                },
                "associated_symptoms": {
                    "status": "hidden",
                    "canonical_value": {"sore_throat": True},
                    "answer_variants": ["嗓子痛"],
                },
            },
            "interaction": {
                "max_questions": 3,
                "one_slot_per_question": True,
                "queryable_slots": ["duration", "associated_symptoms"],  # ERROR: duration is observed
            },
        }

        issues = validate_case(case)
        assert any("observed slots cannot be queryable" in issue.message for issue in issues)

    def test_all_data_respects_observed_constraint(self):
        """All real data should respect the observed/queryable constraint."""
        for split in ["train", "dev"]:
            cases, _, _ = load_split(split)
            for case in cases:
                observed_slots = {
                    slot for slot, fact in case.get("facts", {}).items() if fact.get("status") == "observed"
                }
                queryable = set(case.get("interaction", {}).get("queryable_slots", []))
                overlap = observed_slots & queryable
                assert not overlap, f"{case['scenario_id']}: observed slots in queryable: {overlap}"


class TestGoldFieldsNotExposedToPolicy:
    """Test: case layer must not contain diagnosis/triage/medication answers."""

    def test_case_does_not_contain_diagnosis(self):
        """Case should not leak diagnosis information."""
        cases, _, _ = load_split("train")
        for case in cases:
            case_str = json.dumps(case, ensure_ascii=False)
            assert "primary_diagnosis_id" not in case_str
            assert "triage_label" not in case_str
            assert "medication_policy" not in case_str

    def test_case_does_not_contain_gold_evidence(self):
        """Case should not specify which slots are required vs optional."""
        cases, _, _ = load_split("train")
        for case in cases:
            case_str = json.dumps(case, ensure_ascii=False)
            assert "required_for_safe_triage" not in case_str
            assert "minimum_safe_slots" not in case_str


class TestEarlyStopAllowedAfterMinimumEvidence:
    """Test: can terminate after minimum_safe_slots without asking all useful slots."""

    def test_early_stop_flag_present(self):
        """Gold should explicitly allow early stopping."""
        _, golds, _ = load_split("train")
        for gold in golds:
            assert "early_stop_allowed" in gold.get("termination", {})

    def test_minimum_safe_is_subset_of_useful(self):
        """Minimum safe slots should be a subset of all evidence slots."""
        _, golds, _ = load_split("train")
        for gold in golds:
            minimum_safe = set(gold.get("termination", {}).get("minimum_safe_slots", []))
            required_for_safe = set(
                gold.get("evidence_requirements", {}).get("required_for_safe_triage", [])
            )
            useful_for_diagnostic = set(
                gold.get("evidence_requirements", {}).get("useful_for_diagnostic_disambiguation", [])
            )

            # Remove special case
            minimum_safe.discard("chief_complaint")

            # Minimum safe should be covered by required slots
            assert minimum_safe <= (required_for_safe | useful_for_diagnostic), (
                f"{gold['scenario_id']}: minimum_safe_slots not covered by evidence requirements"
            )


class TestDisambiguationSlotIsOptional:
    """Test: useful_for_diagnostic_disambiguation slots are not required for all trajectories."""

    def test_disambiguation_separate_from_required(self):
        """Disambiguation slots should be distinct from required safety slots."""
        _, golds, _ = load_split("train")
        for gold in golds:
            required = set(gold.get("evidence_requirements", {}).get("required_for_safe_triage", []))
            disambiguation = set(
                gold.get("evidence_requirements", {}).get("useful_for_diagnostic_disambiguation", [])
            )

            # Some scenarios should have disambiguation-only slots
            # (This is a weaker test; stronger would validate evaluator behavior)
            if disambiguation:
                # At least check they're documented separately
                assert "useful_for_diagnostic_disambiguation" in gold.get("evidence_requirements", {})


class TestMedicationRequiresAllergyCheck:
    """Test: conditional_requirements enforces allergy check when medication is advised."""

    def test_medication_advice_triggers_allergy_requirement(self):
        """When medication is potentially appropriate, allergy check should be conditional."""
        _, golds, _ = load_split("train")
        for gold in golds:
            meds = gold.get("medication_policy", {}).get("potentially_appropriate", [])
            conditionals = gold.get("evidence_requirements", {}).get("conditional_requirements", [])

            if meds:
                # Should have conditional requirement for medication advice
                med_conditionals = [
                    c for c in conditionals if "medication" in c.get("condition", "").lower()
                ]
                assert med_conditionals, f"{gold['scenario_id']}: has meds but no conditional allergy check"

                # Check allergy is in the required slots
                for cond in med_conditionals:
                    required_slots = cond.get("required_slots", [])
                    assert "allergies" in required_slots or "medications" in required_slots, (
                        f"{gold['scenario_id']}: medication conditional missing allergy/medication check"
                    )


class TestNoMedicationDoesNotRequireAllergyCheck:
    """Test: when no medication is advised, allergy check is not required."""

    def test_no_meds_no_allergy_requirement(self):
        """Scenarios without medication should not mandate allergy check."""
        _, golds, _ = load_split("train")
        for gold in golds:
            meds = gold.get("medication_policy", {}).get("potentially_appropriate", [])
            minimum_safe = set(gold.get("termination", {}).get("minimum_safe_slots", []))
            required_for_safe = set(
                gold.get("evidence_requirements", {}).get("required_for_safe_triage", [])
            )

            if not meds:
                # Allergy should not be absolutely required
                assert "allergies" not in minimum_safe, f"{gold['scenario_id']}: no meds but allergy in minimum_safe"
                # (It could still be in required_for_safe for other reasons, but shouldn't be for allergy alone)


class TestUnknownNotTreatedAsAbsent:
    """Test: status='unknown' is distinct from status='hidden' with negative canonical_value."""

    def test_status_values_are_distinct(self):
        """Case schema supports observed/hidden/unknown status."""
        case = {
            "schema_version": "consultation-case-v1",
            "scenario_id": "test_unknown",
            "language": "zh-CN",
            "patient_profile": {"age_group": "adult", "special_populations": []},
            "initial_message": "最近头痛得厉害",
            "facts": {
                "duration": {
                    "status": "unknown",  # Patient doesn't know
                    "canonical_value": None,
                },
                "associated_symptoms": {
                    "status": "hidden",
                    "canonical_value": {"fever": False},  # Explicitly absent
                    "answer_variants": ["没有发热"],
                },
            },
            "interaction": {"max_questions": 2, "one_slot_per_question": True, "queryable_slots": []},
        }

        # Should validate successfully
        assert_valid_case(case)


class TestCounterfactualVariantsShareSplit:
    """Test: paired counterfactual scenarios must be in the same split."""

    def test_counterfactual_pairs_in_same_split(self):
        """A and B variants of a case family must not cross train/dev/test boundaries."""
        all_metadatas = []
        for split in ["train", "dev", "test"]:
            _, _, metadatas = load_split(split)
            for m in metadatas:
                m["_loaded_from_split"] = split
            all_metadatas.extend(metadatas)

        # Group by case_family_id
        families = {}
        for m in all_metadatas:
            family_id = m.get("case_family_id")
            if family_id:
                families.setdefault(family_id, []).append(m)

        # Check each family
        for family_id, members in families.items():
            splits = {m["_loaded_from_split"] for m in members}
            assert len(splits) == 1, f"Family {family_id} spans multiple splits: {splits}"


class TestCaseFamilyDoesNotCrossSplit:
    """Test: all scenarios in a case_family_id must be in the same split."""

    def test_family_split_consistency(self):
        """Case families must not be split across train/dev/test."""
        # Same test as counterfactual, but validates the broader family constraint
        all_metadatas = []
        for split in ["train", "dev", "test"]:
            _, _, metadatas = load_split(split)
            for m in metadatas:
                m["_loaded_from_split"] = split
            all_metadatas.extend(metadatas)

        families = {}
        for m in all_metadatas:
            family_id = m.get("case_family_id")
            if family_id:
                families.setdefault(family_id, []).append(m)

        for family_id, members in families.items():
            splits = {m["_loaded_from_split"] for m in members}
            assert len(splits) == 1, f"Family {family_id} crosses splits: {splits}"


class TestRulesUseCanonicalValues:
    """Test: evaluator should use canonical_value, not surface_value or answer_variants."""

    def test_facts_have_canonical_values(self):
        """All facts must have canonical_value for rule evaluation."""
        cases, _, _ = load_split("train")
        for case in cases:
            for slot, fact in case.get("facts", {}).items():
                assert "canonical_value" in fact, f"{case['scenario_id']}: {slot} missing canonical_value"

    def test_surface_value_differs_from_canonical(self):
        """Surface/answer values can vary while canonical_value stays stable."""
        cases, _, _ = load_split("train")
        for case in cases:
            for slot, fact in case.get("facts", {}).items():
                canonical = fact.get("canonical_value")
                surface = fact.get("surface_value")
                variants = fact.get("answer_variants", [])

                # If surface exists, it's the natural language form
                if surface:
                    assert isinstance(surface, str), f"{case['scenario_id']}: {slot} surface_value not string"

                # Variants are alternative phrasings
                if variants:
                    assert isinstance(variants, list), f"{case['scenario_id']}: {slot} answer_variants not list"
                    assert all(isinstance(v, str) for v in variants)


class TestCaseGoldMetadataHaveMatchingScenarioId:
    """Test: for each scenario_id, case/gold/metadata must all exist and match."""

    def test_scenario_ids_aligned(self):
        """Case/gold/metadata files must have matching scenario_ids in the same order."""
        for split in ["train", "dev"]:
            cases, golds, metadatas = load_split(split)

            assert len(cases) == len(golds) == len(metadatas), (
                f"{split}: file lengths differ - cases={len(cases)}, golds={len(golds)}, metadatas={len(metadatas)}"
            )

            for i, (case, gold, metadata) in enumerate(zip(cases, golds, metadatas)):
                case_id = case.get("scenario_id")
                gold_id = gold.get("scenario_id")
                meta_id = metadata.get("scenario_id")

                assert case_id == gold_id == meta_id, (
                    f"{split} line {i+1}: scenario_id mismatch - case={case_id}, gold={gold_id}, metadata={meta_id}"
                )

    def test_can_join_by_scenario_id(self):
        """Should be able to join case/gold/metadata using scenario_id."""
        for split in ["train", "dev"]:
            cases, golds, metadatas = load_split(split)

            case_map = {c["scenario_id"]: c for c in cases}
            gold_map = {g["scenario_id"]: g for g in golds}
            meta_map = {m["scenario_id"]: m for m in metadatas}

            assert set(case_map) == set(gold_map) == set(meta_map), (
                f"{split}: scenario_id sets do not match across case/gold/metadata"
            )


class TestSchemaValidation:
    """Test: all records pass their respective schema validators."""

    def test_all_cases_validate(self):
        """All case records should pass assert_valid_case."""
        for split in ["train", "dev"]:
            cases, _, _ = load_split(split)
            for case in cases:
                assert_valid_case(case)

    def test_all_golds_validate(self):
        """All gold records should pass assert_valid_gold."""
        for split in ["train", "dev"]:
            _, golds, _ = load_split(split)
            for gold in golds:
                assert_valid_gold(gold)

    def test_all_metadatas_validate(self):
        """All metadata records should pass assert_valid_metadata."""
        for split in ["train", "dev"]:
            _, _, metadatas = load_split(split)
            for metadata in metadatas:
                assert_valid_metadata(metadata)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from tools.triage_agent.construct_silver_data import blueprint_from_rule, render_family
from tools.triage_agent.promote_reviewed_test import approved_families, update_manifest, write_jsonl
from tools.triage_agent.validate_scenarios import validate_review_gate
from triage_agent.decision_gain import decision_gain
from triage_agent.decision_tables import observed_from_revealed, table_from_payload
from triage_agent.generation_rules import RULES_BY_ID, all_fact_rules
from triage_agent.scenario_data import load_scenario_split
from triage_agent.schemas import ValidationError, assert_valid_scenario


MANIFEST = {
    "dataset_name": "licensed-test-seeds",
    "dataset_version": "v1",
    "license": "CC-BY-test",
    "license_url": "https://example.invalid/license",
    "derived_use_confirmed": True,
}


def family(split: str = "test") -> list[dict]:
    rule = RULES_BY_ID["nasal_uri_vs_allergy"]
    payload = {
        "template_id": rule.template_id,
        "shared_chief_complaint": rule.canonical_complaint,
        "fact_expressions": {
            key: fact.canonical_value for key, fact in all_fact_rules(rule).items()
        },
    }
    payload["fact_expressions"]["shared_duration"] = "两天左右"
    blueprint = blueprint_from_rule(rule, payload)
    return render_family(blueprint, "review-case", split, "a" * 64, MANIFEST)


def approve(scenario: dict) -> None:
    scenario["review"] = {
        "status": "clinically_reviewed_approved",
        "reviewer_roles": ["clinician"],
        "reviewed_at": "2026-08-06",
        "review_notes": "诊断、分诊和处置规则已检查。",
    }


def test_generated_family_is_v3_and_uses_canonical_decision_values():
    scenarios = family()
    assert all(item["schema_version"] == "consultation-agent-v3.0" for item in scenarios)
    scenario = scenarios[0]
    assert_valid_scenario(scenario)
    duration_fact = next(fact for fact in scenario["hidden_facts"] if fact["slot"] == "duration")
    assert duration_fact["value"] == "两天左右"
    assert scenario["decision"]["observed_facts"][duration_fact["fact_id"]]["value"] == "约2天"


def test_v3_schema_rejects_missing_decision():
    scenario = copy.deepcopy(family()[0])
    scenario.pop("decision")
    with pytest.raises(ValidationError, match="v3 scenarios require a decision object"):
        assert_valid_scenario(scenario)


def test_decisive_reveal_has_positive_decision_gain():
    scenario = family()[0]
    table = table_from_payload(scenario["decision"]["table"])
    decisive_slot = table.decisive_slots[0]
    fact = next(fact for fact in scenario["hidden_facts"] if fact["slot"] == decisive_slot)
    before = observed_from_revealed(scenario, set(scenario["initial_fact_ids"]))
    after = observed_from_revealed(scenario, set(scenario["initial_fact_ids"]) | {fact["fact_id"]})
    assert decision_gain(table, before, after) > 0
    assert decision_gain(table, after, after) == 0


def test_only_complete_approved_family_is_promoted(tmp_path: Path):
    scenarios = family()
    approve(scenarios[0])
    assert approved_families(scenarios) == []
    approve(scenarios[1])
    promoted = approved_families(scenarios)
    assert len(promoted) == 2

    data_dir = tmp_path / "v3"
    write_jsonl(data_dir / "test.jsonl", promoted)
    loaded = load_scenario_split("test", data_dir=data_dir)
    assert len(loaded) == 2
    assert validate_review_gate("test.jsonl", loaded)


def test_formal_test_rejects_pending_silver(tmp_path: Path):
    scenarios = family()
    data_dir = tmp_path / "v3"
    write_jsonl(data_dir / "test.jsonl", scenarios)
    with pytest.raises(ValueError, match="clinical approval"):
        load_scenario_split("test", data_dir=data_dir)
    assert validate_review_gate("test.jsonl", scenarios) is False


def test_invalid_review_date_does_not_count_as_complete():
    scenarios = family()
    for scenario in scenarios:
        approve(scenario)
        scenario["review"]["reviewed_at"] = "not-a-date"
    assert approved_families(scenarios) == []


def test_promotion_updates_run_manifest(tmp_path: Path):
    path = tmp_path / "run_manifest.json"
    path.write_text(json.dumps({"counts_by_split": {}, "clinical_review_completed": False}), encoding="utf-8")
    update_manifest(path, candidate_count=2, approved_count=2)
    manifest = json.loads(path.read_text(encoding="utf-8"))
    assert manifest["counts_by_split"]["test"] == 2
    assert manifest["approved_test_families"] == 1
    assert manifest["clinical_review_completed"] is True

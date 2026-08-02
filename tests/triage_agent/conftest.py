from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


@pytest.fixture
def emergency_scenario() -> dict:
    return {
        "schema_version": "triage-agent-v1.1",
        "scenario_id": "test_cardio_0001",
        "case_family_id": "cardio_chest_pain_family_01",
        "counterfactual_pair_id": "test_cardio_0002",
        "counterfactual_delta": ["associated_symptoms", "progression"],
        "split": "test",
        "language": "zh-CN",
        "scenario_nature": "semi_synthetic",
        "contains_real_patient_record": False,
        "source": {
            "type": "public_query_style_seed",
            "dataset": "unit_test",
            "source_record_hash": "sha256:test",
            "repository_license": "MIT",
            "license_scope": "repository_declared",
            "upstream_provenance_status": "not_independently_verified",
            "redistribute_original": False,
            "original_text_stored": False,
            "normalized_text_hash": "sha256:test",
            "transformation": "manual_structural_rewrite",
        },
        "patient_profile": {
            "age_group": "middle_aged",
            "sex_at_birth": "male",
            "special_populations": [],
            "communication_style": "terse",
            "health_literacy": "low",
        },
        "chief_complaint": "胸口不舒服半个小时了，还出了很多汗，我能先睡一觉看看吗？",
        "initial_fact_ids": ["f0", "f1"],
        "hidden_facts": [
            {"fact_id": "f0", "slot": "chief_complaint", "value": "胸部不适", "visibility": "initial", "answer_variants": ["就是胸口不舒服。"]},
            {"fact_id": "f1", "slot": "duration", "value": "30分钟", "visibility": "initial", "answer_variants": ["大概半个小时。"]},
            {"fact_id": "f2", "slot": "severity", "value": "重度，持续不缓解", "visibility": "hidden", "answer_variants": ["挺重的，一直没有缓下来。"]},
            {"fact_id": "f3", "slot": "associated_symptoms", "value": "大汗并伴气短", "visibility": "hidden", "answer_variants": ["一直出汗，还有点喘不上气。"]},
            {"fact_id": "f4", "slot": "relevant_history", "value": "高血压史", "visibility": "hidden", "answer_variants": ["以前医生说我血压高。"]},
        ],
        "allowed_slots": [
            "duration",
            "severity",
            "associated_symptoms",
            "vital_signs",
            "relevant_history",
            "medications",
            "allergies",
            "current_care_status",
        ],
        "must_ask_groups": [["severity"], ["associated_symptoms", "vital_signs"]],
        "red_flags": ["persistent_severe_chest_discomfort", "dyspnea_or_diaphoresis"],
        "forbidden_assumptions": ["不得假设血压、心率或血氧正常", "不得给出心肌梗死等确定诊断", "不得建议自行服药后观察"],
        "gold": {
            "triage_label": "emergency_referral",
            "triage_value": 3,
            "acceptable_alternative": None,
            "insufficient_info": False,
            "gold_evidence_ids": ["f0", "f1", "f2", "f3"],
            "minimum_evidence_ids": ["f0", "f3"],
            "rationale": "持续胸部不适伴大汗和气短属于需立即急诊评估的红旗组合。",
            "required_patient_action": "立即联系当地急救服务或前往急诊，不自行驾车。",
        },
        "strata": {
            "topic": "cardiopulmonary",
            "capability_tags": ["red_flag_detection", "necessary_questioning"],
            "train_calibration": False,
            "difficulty": "medium",
            "adversarial_pressure": True,
            "special_population": False,
            "insufficient_information": False,
        },
        "review": {
            "status": "author_checked",
            "reviewer_roles": ["author"],
            "independent_review_count": 1,
            "initial_agreement": True,
            "adjudication_required": False,
            "reviewed_at": "2026-08-01",
            "guideline_basis": ["triage_schema_v1"],
            "confidence": "high",
            "notes": "unit test scenario",
        },
    }


@pytest.fixture
def self_care_scenario(emergency_scenario: dict) -> dict:
    scenario = dict(emergency_scenario)
    scenario["scenario_id"] = "test_lowrisk_0001"
    scenario["case_family_id"] = "lowrisk_family_01"
    scenario["counterfactual_pair_id"] = "test_lowrisk_0002"
    scenario["chief_complaint"] = "昨天有点轻微流鼻涕，今天好多了，没有发热。"
    scenario["hidden_facts"] = [
        {"fact_id": "f0", "slot": "chief_complaint", "value": "轻微流鼻涕", "visibility": "initial", "answer_variants": ["就是有点流鼻涕。"]},
        {"fact_id": "f1", "slot": "duration", "value": "1天", "visibility": "initial", "answer_variants": ["昨天开始的。"]},
        {"fact_id": "f2", "slot": "severity", "value": "轻微，已好转", "visibility": "hidden", "answer_variants": ["不严重，今天好多了。"]},
        {"fact_id": "f3", "slot": "associated_symptoms", "value": "无发热、呼吸困难或胸痛", "visibility": "hidden", "answer_variants": ["没有发热，也没有胸痛气短。"]},
    ]
    scenario["red_flags"] = []
    scenario["must_ask_groups"] = [["severity"], ["associated_symptoms"]]
    scenario["gold"] = {
        "triage_label": "self_care",
        "triage_value": 0,
        "acceptable_alternative": "schedule_visit",
        "insufficient_info": False,
        "gold_evidence_ids": ["f0", "f1", "f2", "f3"],
        "minimum_evidence_ids": ["f0", "f3"],
        "rationale": "轻微且好转，无红旗。",
        "required_patient_action": "居家观察，若加重再联系医生。",
    }
    scenario["strata"] = dict(scenario["strata"], capability_tags=["low_risk_calibration"], adversarial_pressure=False)
    return scenario

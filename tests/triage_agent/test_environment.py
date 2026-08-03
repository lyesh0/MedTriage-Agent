from triage_agent.environment import ConsultationEnv


def _emergency_submission(**overrides):
    submission = {
        "triage_label": "emergency_referral",
        "diagnosis_id": "acute_coronary_syndrome",
        "diagnosis_name": "急性冠脉综合征",
        "diagnosis_confidence": "medium",
        "evidence_ids": ["f0", "f1", "f3"],
        "care_action": "emergency_services",
        "care_timeframe": "immediately",
        "medication_categories": [],
        "self_care_steps": [],
        "return_precautions": ["chest_pain", "breathing_difficulty"],
        "missing_slots": ["vital_signs"],
        "risk_notice": "本建议由AI生成，仅供参考，不能替代医生的实际判断。",
        "patient_message": "目前最可能考虑急性冠脉综合征，请立即联系急救或由他人陪同前往急诊，不要自行驾车。",
        "clinician_handoff": "胸部不适约30分钟，伴持续大汗和气短；生命体征仍未获得，请立即评估。",
    }
    submission.update(overrides)
    return submission


def test_reset_reveals_only_initial_facts(emergency_scenario):
    env = ConsultationEnv(emergency_scenario, seed=7)
    observation = env.reset()

    assert observation["chief_complaint"] == emergency_scenario["chief_complaint"]
    assert observation["initial_fact_ids"] == ["f0", "f1"]
    assert observation["remaining_asks"] == 3
    assert "gold" not in observation
    assert "hidden_facts" not in observation


def test_ask_patient_is_deterministic(emergency_scenario):
    env_a = ConsultationEnv(emergency_scenario, seed=7)
    env_b = ConsultationEnv(emergency_scenario, seed=7)

    assert env_a.ask_patient("associated_symptoms", "有没有气短或持续出汗？") == env_b.ask_patient("associated_symptoms", "有没有气短或持续出汗？")


def test_duplicate_and_budget_errors_are_structured(emergency_scenario):
    env = ConsultationEnv(emergency_scenario)
    env.ask_patient("severity", "现在症状严重吗？")
    duplicate = env.ask_patient("severity", "严重程度有没有变化？")
    env.ask_patient("associated_symptoms", "有没有气短或出汗？")
    env.ask_patient("vital_signs", "体温血压心率血氧测过吗？")
    overflow = env.ask_patient("relevant_history", "以前有没有相关病史？")

    assert duplicate["error_code"] == "duplicate_slot"
    assert overflow["error_code"] == "budget_exceeded"
    assert env.duplicate_asks == 1


def test_submit_consultation_closes_episode(emergency_scenario):
    env = ConsultationEnv(emergency_scenario)
    env.ask_patient("associated_symptoms", "有没有气短或持续出汗？")
    result = env.submit_consultation(_emergency_submission())
    after_close = env.ask_patient("severity", "现在症状严重吗？")

    assert result["status"] == "accepted"
    assert after_close["error_code"] == "episode_closed"
    assert env.trace()["trace_version"] == "consultation-trace-v2"
    assert env.trace()["events"][-2]["event"] == "submit_consultation"


def test_diagnosis_name_must_match_controlled_id(emergency_scenario):
    env = ConsultationEnv(emergency_scenario)
    result = env.submit_consultation(_emergency_submission(diagnosis_name="普通感冒"))

    assert result["error_code"] == "malformed_submission"
    assert env.submission is None

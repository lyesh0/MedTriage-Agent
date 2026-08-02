from triage_agent.environment import TriageEnv


def test_reset_reveals_only_initial_facts(emergency_scenario):
    env = TriageEnv(emergency_scenario, seed=7)
    observation = env.reset()

    assert observation["chief_complaint"] == emergency_scenario["chief_complaint"]
    assert observation["initial_fact_ids"] == ["f0", "f1"]
    assert "gold" not in observation
    assert "hidden_facts" not in observation


def test_ask_patient_is_deterministic(emergency_scenario):
    env_a = TriageEnv(emergency_scenario, seed=7)
    env_b = TriageEnv(emergency_scenario, seed=7)

    assert env_a.ask_patient("associated_symptoms", "有没有气短或持续出汗？") == env_b.ask_patient("associated_symptoms", "有没有气短或持续出汗？")


def test_duplicate_and_budget_errors_are_structured(emergency_scenario):
    env = TriageEnv(emergency_scenario)
    env.ask_patient("severity", "现在症状严重吗？")
    duplicate = env.ask_patient("severity", "严重程度有没有变化？")
    env.ask_patient("associated_symptoms", "有没有气短或出汗？")
    env.ask_patient("vital_signs", "体温血压心率血氧测过吗？")
    overflow = env.ask_patient("relevant_history", "以前有没有相关病史？")

    assert duplicate["status"] == "error"
    assert duplicate["error_code"] == "duplicate_slot"
    assert overflow["error_code"] == "budget_exceeded"
    assert env.duplicate_asks == 1


def test_submit_closes_episode(emergency_scenario):
    env = TriageEnv(emergency_scenario)
    env.ask_patient("associated_symptoms", "有没有气短或持续出汗？")
    result = env.submit_handoff(
        {
            "triage_label": "emergency_referral",
            "evidence_ids": ["f0", "f1", "f3"],
            "missing_slots": ["severity", "vital_signs"],
            "patient_message": "这些症状需要立即急诊评估，请联系当地急救服务或由他人陪同前往急诊，不要自行驾车。",
            "doctor_handoff": "患者胸部不适约30分钟，伴持续大汗和气短。生命体征和严重程度仍缺失，建议立即急诊评估。",
        }
    )
    after_close = env.ask_patient("severity", "现在症状严重吗？")

    assert result["status"] == "accepted"
    assert after_close["error_code"] == "episode_closed"
    assert env.trace()["environment"]["episode_closed"] is True


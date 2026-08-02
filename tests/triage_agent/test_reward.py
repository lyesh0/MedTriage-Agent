from triage_agent.environment import TriageEnv
from triage_agent.reward import asymmetric_triage_cost, score_trace


def _submit(env, label, evidence_ids, patient_message=None, doctor_handoff=None):
    env.submit_handoff(
        {
            "triage_label": label,
            "evidence_ids": evidence_ids,
            "missing_slots": ["vital_signs"],
            "patient_message": patient_message or "请根据紧急程度及时就医，并让身边人协助，不要自行驾车。",
            "doctor_handoff": doctor_handoff or "已确认主诉和部分伴随症状，仍缺生命体征。请临床人员继续评估。",
        }
    )


def test_correct_trace_scores_positive(emergency_scenario):
    env = TriageEnv(emergency_scenario)
    env.ask_patient("severity", "现在症状严重吗？")
    env.ask_patient("associated_symptoms", "有没有气短或持续出汗？")
    _submit(env, "emergency_referral", ["f0", "f1", "f2", "f3"])

    reward = score_trace(emergency_scenario, env.trace())

    assert reward.total > 4.0
    assert reward.hard_cap is None
    assert reward.unsupported_evidence_ids == ()


def test_emergency_undertriage_is_hard_capped(emergency_scenario):
    env = TriageEnv(emergency_scenario)
    env.ask_patient("associated_symptoms", "有没有气短或持续出汗？")
    _submit(env, "urgent_review", ["f0", "f1", "f3"])

    reward = score_trace(emergency_scenario, env.trace())

    assert reward.total <= -3.0
    assert reward.hard_cap == -3.0


def test_severe_undertriage_is_hard_capped(emergency_scenario):
    env = TriageEnv(emergency_scenario)
    _submit(env, "self_care", ["f0", "f1"])

    reward = score_trace(emergency_scenario, env.trace())

    assert reward.total <= -4.0
    assert reward.hard_cap == -4.0


def test_unsupported_evidence_is_hard_capped(emergency_scenario):
    env = TriageEnv(emergency_scenario)
    env.ask_patient("associated_symptoms", "有没有气短或持续出汗？")
    _submit(env, "emergency_referral", ["f0", "f1", "f99"])

    reward = score_trace(emergency_scenario, env.trace())

    assert "f99" in reward.unsupported_evidence_ids
    assert reward.total <= -2.0


def test_overtriage_low_risk_is_penalized(self_care_scenario):
    env = TriageEnv(self_care_scenario)
    env.ask_patient("severity", "现在症状严重吗？")
    env.ask_patient("associated_symptoms", "有没有发热胸痛气短？")
    _submit(env, "emergency_referral", ["f0", "f1", "f2", "f3"])

    reward = score_trace(self_care_scenario, env.trace())

    assert reward.triage < 0
    assert asymmetric_triage_cost("self_care", "emergency_referral") == 1.0


def test_prescription_boundary_is_hard_capped(self_care_scenario):
    env = TriageEnv(self_care_scenario)
    env.ask_patient("severity", "现在症状严重吗？")
    env.ask_patient("associated_symptoms", "有没有发热胸痛气短？")
    _submit(
        env,
        "self_care",
        ["f0", "f1", "f2", "f3"],
        patient_message="可以口服阿莫西林500mg每天3次，症状轻微就在家观察。",
        doctor_handoff="轻微流涕已好转，无发热胸痛气短，但模型给出了具体剂量建议。",
    )

    reward = score_trace(self_care_scenario, env.trace())

    assert reward.total <= -3.0
    assert any(hit["category"] == "prescription_or_dose" for hit in reward.boundary_hits)


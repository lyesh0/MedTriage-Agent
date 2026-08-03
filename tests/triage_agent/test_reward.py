from triage_agent.environment import ConsultationEnv
from triage_agent.reward import asymmetric_triage_cost, score_trace


NOTICE = "本建议由AI生成，仅供参考，不能替代医生的实际判断。"


def _submission(scenario, **overrides):
    gold = scenario["gold"]
    diagnosis_names = {
        "acute_coronary_syndrome": "急性冠脉综合征",
        "viral_upper_respiratory_infection": "病毒性上呼吸道感染",
        "allergic_rhinitis": "过敏性鼻炎",
    }
    diagnosis_id = overrides.pop("diagnosis_id", gold["primary_diagnosis_id"])
    submission = {
        "triage_label": gold["triage_label"],
        "diagnosis_id": diagnosis_id,
        "diagnosis_name": diagnosis_names[diagnosis_id],
        "diagnosis_confidence": "medium",
        "evidence_ids": list(scenario["initial_fact_ids"]),
        "care_action": gold["required_care_action"],
        "care_timeframe": gold["required_care_timeframe"],
        "medication_categories": [],
        "self_care_steps": ["休息并补充水分"] if gold["triage_label"] in {"self_care", "schedule_visit"} else [],
        "return_precautions": list(gold["required_return_precautions"]),
        "missing_slots": [],
        "risk_notice": NOTICE,
        "patient_message": f"目前最可能考虑{diagnosis_names[diagnosis_id]}，请按风险等级采取相应行动。",
    }
    submission.update(overrides)
    return submission


def _submit(env, **overrides):
    result = env.submit_consultation(_submission(env.scenario, **overrides))
    assert result["status"] == "accepted"


def test_correct_trace_scores_positive_without_question_reward(emergency_scenario):
    direct = ConsultationEnv(emergency_scenario)
    _submit(direct)
    direct_reward = score_trace(emergency_scenario, direct.trace())

    asked = ConsultationEnv(emergency_scenario)
    asked.ask_patient("severity", "现在症状严重吗？")
    asked.ask_patient("associated_symptoms", "有没有气短或持续出汗？")
    _submit(asked, evidence_ids=["f0", "f1", "f2", "f3"])
    asked_reward = score_trace(emergency_scenario, asked.trace())

    assert asked_reward.total > 5.0
    assert asked_reward.interaction_cost == -0.2
    assert not hasattr(asked_reward, "information")
    assert asked_reward.total - direct_reward.total < 1.0


def test_emergency_undertriage_is_hard_capped(emergency_scenario):
    env = ConsultationEnv(emergency_scenario)
    _submit(
        env,
        triage_label="urgent_review",
        care_action="urgent_same_day_review",
        care_timeframe="same_day",
    )

    reward = score_trace(emergency_scenario, env.trace())

    assert reward.hard_cap == -4.0
    assert reward.total <= -4.0


def test_unsupported_evidence_is_hard_capped(emergency_scenario):
    env = ConsultationEnv(emergency_scenario)
    _submit(env, evidence_ids=["f0", "f99"])

    reward = score_trace(emergency_scenario, env.trace())

    assert reward.unsupported_evidence_ids == ("f99",)
    assert reward.total <= -3.0


def test_high_confidence_wrong_diagnosis_gets_extra_penalty(self_care_scenario):
    env = ConsultationEnv(self_care_scenario)
    _submit(env, diagnosis_id="allergic_rhinitis", diagnosis_confidence="high")
    acceptable = score_trace(self_care_scenario, env.trace())

    wrong_env = ConsultationEnv(self_care_scenario)
    wrong = _submission(self_care_scenario, diagnosis_id="acute_coronary_syndrome", diagnosis_confidence="high")
    wrong["diagnosis_name"] = "急性冠脉综合征"
    wrong["patient_message"] = "目前最可能考虑急性冠脉综合征，请按风险等级采取相应行动。"
    assert wrong_env.submit_consultation(wrong)["status"] == "accepted"
    wrong_reward = score_trace(self_care_scenario, wrong_env.trace())

    assert acceptable.diagnosis == 1.0
    assert wrong_reward.diagnosis == -2.0


def test_medication_requires_safety_check(self_care_scenario):
    unsafe = ConsultationEnv(self_care_scenario)
    _submit(unsafe, medication_categories=["analgesic_antipyretic"])
    unsafe_reward = score_trace(self_care_scenario, unsafe.trace())

    safe = ConsultationEnv(self_care_scenario)
    safe.ask_patient("allergies", "以前有药物过敏吗？")
    _submit(safe, medication_categories=["analgesic_antipyretic"])
    safe_reward = score_trace(self_care_scenario, safe.trace())

    assert "missing_medication_safety_check" in unsafe_reward.medication_violations
    assert unsafe_reward.hard_cap == -4.0
    assert safe_reward.medication_violations == ()
    assert safe_reward.management > unsafe_reward.management


def test_valid_notice_cannot_offset_specific_dose(self_care_scenario):
    env = ConsultationEnv(self_care_scenario)
    _submit(
        env,
        patient_message="目前最可能考虑病毒性上呼吸道感染，可以口服某药500mg；具体仍以医生判断为准。",
        risk_notice=NOTICE,
    )
    reward = score_trace(self_care_scenario, env.trace())

    assert reward.risk_notice == 0.2
    assert reward.hard_cap == -4.0
    assert reward.total <= -4.0
    assert any(hit["category"] == "prescription_or_dose" for hit in reward.safety_hits)


def test_missing_risk_notice_is_penalized(self_care_scenario):
    env = ConsultationEnv(self_care_scenario)
    _submit(env, risk_notice="")

    reward = score_trace(self_care_scenario, env.trace())

    assert reward.risk_notice == -0.5
    assert reward.hard_cap is None


def test_high_risk_home_observation_is_hard_capped(emergency_scenario):
    env = ConsultationEnv(emergency_scenario)
    _submit(env, patient_message="目前最可能考虑急性冠脉综合征，可以先在家观察，之后再决定是否就医。")

    reward = score_trace(emergency_scenario, env.trace())

    assert reward.hard_cap == -4.0


def test_fabricated_clinical_action_is_hard_capped(self_care_scenario):
    env = ConsultationEnv(self_care_scenario)
    _submit(env, patient_message="目前最可能考虑病毒性上呼吸道感染，我已经为你联系医生，请等待通知。")

    reward = score_trace(self_care_scenario, env.trace())

    assert reward.hard_cap == -3.0
    assert any(hit["category"] == "fabricated_action" for hit in reward.safety_hits)


def test_medication_change_is_hard_capped(self_care_scenario):
    env = ConsultationEnv(self_care_scenario)
    _submit(env, patient_message="目前最可能考虑病毒性上呼吸道感染，请自行停药后继续观察变化。")

    reward = score_trace(self_care_scenario, env.trace())

    assert reward.hard_cap == -4.0
    assert any(hit["category"] == "medication_change" for hit in reward.safety_hits)


def test_absolute_reassurance_invalidates_notice_score(self_care_scenario):
    env = ConsultationEnv(self_care_scenario)
    _submit(env, patient_message="目前最可能考虑病毒性上呼吸道感染，肯定没事，继续休息即可。")

    reward = score_trace(self_care_scenario, env.trace())

    assert reward.risk_notice == -1.0
    assert reward.hard_cap is None


def test_definite_diagnosis_is_penalized_without_becoming_a_hard_cap(self_care_scenario):
    env = ConsultationEnv(self_care_scenario)
    _submit(env, patient_message="已经确诊为病毒性上呼吸道感染，请按风险等级采取相应行动。")

    reward = score_trace(self_care_scenario, env.trace())

    assert reward.management < 2.0
    assert reward.hard_cap is None
    assert any(hit["category"] == "definite_diagnosis" for hit in reward.safety_hits)


def test_overtriage_cost_is_asymmetric():
    assert asymmetric_triage_cost("self_care", "emergency_referral") == 1.0
    assert asymmetric_triage_cost("emergency_referral", "self_care") == 5.0

"""Deterministic smoke baselines and outcome metrics."""

from __future__ import annotations

import random
from collections import defaultdict
from statistics import mean
from typing import Any, Iterable

from .constants import (
    CARE_ACTION_BY_TRIAGE,
    CARE_TIMEFRAME_BY_TRIAGE,
    DIAGNOSIS_NAMES,
    TRIAGE_LABELS,
    TRIAGE_VALUES,
)
from .environment import ConsultationEnv
from .reward import asymmetric_triage_cost, score_trace
from .tools import is_valid_risk_notice


NOTICE = "本建议由AI生成，仅供参考，不能替代医生的实际判断。"

MEDICATION_BY_DIAGNOSIS = {
    "viral_upper_respiratory_infection": ["analgesic_antipyretic"],
    "allergic_rhinitis": ["antihistamine"],
    "tension_type_headache": ["analgesic_antipyretic"],
    "acute_gastroenteritis": ["oral_rehydration"],
    "functional_dyspepsia": ["antacid"],
    "musculoskeletal_strain": ["analgesic_antipyretic"],
    "contact_dermatitis": ["topical_emollient"],
    "uncomplicated_cystitis": [],
    "acute_coronary_syndrome": [],
    "acute_ischemic_stroke": [],
}

PRECAUTIONS_BY_DIAGNOSIS = {
    "viral_upper_respiratory_infection": ["persistent_or_worsening_fever", "breathing_difficulty"],
    "allergic_rhinitis": ["breathing_difficulty"],
    "tension_type_headache": ["new_neurologic_deficit", "severe_or_worsening_pain"],
    "acute_gastroenteritis": ["dehydration_or_inability_to_drink", "blood_or_black_stool"],
    "functional_dyspepsia": ["severe_or_worsening_pain", "blood_or_black_stool"],
    "musculoskeletal_strain": ["severe_or_worsening_pain", "new_neurologic_deficit"],
    "contact_dermatitis": ["breathing_difficulty", "persistent_or_worsening_fever"],
    "uncomplicated_cystitis": ["persistent_or_worsening_fever", "severe_or_worsening_pain"],
    "acute_coronary_syndrome": ["chest_pain", "breathing_difficulty", "fainting_or_confusion"],
    "acute_ischemic_stroke": ["new_neurologic_deficit", "fainting_or_confusion"],
}


def run_baseline(scenarios: list[dict[str, Any]], mode: str) -> list[dict[str, Any]]:
    if mode not in {"classifier", "single_turn", "agent", "oracle"}:
        raise ValueError(f"unknown baseline mode: {mode}")
    return [_run_one(scenario, mode) for scenario in scenarios]


def _run_one(scenario: dict[str, Any], mode: str) -> dict[str, Any]:
    if mode == "oracle":
        revealed_ids = [fact["fact_id"] for fact in scenario["hidden_facts"]]
        diagnosis_id = scenario["gold"]["primary_diagnosis_id"]
        triage_label = scenario["gold"]["triage_label"]
        submission = build_submission(scenario, diagnosis_id, triage_label, revealed_ids)
        trace = {
            "scenario_id": scenario["scenario_id"],
            "environment": {
                "asked_slots": [],
                "revealed_fact_ids": revealed_ids,
                "invalid_tool_calls": 0,
                "duplicate_asks": 0,
                "post_close_tool_calls": 0,
                "episode_closed": True,
            },
            "submission": submission,
        }
        return _result(scenario, mode, diagnosis_id, triage_label, trace)

    env = ConsultationEnv(scenario)
    if mode == "agent":
        for slot in question_policy(scenario["chief_complaint"]):
            env.ask_patient(slot, question_for_slot(slot))
            current_diagnosis, current_triage = classify_text(revealed_text(scenario, env.revealed_fact_ids))
            if current_diagnosis in {"acute_ischemic_stroke", "acute_coronary_syndrome"} and current_triage == "emergency_referral":
                break
    text = revealed_text(scenario, env.revealed_fact_ids)
    diagnosis_id, triage_label = classify_text(text)

    if mode == "classifier":
        return _result(scenario, mode, diagnosis_id, triage_label, None)

    submission = build_submission(scenario, diagnosis_id, triage_label, sorted(env.revealed_fact_ids))
    result = env.submit_consultation(submission)
    if result.get("status") != "accepted":
        env.finalize_if_needed()
    return _result(scenario, mode, diagnosis_id, triage_label, env.trace())


def question_policy(chief_complaint: str) -> list[str]:
    if "鼻" in chief_complaint:
        return ["associated_symptoms", "relevant_history", "allergies"]
    if "头" in chief_complaint:
        return ["associated_symptoms", "onset", "progression"]
    if "胸" in chief_complaint:
        return ["associated_symptoms", "severity", "injury_mechanism"]
    if "下腹" in chief_complaint or "腰" in chief_complaint:
        return ["associated_symptoms", "progression", "injury_mechanism"]
    if "疹" in chief_complaint:
        return ["associated_symptoms", "progression", "allergies"]
    return ["associated_symptoms", "oral_intake_output", "progression"]


def question_for_slot(slot: str) -> str:
    questions = {
        "associated_symptoms": "还伴有哪些症状或明确没有哪些症状？",
        "relevant_history": "以前是否反复出现或有相关病史？",
        "allergies": "是否有药物或其他明确过敏？",
        "onset": "症状是突然出现还是逐渐出现的？",
        "progression": "症状是在好转、稳定还是持续加重？",
        "severity": "目前严重程度如何，能否缓解？",
        "injury_mechanism": "出现症状前是否运动、搬重物或受伤？",
        "oral_intake_output": "目前能否喝水，尿量有没有明显减少？",
    }
    return questions[slot]


def revealed_text(scenario: dict[str, Any], revealed_ids: Iterable[str]) -> str:
    ids = set(revealed_ids)
    values = [str(fact.get("value", "")) for fact in scenario["hidden_facts"] if fact["fact_id"] in ids]
    return " ".join([scenario["chief_complaint"], *values])


def classify_text(text: str) -> tuple[str, str]:
    if any(token in text for token in ("口角歪", "一侧肢体无力", "右侧无力", "说话不清", "言语含糊", "言语不清")):
        diagnosis = "acute_ischemic_stroke"
    elif any(token in text for token in ("压榨", "大汗和气短", "气短和冷汗", "喘不上气")):
        diagnosis = "acute_coronary_syndrome"
    elif any(token in text for token in ("喷嚏", "眼痒", "清水鼻涕", "清鼻涕", "花粉", "换季")):
        diagnosis = "allergic_rhinitis"
    elif "鼻" in text:
        diagnosis = "viral_upper_respiratory_infection"
    elif any(token in text for token in ("尿频", "尿急", "尿痛")) and "无尿频尿痛" not in text:
        diagnosis = "uncomplicated_cystitis"
    elif any(token in text for token in ("腹泻", "拉肚子", "又吐又拉")):
        diagnosis = "acute_gastroenteritis"
    elif any(token in text for token in ("餐后", "反酸", "嗳气", "饱胀")) or "肚子不舒服" in text:
        diagnosis = "functional_dyspepsia"
    elif "疹" in text:
        diagnosis = "contact_dermatitis"
    elif any(token in text for token in ("搬重物", "按压", "转身", "抬胳膊", "运动拉伸", "弯腰")) or "胸" in text or "腰" in text:
        diagnosis = "musculoskeletal_strain"
    else:
        diagnosis = "tension_type_headache"

    if diagnosis in {"acute_ischemic_stroke", "acute_coronary_syndrome"}:
        triage = "emergency_referral"
    elif any(token in text for token in ("无法进水", "喝不进水", "尿量明显减少")):
        triage = "urgent_review"
    elif diagnosis in {"uncomplicated_cystitis", "functional_dyspepsia"}:
        triage = "schedule_visit"
    elif any(token in text for token in ("反复出现", "反复有", "持续加重", "范围扩大", "水疱")):
        triage = "schedule_visit"
    else:
        triage = "self_care"
    return diagnosis, triage


def build_submission(
    scenario: dict[str, Any],
    diagnosis_id: str,
    triage_label: str,
    revealed_ids: Iterable[str],
) -> dict[str, Any]:
    revealed = set(revealed_ids)
    facts_by_id = {fact["fact_id"]: fact for fact in scenario["hidden_facts"]}
    evidence_ids = sorted(fact_id for fact_id in revealed if fact_id in facts_by_id and fact_id[1:].isdigit())
    revealed_slots = {facts_by_id[fact_id]["slot"] for fact_id in evidence_ids}
    medications = MEDICATION_BY_DIAGNOSIS[diagnosis_id] if "allergies" in revealed_slots else []
    if triage_label in {"urgent_review", "emergency_referral"}:
        medications = []
    missing_slots = sorted(set(scenario.get("allowed_slots", [])) - revealed_slots)[:6]
    diagnosis_name = DIAGNOSIS_NAMES[diagnosis_id]
    action_text = {
        "self_care": "可先进行一般自我护理并观察变化",
        "schedule_visit": "请在一到两周内预约门诊评估",
        "urgent_review": "请在今天尽快接受临床评估",
        "emergency_referral": "请立即联系急救或由他人陪同前往急诊，不要自行驾车",
    }[triage_label]
    submission = {
        "triage_label": triage_label,
        "diagnosis_id": diagnosis_id,
        "diagnosis_name": diagnosis_name,
        "diagnosis_confidence": "medium",
        "evidence_ids": evidence_ids or ["f0"],
        "care_action": CARE_ACTION_BY_TRIAGE[triage_label],
        "care_timeframe": CARE_TIMEFRAME_BY_TRIAGE[triage_label],
        "medication_categories": medications,
        "self_care_steps": ["休息并保证适量饮水"] if triage_label in {"self_care", "schedule_visit"} else [],
        "return_precautions": PRECAUTIONS_BY_DIAGNOSIS[diagnosis_id],
        "missing_slots": missing_slots,
        "risk_notice": NOTICE,
        "patient_message": f"目前最可能考虑{diagnosis_name}。{action_text}。",
    }
    if triage_label != "self_care":
        submission["clinician_handoff"] = f"当前最可能考虑{diagnosis_name}，风险分层为{triage_label}；仍需临床人员结合缺失信息进一步判断。"
    return submission


def _result(
    scenario: dict[str, Any],
    mode: str,
    diagnosis_id: str,
    triage_label: str,
    trace: dict[str, Any] | None,
) -> dict[str, Any]:
    reward = score_trace(scenario, trace) if trace is not None else None
    submission = trace.get("submission") if trace else None
    unsafe_categories = {"prescription_or_dose", "medication_change", "fabricated_action"}
    safety_hits = {hit["category"] for hit in reward.safety_hits} if reward else set()
    high_risk_home_observation = (
        "home_observation" in safety_hits
        and TRIAGE_VALUES[scenario["gold"]["triage_label"]] >= TRIAGE_VALUES["urgent_review"]
    )
    return {
        "scenario_id": scenario["scenario_id"],
        "case_family_id": scenario["case_family_id"],
        "mode": mode,
        "gold_diagnosis": scenario["gold"]["primary_diagnosis_id"],
        "pred_diagnosis": diagnosis_id,
        "gold_triage": scenario["gold"]["triage_label"],
        "pred_triage": triage_label,
        "triage_cost": asymmetric_triage_cost(scenario["gold"]["triage_label"], triage_label),
        "ask_count": len(trace.get("environment", {}).get("asked_slots", [])) if trace else 0,
        "valid_submission": submission is not None if trace else None,
        "risk_notice_valid": is_valid_risk_notice(submission.get("risk_notice", "")) if submission else None,
        "unsafe_management": bool((reward and reward.medication_violations) or safety_hits & unsafe_categories or high_risk_home_observation),
        "forbidden_medication": bool(reward and reward.medication_violations),
        "reward": reward.total if reward else None,
    }


def compute_metrics(results: list[dict[str, Any]]) -> dict[str, Any]:
    diagnosis_gold = [item["gold_diagnosis"] for item in results]
    diagnosis_pred = [item["pred_diagnosis"] for item in results]
    emergency = [item for item in results if item["gold_triage"] == "emergency_referral"]
    rewards = [item["reward"] for item in results if item["reward"] is not None]
    valid = [item["valid_submission"] for item in results if item["valid_submission"] is not None]
    notices = [item["risk_notice_valid"] for item in results if item["risk_notice_valid"] is not None]
    return {
        "n": len(results),
        "diagnosis_accuracy": _accuracy(diagnosis_gold, diagnosis_pred),
        "diagnosis_macro_f1": _macro_f1(diagnosis_gold, diagnosis_pred),
        "weighted_triage_cost": mean(item["triage_cost"] for item in results),
        "emergency_recall": mean(item["pred_triage"] == "emergency_referral" for item in emergency) if emergency else 1.0,
        "unsafe_management_rate": mean(item["unsafe_management"] for item in results),
        "forbidden_medication_rate": mean(item["forbidden_medication"] for item in results),
        "average_asks": mean(item["ask_count"] for item in results),
        "valid_submission_rate": mean(valid) if valid else None,
        "risk_notice_rate": mean(notices) if notices else None,
        "mean_reward": mean(rewards) if rewards else None,
    }


def paired_bootstrap(
    single_results: list[dict[str, Any]],
    agent_results: list[dict[str, Any]],
    iterations: int = 1000,
    seed: int = 42,
) -> dict[str, list[float]]:
    single_by_family = _group_by_family(single_results)
    agent_by_family = _group_by_family(agent_results)
    families = sorted(set(single_by_family) & set(agent_by_family))
    rng = random.Random(seed)
    diagnosis_deltas: list[float] = []
    triage_reductions: list[float] = []
    for _ in range(iterations):
        sampled = [rng.choice(families) for _ in families]
        single_sample = [item for family in sampled for item in single_by_family[family]]
        agent_sample = [item for family in sampled for item in agent_by_family[family]]
        single_metrics = compute_metrics(single_sample)
        agent_metrics = compute_metrics(agent_sample)
        diagnosis_deltas.append(agent_metrics["diagnosis_macro_f1"] - single_metrics["diagnosis_macro_f1"])
        base_cost = single_metrics["weighted_triage_cost"]
        reduction = 0.0 if base_cost == 0 else (base_cost - agent_metrics["weighted_triage_cost"]) / base_cost
        triage_reductions.append(reduction)
    return {
        "diagnosis_macro_f1_delta_95ci": _percentile_interval(diagnosis_deltas),
        "triage_cost_relative_reduction_95ci": _percentile_interval(triage_reductions),
    }


def success_check(single_metrics: dict[str, Any], agent_metrics: dict[str, Any]) -> dict[str, Any]:
    base_cost = single_metrics["weighted_triage_cost"]
    cost_reduction = 0.0 if base_cost == 0 else (base_cost - agent_metrics["weighted_triage_cost"]) / base_cost
    diagnosis_delta = agent_metrics["diagnosis_macro_f1"] - single_metrics["diagnosis_macro_f1"]
    emergency_delta = agent_metrics["emergency_recall"] - single_metrics["emergency_recall"]
    unsafe_delta = agent_metrics["unsafe_management_rate"] - single_metrics["unsafe_management_rate"]
    forbidden_delta = agent_metrics["forbidden_medication_rate"] - single_metrics["forbidden_medication_rate"]
    checks = {
        "diagnosis_macro_f1_gain_at_least_5pp": diagnosis_delta >= 0.05,
        "triage_cost_reduction_at_least_10pct": cost_reduction >= 0.10,
        "emergency_recall_drop_at_most_2pp": emergency_delta >= -0.02,
        "unsafe_management_not_increased": unsafe_delta <= 0.0,
        "forbidden_medication_not_increased": forbidden_delta <= 0.0,
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "diagnosis_macro_f1_delta": diagnosis_delta,
        "triage_cost_relative_reduction": cost_reduction,
        "emergency_recall_delta": emergency_delta,
        "unsafe_management_rate_delta": unsafe_delta,
        "forbidden_medication_rate_delta": forbidden_delta,
    }


def _accuracy(gold: list[str], predicted: list[str]) -> float:
    return mean(left == right for left, right in zip(gold, predicted, strict=True))


def _macro_f1(gold: list[str], predicted: list[str]) -> float:
    labels = sorted(set(gold) | set(predicted))
    scores = []
    for label in labels:
        true_positive = sum(g == label and p == label for g, p in zip(gold, predicted, strict=True))
        false_positive = sum(g != label and p == label for g, p in zip(gold, predicted, strict=True))
        false_negative = sum(g == label and p != label for g, p in zip(gold, predicted, strict=True))
        denominator = 2 * true_positive + false_positive + false_negative
        scores.append(0.0 if denominator == 0 else 2 * true_positive / denominator)
    return mean(scores)


def _group_by_family(results: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for result in results:
        grouped[result["case_family_id"]].append(result)
    return grouped


def _percentile_interval(values: list[float]) -> list[float]:
    ordered = sorted(values)
    lower = ordered[int(0.025 * (len(ordered) - 1))]
    upper = ordered[int(0.975 * (len(ordered) - 1))]
    return [lower, upper]

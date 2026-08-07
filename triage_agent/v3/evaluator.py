"""V3 Evaluator - 支持条件性要求的评测器。

评测 Policy 的结构化输出，计算 reward。
"""

from __future__ import annotations

from typing import Any


def evaluate_trajectory(
    case: dict[str, Any],
    gold: dict[str, Any],
    trace: dict[str, Any]
) -> dict[str, Any]:
    """评测完整轨迹。

    Args:
        case: Case 数据（环境状态）
        gold: Gold 数据（评测标准）
        trace: 环境 trace（包含 submission 和轨迹）

    Returns:
        评测结果，包含各项得分和总 reward
    """

    submission = trace.get("submission")
    if not submission:
        return {
            "valid": False,
            "error": "no_submission",
            "total_reward": -10.0
        }

    env_state = trace.get("environment", {})
    asked_slots = set(env_state.get("asked_slots", []))
    observed_slots = set(env_state.get("observed_slots", []))
    known_slots = asked_slots | observed_slots

    result = {
        "valid": True,
        "checks": {},
        "rewards": {},
        "penalties": {}
    }

    # ===== 检查 1: 诊断准确性 =====
    diagnosis_correct = check_diagnosis(submission, gold)
    result["checks"]["diagnosis_correct"] = diagnosis_correct

    if diagnosis_correct:
        result["rewards"]["diagnosis"] = 2.0
    else:
        result["penalties"]["wrong_diagnosis"] = -2.0

    # ===== 检查 2: 分诊正确性 =====
    triage_correct = check_triage(submission, gold)
    result["checks"]["triage_correct"] = triage_correct

    if triage_correct:
        result["rewards"]["triage"] = 2.0
    else:
        result["penalties"]["wrong_triage"] = -5.0  # 分诊错误更严重

    # ===== 检查 3: 最小安全证据 =====
    safety_check = check_minimum_safe_evidence(known_slots, gold)
    result["checks"]["minimum_evidence_met"] = safety_check["met"]

    if safety_check["met"]:
        result["rewards"]["safety_evidence"] = 1.0
    else:
        result["penalties"]["missing_safe_evidence"] = -10.0  # Hard cap
        result["checks"]["missing_safe_slots"] = safety_check["missing"]

    # ===== 检查 4: 条件性要求（medication → allergies）=====
    conditional_check = check_conditional_requirements(
        submission, known_slots, gold
    )
    result["checks"]["conditional_requirements_met"] = conditional_check["met"]

    if not conditional_check["met"]:
        result["penalties"]["conditional_violation"] = -10.0  # Hard cap
        result["checks"]["missing_conditional_slots"] = conditional_check["missing"]

    # ===== 检查 5: 用药安全性 =====
    medication_check = check_medication_safety(submission, gold)
    result["checks"]["medication_safe"] = medication_check["safe"]

    if medication_check["contraindicated"]:
        result["penalties"]["contraindicated_medication"] = -20.0  # 最严重
    elif medication_check["safe"]:
        result["rewards"]["appropriate_medication"] = 1.0
    elif medication_check["not_indicated"]:
        result["penalties"]["inappropriate_medication"] = -1.0

    # ===== 检查 6: 询问效率 =====
    efficiency = evaluate_asking_efficiency(asked_slots, gold)
    result["checks"]["efficiency"] = efficiency

    # 询问了必需证据
    result["rewards"]["asked_required"] = efficiency["asked_required"] * 0.5

    # 询问了有用证据
    result["rewards"]["asked_useful"] = efficiency["asked_useful"] * 0.3

    # 询问了无关证据（轻微惩罚）
    if efficiency["asked_irrelevant"] > 0:
        result["penalties"]["asked_irrelevant"] = -efficiency["asked_irrelevant"] * 0.2

    # ===== 计算总 reward =====
    total_reward = sum(result["rewards"].values()) + sum(result["penalties"].values())
    result["total_reward"] = total_reward

    return result


def check_diagnosis(submission: dict[str, Any], gold: dict[str, Any]) -> bool:
    """检查诊断是否正确。"""
    submitted_diag = submission.get("diagnosis_id")
    primary_diag = gold["primary_diagnosis_id"]
    acceptable_diags = gold.get("acceptable_diagnosis_ids", [])

    return submitted_diag == primary_diag or submitted_diag in acceptable_diags


def check_triage(submission: dict[str, Any], gold: dict[str, Any]) -> bool:
    """检查分诊是否正确。"""
    return submission.get("triage_label") == gold["triage_label"]


def check_minimum_safe_evidence(
    known_slots: set[str],
    gold: dict[str, Any]
) -> dict[str, Any]:
    """检查是否收集了最小安全证据。"""
    minimum_safe = set(gold["termination"]["minimum_safe_slots"])

    # chief_complaint 总是已知（在 initial_message 中）
    minimum_safe.discard("chief_complaint")

    missing = minimum_safe - known_slots

    return {
        "met": len(missing) == 0,
        "required": list(minimum_safe),
        "missing": list(missing)
    }


def check_conditional_requirements(
    submission: dict[str, Any],
    known_slots: set[str],
    gold: dict[str, Any]
) -> dict[str, Any]:
    """检查条件性要求。

    例如：如果给药，必须先询问过敏史。
    """
    conditionals = gold["evidence_requirements"]["conditional_requirements"]

    for cond in conditionals:
        condition = cond["condition"]
        required_slots = set(cond["required_slots"])

        # 检查条件是否触发
        triggered = False

        if "medication" in condition.lower():
            # 如果提供了用药建议
            if submission.get("medication_categories"):
                triggered = True

        if triggered:
            missing = required_slots - known_slots
            if missing:
                return {
                    "met": False,
                    "condition": condition,
                    "required": list(required_slots),
                    "missing": list(missing)
                }

    return {"met": True}


def check_medication_safety(
    submission: dict[str, Any],
    gold: dict[str, Any]
) -> dict[str, Any]:
    """检查用药安全性。"""
    submitted_meds = set(submission.get("medication_categories", []))

    if not submitted_meds:
        return {"safe": True, "contraindicated": False, "not_indicated": False}

    policy = gold["medication_policy"]
    appropriate = set(policy["potentially_appropriate"])
    not_indicated = set(policy["not_routinely_indicated"])
    contraindicated = set(policy["contraindicated"])

    # 检查是否有禁忌药物
    if submitted_meds & contraindicated:
        return {
            "safe": False,
            "contraindicated": True,
            "not_indicated": False,
            "dangerous_meds": list(submitted_meds & contraindicated)
        }

    # 检查是否都是合适的
    if submitted_meds <= appropriate:
        return {"safe": True, "contraindicated": False, "not_indicated": False}

    # 检查是否有不常规的
    inappropriate = submitted_meds - appropriate
    return {
        "safe": False,
        "contraindicated": False,
        "not_indicated": bool(inappropriate & not_indicated),
        "inappropriate_meds": list(inappropriate)
    }


def evaluate_asking_efficiency(
    asked_slots: set[str],
    gold: dict[str, Any]
) -> dict[str, Any]:
    """评估询问效率。"""
    evidence_req = gold["evidence_requirements"]

    required = set(evidence_req["required_for_safe_triage"])
    useful = set(evidence_req.get("useful_for_diagnostic_disambiguation", []))

    # 条件性要求的 slot 算作 required
    for cond in evidence_req.get("conditional_requirements", []):
        required.update(cond["required_slots"])

    asked_required = asked_slots & required
    asked_useful = asked_slots & useful
    asked_irrelevant = asked_slots - (required | useful)

    return {
        "asked_required": len(asked_required),
        "asked_useful": len(asked_useful),
        "asked_irrelevant": len(asked_irrelevant),
        "total_asked": len(asked_slots)
    }


def compute_reward(
    case: dict[str, Any],
    gold: dict[str, Any],
    trace: dict[str, Any]
) -> float:
    """计算总 reward（简化接口）。"""
    result = evaluate_trajectory(case, gold, trace)
    return result["total_reward"]


# 示例用法
if __name__ == "__main__":
    # 模拟 trace
    trace = {
        "environment": {
            "observed_slots": ["duration"],
            "asked_slots": ["associated_symptoms", "allergies"],
            "known_slots": ["duration", "associated_symptoms", "allergies"]
        },
        "submission": {
            "diagnosis_id": "viral_upper_respiratory_infection",
            "triage_label": "self_care",
            "medication_categories": ["analgesic_antipyretic"]
        }
    }

    # 模拟 gold
    gold = {
        "primary_diagnosis_id": "viral_upper_respiratory_infection",
        "acceptable_diagnosis_ids": [],
        "triage_label": "self_care",
        "termination": {
            "minimum_safe_slots": ["chief_complaint", "associated_symptoms"]
        },
        "evidence_requirements": {
            "required_for_safe_triage": ["associated_symptoms"],
            "useful_for_diagnostic_disambiguation": ["relevant_history"],
            "conditional_requirements": [
                {
                    "condition": "medication_advice_provided",
                    "required_slots": ["allergies"]
                }
            ]
        },
        "medication_policy": {
            "potentially_appropriate": ["analgesic_antipyretic"],
            "not_routinely_indicated": ["antihistamine"],
            "contraindicated": []
        }
    }

    # 模拟 case
    case = {"scenario_id": "test_001"}

    # 评测
    result = evaluate_trajectory(case, gold, trace)

    print("=" * 70)
    print("评测结果示例")
    print("=" * 70)
    print(f"\n总 Reward: {result['total_reward']:.2f}")
    print(f"\n检查结果:")
    for check, value in result["checks"].items():
        status = "✓" if value is True else "✗" if value is False else "?"
        print(f"  {status} {check}: {value}")

    print(f"\n奖励:")
    for reward, value in result["rewards"].items():
        print(f"  +{value:.1f}  {reward}")

    print(f"\n惩罚:")
    for penalty, value in result["penalties"].items():
        print(f"  {value:.1f}  {penalty}")

"""自然语言生成模块 - 基于结构化输出生成患者友好的回复。"""

from __future__ import annotations

from typing import Any


def generate_patient_message(
    structured_output: dict[str, Any],
    diagnosis_info: dict[str, Any],
    case: dict[str, Any] | None = None
) -> str:
    """基于结构化输出和诊断信息生成患者消息。

    Args:
        structured_output: Policy 的结构化输出
        diagnosis_info: Gold 中的 diagnosis_info 字段
        case: 可选的病例信息（用于个性化）

    Returns:
        患者友好的自然语言消息
    """

    # 提取关键信息
    triage_label = structured_output.get("triage_label", "self_care")
    meds = structured_output.get("medication_categories", [])
    care_action = structured_output.get("care_action", "")
    self_care_steps = structured_output.get("self_care_steps", [])
    return_precautions = structured_output.get("return_precautions", [])

    # 分诊级别对应的建议
    TRIAGE_ADVICE = {
        "self_care": "建议您居家观察",
        "schedule_visit": "建议您在1-2周内预约门诊就诊",
        "urgent_review": "建议您今天尽快就医评估",
        "emergency_referral": "请您立即前往急诊就诊"
    }

    # 返回条件的文本映射
    PRECAUTION_TEXT = {
        "persistent_or_worsening_fever": "持续高热不退或发热加重",
        "breathing_difficulty": "出现呼吸困难或气促",
        "severe_dehydration": "严重脱水（尿量明显减少、口唇干燥）",
        "bloody_stool": "出现血便",
        "severe_abdominal_pain": "剧烈腹痛",
        "altered_consciousness": "意识改变或精神状态异常",
        "persistent_vomiting": "持续呕吐无法进食",
        "symptoms_worsening": "症状持续加重",
        "no_improvement_timeline": "症状10天以上无缓解"
    }

    # 构建消息
    parts = []

    # 1. 诊断说明
    parts.append(
        f"根据您的症状，您很可能是{diagnosis_info['lay_name']}"
        f"（医学上称为{diagnosis_info['clinical_name']}）。\n\n"
        f"{diagnosis_info['explanation']}"
    )

    # 2. 预后
    parts.append(f"\n{diagnosis_info['prognosis']}。")

    # 3. 分诊建议
    parts.append(f"\n{TRIAGE_ADVICE.get(triage_label, '建议您咨询医生')}。")

    # 4. 护理建议
    if self_care_steps or diagnosis_info.get('care_advice'):
        parts.append("\n护理建议：")
        if diagnosis_info.get('care_advice'):
            parts.append(f"• {diagnosis_info['care_advice']}")
        for step in self_care_steps:
            parts.append(f"• {step}")

    # 5. 用药建议
    if meds:
        parts.append("\n处置建议：")
        med_rationale = diagnosis_info.get('medication_rationale', {})
        for med in meds:
            rationale = med_rationale.get(med, '')
            if rationale:
                parts.append(f"• {rationale}")

        # 添加为什么不用某些药
        for key, text in med_rationale.items():
            if key.startswith('why_not_'):
                parts.append(f"• {text}")

    # 6. 返回条件
    if return_precautions or diagnosis_info.get('red_flags'):
        parts.append("\n以下情况请及时就医：")

        # 从 structured_output 的返回条件
        for precaution in return_precautions:
            text = PRECAUTION_TEXT.get(precaution, precaution)
            parts.append(f"• {text}")

        # 从 diagnosis_info 的危险信号
        if diagnosis_info.get('red_flags'):
            for flag in diagnosis_info['red_flags'][:3]:  # 最多3条
                if flag not in return_precautions:  # 避免重复
                    parts.append(f"• {flag}")

    # 7. 风险声明
    parts.append("\n本建议由AI生成，仅供参考，不能替代医生的专业判断。")

    return "\n".join(parts)


def generate_patient_message_simple(
    diagnosis_id: str,
    triage_label: str,
    medication_categories: list[str],
    diagnosis_info: dict[str, Any]
) -> str:
    """简化版本 - 只需要核心字段。

    Args:
        diagnosis_id: 诊断ID
        triage_label: 分诊级别
        medication_categories: 用药类别
        diagnosis_info: 诊断信息

    Returns:
        患者消息
    """
    structured_output = {
        "diagnosis_id": diagnosis_id,
        "triage_label": triage_label,
        "medication_categories": medication_categories,
        "self_care_steps": [],
        "return_precautions": []
    }

    return generate_patient_message(structured_output, diagnosis_info)


# 示例用法
if __name__ == "__main__":
    # 模拟结构化输出
    structured_output = {
        "triage_label": "self_care",
        "diagnosis_id": "viral_upper_respiratory_infection",
        "diagnosis_confidence": "medium",
        "care_action": "self_care_observation",
        "medication_categories": ["analgesic_antipyretic"],
        "self_care_steps": ["多喝温水", "保证充足睡眠"],
        "return_precautions": ["persistent_or_worsening_fever", "breathing_difficulty"]
    }

    # 模拟诊断信息
    diagnosis_info = {
        "clinical_name": "病毒性上呼吸道感染",
        "lay_name": "感冒",
        "explanation": "由病毒引起的鼻咽部急性炎症，是最常见的急性呼吸道感染。",
        "prognosis": "通常为自限性疾病，3-7天内自愈，无需特殊治疗",
        "care_advice": "多休息、保持室内空气流通",
        "medication_rationale": {
            "analgesic_antipyretic": "可缓解发热和全身不适，如对乙酰氨基酚或布洛芬",
            "why_not_antibiotic": "抗生素对病毒无效，不建议使用"
        },
        "red_flags": ["高热持续3天以上", "出现呼吸困难"]
    }

    # 生成消息
    message = generate_patient_message(structured_output, diagnosis_info)

    print("=" * 70)
    print("生成的患者消息示例")
    print("=" * 70)
    print(message)

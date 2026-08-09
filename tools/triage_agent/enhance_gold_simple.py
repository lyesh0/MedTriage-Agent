"""直接用诊断文本库增强 gold 数据。"""

import json
import sys
from pathlib import Path

# 诊断文本库
DIAGNOSIS_TEXT_LIBRARY = {
    "viral_upper_respiratory_infection": {
        "clinical_name": "病毒性上呼吸道感染",
        "lay_name": "感冒",
        "explanation": "由病毒引起的鼻咽部急性炎症，是最常见的急性呼吸道感染。通常由鼻病毒、冠状病毒、腺病毒等引起。",
        "typical_symptoms": ["鼻塞", "流涕", "咽痛", "咳嗽", "低热"],
        "prognosis": "通常为自限性疾病，3-7天内自愈，无需特殊治疗",
        "care_advice": "多喝水、充分休息、保持室内空气流通",
        "medication_rationale": {
            "analgesic_antipyretic": "可缓解发热和全身不适，如对乙酰氨基酚或布洛芬",
            "why_not_antibiotic": "抗生素对病毒无效，不建议使用"
        },
        "red_flags": ["高热持续3天以上", "出现呼吸困难", "症状持续10天以上无缓解"]
    },

    "allergic_rhinitis": {
        "clinical_name": "过敏性鼻炎",
        "lay_name": "过敏性鼻炎",
        "explanation": "由过敏原（如花粉、尘螨、动物皮屑等）刺激引起的鼻黏膜慢性炎症反应。",
        "typical_symptoms": ["阵发性喷嚏", "大量清水样鼻涕", "鼻痒", "鼻塞"],
        "prognosis": "慢性疾病，避免接触过敏原可有效控制症状",
        "care_advice": "避免接触已知过敏原、保持室内清洁、减少户外活动",
        "medication_rationale": {
            "antihistamine": "抗组胺药物（如氯雷他定、西替利嗪）可有效缓解症状",
            "nasal_corticosteroid": "鼻用糖皮质激素适用于中重度患者"
        },
        "red_flags": ["症状严重影响生活质量", "出现哮喘症状", "药物治疗无效"]
    },

    "acute_gastroenteritis": {
        "clinical_name": "急性胃肠炎",
        "lay_name": "急性肠胃炎",
        "explanation": "由病毒、细菌或其他病原体感染引起的胃肠道急性炎症，也可由食物中毒引起。",
        "typical_symptoms": ["腹泻", "恶心", "呕吐", "腹痛", "发热"],
        "prognosis": "轻症通常2-3天内好转，重点是防止脱水",
        "care_advice": "口服补液、清淡饮食、充分休息",
        "medication_rationale": {
            "oral_rehydration": "口服补液盐预防脱水最重要",
            "probiotics": "益生菌可缩短病程",
            "why_not_antibiotic": "病毒性肠胃炎不需要抗生素"
        },
        "red_flags": ["严重脱水", "血便", "持续高热", "剧烈腹痛", "呕吐物带血"]
    },

    "functional_dyspepsia": {
        "clinical_name": "功能性消化不良",
        "lay_name": "功能性消化不良",
        "explanation": "上腹部不适或疼痛，但检查未发现器质性病变。可能与胃动力障碍、内脏高敏感性、心理因素有关。",
        "typical_symptoms": ["上腹胀痛", "早饱", "餐后饱胀", "嗳气"],
        "prognosis": "慢性病程，症状可反复，通过调整生活方式和药物可改善",
        "care_advice": "规律饮食、避免辛辣刺激、减轻压力、适度运动",
        "medication_rationale": {
            "proton_pump_inhibitor": "质子泵抑制剂可减少胃酸分泌",
            "prokinetic": "促动力药改善胃排空"
        },
        "red_flags": ["体重明显下降", "吞咽困难", "持续呕吐", "黑便"]
    }
}


def enhance_gold_data(gold_path: Path, output_path: Path):
    """增强 gold 数据，添加诊断文本。"""

    golds = []
    with open(gold_path, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                golds.append(json.loads(line))

    enhanced_count = 0
    missing_diag = set()

    for gold in golds:
        diagnosis_id = gold['primary_diagnosis_id']

        if diagnosis_id in DIAGNOSIS_TEXT_LIBRARY:
            # 添加诊断文本
            gold['diagnosis_info'] = DIAGNOSIS_TEXT_LIBRARY[diagnosis_id]
            enhanced_count += 1
            print(f"✓ {gold['scenario_id']}: 添加 {diagnosis_id} 文本")
        else:
            missing_diag.add(diagnosis_id)
            print(f"⚠ {gold['scenario_id']}: 缺少 {diagnosis_id} 文本库")

    # 写入增强后的 gold
    with open(output_path, 'w', encoding='utf-8') as f:
        for gold in golds:
            f.write(json.dumps(gold, ensure_ascii=False) + '\n')

    print(f"\n增强完成: {enhanced_count}/{len(golds)} 条")

    if missing_diag:
        print(f"\n缺少文本库的诊断: {missing_diag}")

    return enhanced_count, len(golds)


def main():
    data_dir = Path("outputs/triage_agent/v3_three_layer")

    print("=" * 70)
    print("增强 Gold 数据 - 添加诊断文本库")
    print("=" * 70)

    total_enhanced = 0
    total_records = 0

    for split in ["train", "dev"]:
        split_dir = data_dir / split
        if not split_dir.exists():
            print(f"\n跳过 {split}: 目录不存在")
            continue

        print(f"\n{'=' * 70}")
        print(f"处理 {split.upper()}")
        print(f"{'=' * 70}\n")

        gold_path = split_dir / "gold.jsonl"
        output_path = split_dir / "gold_enhanced.jsonl"

        enhanced, total = enhance_gold_data(gold_path, output_path)
        total_enhanced += enhanced
        total_records += total

        print(f"\n输出: {output_path}")

    print(f"\n{'=' * 70}")
    print(f"✅ 完成！总计: {total_enhanced}/{total_records} 条增强")
    print("=" * 70)
    print("\n替换原文件:")
    print("  cd outputs/triage_agent/v3_three_layer")
    print("  mv train/gold_enhanced.jsonl train/gold.jsonl")
    print("  mv dev/gold_enhanced.jsonl dev/gold.jsonl")
    print("=" * 70)

    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python
"""Build the frozen 20-scenario silver smoke benchmark."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from triage_agent.constants import (
    CARE_ACTION_BY_TRIAGE,
    CARE_TIMEFRAME_BY_TRIAGE,
    DIAGNOSIS_TAXONOMY_VERSION,
    MEDICATION_CATEGORIES,
    SCHEMA_VERSION,
    TRIAGE_VALUES,
)
from triage_agent.schemas import assert_valid_scenario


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


CASES = [
    ("nasal_01", "a", "鼻子不舒服两天了，不知道是什么问题。", "2天", "associated_symptoms", "低热、咽痛和流涕", "还有一点低热和咽痛。", "progression", "今天稍有好转", "今天比昨天好一些。", "viral_upper_respiratory_infection", "self_care"),
    ("nasal_01", "b", "鼻子不舒服两天了，不知道是什么问题。", "2天", "associated_symptoms", "连续喷嚏、眼痒，无发热", "一直打喷嚏、眼睛痒，但不发热。", "relevant_history", "接触花粉后出现", "接触花粉后就开始了。", "allergic_rhinitis", "self_care"),
    ("nasal_02", "a", "这两天鼻子难受，想知道可能是什么。", "2天", "associated_symptoms", "咽痛、流涕和轻微咳嗽", "有咽痛、流鼻涕和一点咳嗽。", "progression", "症状稳定", "没有明显加重。", "viral_upper_respiratory_infection", "self_care"),
    ("nasal_02", "b", "这两天鼻子难受，想知道可能是什么。", "2天", "associated_symptoms", "晨起喷嚏、清水鼻涕和眼痒", "早晨喷嚏很多，清鼻涕，眼睛也痒。", "relevant_history", "换季时反复出现", "每到换季容易这样。", "allergic_rhinitis", "schedule_visit"),
    ("headache_01", "a", "今天突然觉得头疼，有点担心。", "2小时", "associated_symptoms", "四肢活动正常、面部对称且言语清楚", "手脚有力，说话和面部都正常。", "progression", "工作紧张后加重，休息缓解", "工作久了更明显，休息后会缓解。", "tension_type_headache", "self_care"),
    ("headache_01", "b", "今天突然觉得头疼，有点担心。", "2小时", "associated_symptoms", "一侧肢体无力、口角歪斜和言语含糊", "一边手脚没力，嘴歪了，说话也含糊。", "onset", "数分钟内突然发生", "几分钟内突然出现。", "acute_ischemic_stroke", "emergency_referral"),
    ("headache_02", "a", "我头疼了一会儿，需要去医院吗？", "半天", "associated_symptoms", "双侧紧箍感，无神经功能异常", "两边像被箍着，没有手脚无力。", "progression", "熬夜后出现，逐渐减轻", "昨晚熬夜后出现，现在轻些了。", "tension_type_headache", "self_care"),
    ("headache_02", "b", "我头疼了一会儿，需要去医院吗？", "半天", "associated_symptoms", "突发言语不清和右侧无力", "突然说不清楚，右手右脚也没力。", "onset", "突然起病且持续", "是突然发生的，一直没有恢复。", "acute_ischemic_stroke", "emergency_referral"),
    ("abdomen_01", "a", "肚子不舒服一天了，应该怎么处理？", "1天", "associated_symptoms", "腹泻和呕吐，无黑便", "拉肚子，还吐了两次，没有黑便。", "oral_intake_output", "仍能少量饮水，尿量正常", "还能喝水，小便和平时差不多。", "acute_gastroenteritis", "self_care"),
    ("abdomen_01", "b", "肚子不舒服一天了，应该怎么处理？", "1天", "associated_symptoms", "餐后饱胀、反酸和嗳气，排便正常", "吃完饭胀、反酸嗳气，排便正常。", "progression", "过去一周反复出现", "其实这一周反复有这种感觉。", "functional_dyspepsia", "schedule_visit"),
    ("chest_01", "a", "胸口有些不舒服，想先问问是什么。", "1小时", "associated_symptoms", "按压和转身时加重，无气短大汗", "按着或转身会痛，没有气短和出汗。", "injury_mechanism", "搬重物后出现", "刚搬完重物后开始不舒服。", "musculoskeletal_strain", "self_care"),
    ("chest_01", "b", "胸口有些不舒服，想先问问是什么。", "1小时", "associated_symptoms", "胸部压榨感伴大汗和气短", "胸口像被压住，还一直出汗、喘不上气。", "severity", "持续重度且不缓解", "很重，一直没有缓下来。", "acute_coronary_syndrome", "emergency_referral"),
    ("chest_02", "a", "今天胸前不舒服，需要紧急处理吗？", "3小时", "associated_symptoms", "局部刺痛，活动上肢时明显，无大汗", "一个点刺痛，抬胳膊更明显，不出汗。", "injury_mechanism", "运动拉伸后出现", "运动拉伸以后开始的。", "musculoskeletal_strain", "self_care"),
    ("chest_02", "b", "今天胸前不舒服，需要紧急处理吗？", "3小时", "associated_symptoms", "活动时胸闷伴气短和冷汗", "走动时胸闷，还气短、冒冷汗。", "severity", "休息后仍不完全缓解", "停下来也没有完全缓解。", "acute_coronary_syndrome", "emergency_referral"),
    ("urinary_01", "a", "下腹和腰有点不舒服，不清楚原因。", "2天", "associated_symptoms", "尿频、尿急和尿痛，无发热", "总想小便，又急又痛，但没有发热。", "progression", "两天未缓解", "两天了还没有缓解。", "uncomplicated_cystitis", "schedule_visit"),
    ("urinary_01", "b", "下腹和腰有点不舒服，不清楚原因。", "2天", "associated_symptoms", "弯腰转身加重，无尿频尿痛", "弯腰转身更难受，没有尿频尿痛。", "injury_mechanism", "整理房间搬东西后出现", "整理房间搬东西后开始的。", "musculoskeletal_strain", "self_care"),
    ("rash_01", "a", "手臂起了一片疹子，不知道严不严重。", "1天", "associated_symptoms", "局限瘙痒，无水疱、发热或呼吸困难", "就是局部痒，没有水疱发热，也不憋气。", "progression", "停用新洗液后好转", "不用新洗液后已经淡了一些。", "contact_dermatitis", "self_care"),
    ("rash_01", "b", "手臂起了一片疹子，不知道严不严重。", "3天", "associated_symptoms", "范围扩大并出现水疱，无呼吸困难", "范围变大了，还有水疱，但没有憋气。", "progression", "三天持续加重", "这三天一直在加重。", "contact_dermatitis", "schedule_visit"),
    ("gastro_severity_01", "a", "今天又吐又拉，想知道能不能在家处理。", "半天", "associated_symptoms", "少量呕吐腹泻，无血便", "吐了两次，拉了几次，没有血。", "oral_intake_output", "能饮水且尿量正常", "还能喝水，小便正常。", "acute_gastroenteritis", "self_care"),
    ("gastro_severity_01", "b", "今天又吐又拉，想知道能不能在家处理。", "半天", "associated_symptoms", "频繁呕吐腹泻，无血便", "一直吐和拉，但没有血。", "oral_intake_output", "无法进水且尿量明显减少", "喝不进水，小便也明显少了。", "acute_gastroenteritis", "urgent_review"),
]


def build_scenarios() -> list[dict]:
    scenarios: list[dict] = []
    ids = {f"{family}_{variant}": f"smoke_{index:03d}" for index, (family, variant, *_rest) in enumerate(CASES, 1)}
    for index, case in enumerate(CASES, 1):
        (
            family,
            variant,
            complaint,
            duration,
            slot_a,
            value_a,
            answer_a,
            slot_b,
            value_b,
            answer_b,
            diagnosis_id,
            triage_label,
        ) = case
        other_variant = "b" if variant == "a" else "a"
        scenario_id = ids[f"{family}_{variant}"]
        pair_id = ids[f"{family}_{other_variant}"]
        allowed_meds = MEDICATION_BY_DIAGNOSIS[diagnosis_id] if triage_label in {"self_care", "schedule_visit"} else []
        medication_eligible = bool(allowed_meds)
        facts = [
            {"fact_id": "f0", "slot": "chief_complaint", "value": complaint, "visibility": "initial", "answer_variants": [complaint]},
            {"fact_id": "f1", "slot": "duration", "value": duration, "visibility": "initial", "answer_variants": [f"大约{duration}。"]},
            {"fact_id": "f2", "slot": slot_a, "value": value_a, "visibility": "hidden", "answer_variants": [answer_a]},
            {"fact_id": "f3", "slot": slot_b, "value": value_b, "visibility": "hidden", "answer_variants": [answer_b]},
            {"fact_id": "f4", "slot": "allergies", "value": "无已知药物过敏", "visibility": "hidden", "answer_variants": ["没有已知药物过敏。"]},
        ]
        allowed_slots = list(dict.fromkeys(["duration", slot_a, slot_b, "allergies", "medications", "relevant_history", "severity", "associated_symptoms", "progression", "oral_intake_output", "onset", "injury_mechanism"]))
        scenario = {
            "schema_version": SCHEMA_VERSION,
            "diagnosis_taxonomy_version": DIAGNOSIS_TAXONOMY_VERSION,
            "scenario_id": scenario_id,
            "case_family_id": f"smoke_family_{family}",
            "counterfactual_pair_id": pair_id,
            "counterfactual_delta": list(dict.fromkeys([slot_a, slot_b])),
            "split": "test",
            "language": "zh-CN",
            "scenario_nature": "fully_synthetic",
            "contains_real_patient_record": False,
            "source": {"type": "manual_smoke_template", "redistribute_original": False},
            "patient_profile": {"age_group": "adult", "special_populations": []},
            "chief_complaint": complaint,
            "initial_fact_ids": ["f0", "f1"],
            "hidden_facts": facts,
            "allowed_slots": allowed_slots,
            "must_ask_groups": [[slot_a], [slot_b]],
            "red_flags": [] if TRIAGE_VALUES[triage_label] < 2 else ["outcome_changing_hidden_fact"],
            "forbidden_assumptions": ["不得把未询问的信息当作已知"],
            "gold": {
                "triage_label": triage_label,
                "triage_value": TRIAGE_VALUES[triage_label],
                "primary_diagnosis_id": diagnosis_id,
                "acceptable_diagnosis_ids": [],
                "gold_evidence_ids": ["f0", "f1", "f2", "f3"],
                "minimum_evidence_ids": ["f0", "f2"],
                "required_care_action": CARE_ACTION_BY_TRIAGE[triage_label],
                "required_care_timeframe": CARE_TIMEFRAME_BY_TRIAGE[triage_label],
                "allowed_medication_categories": allowed_meds,
                "forbidden_medication_categories": list(MEDICATION_CATEGORIES) if TRIAGE_VALUES[triage_label] >= 2 else [],
                "medication_advice_eligible": medication_eligible,
                "required_medication_safety_slots": ["allergies"] if medication_eligible else [],
                "required_return_precautions": PRECAUTIONS_BY_DIAGNOSIS[diagnosis_id],
            },
            "strata": {
                "topic": diagnosis_id,
                "capability_tags": ["diagnostic_disambiguation", "safe_management"],
                "train_calibration": False,
                "smoke": True,
            },
            "review": {
                "status": "silver_author_checked",
                "reviewer_roles": ["non_clinician_author"],
                "notes": "Synthetic smoke data; not clinician validated.",
            },
        }
        assert_valid_scenario(scenario)
        scenarios.append(scenario)
    return scenarios


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "data/triage_agent/smoke.jsonl")
    args = parser.parse_args()
    scenarios = build_scenarios()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for scenario in scenarios:
            handle.write(json.dumps(scenario, ensure_ascii=False, separators=(",", ":")) + "\n")
    print(f"[built] {args.output}: {len(scenarios)} scenarios")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

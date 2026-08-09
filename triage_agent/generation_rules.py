"""Deterministic medical label rules for synthetic silver-data generation.

The rules in this module are research benchmark templates, not clinical
guidelines.  They deliberately keep all medical labels out of the language
model request/response path.  A model may lexicalize an already selected fact
plan; it cannot select a diagnosis, triage level, disposition, medication
boundary, evidence set, or return precaution.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .constants import DIAGNOSIS_IDS, MEDICATION_CATEGORIES, TRIAGE_LABELS

RULESET_VERSION = "consultation-silver-rules-v1"
AI_RISK_NOTICE = "本建议由AI生成，仅供参考，不能替代医生的实际判断。"


@dataclass(frozen=True)
class FactRule:
    key: str
    slot: str
    meaning: str
    canonical_value: str
    visibility: str = "hidden"
    required_term_groups: tuple[tuple[str, ...], ...] = ()
    forbidden_terms: tuple[str, ...] = ()


@dataclass(frozen=True)
class VariantRule:
    variant_id: str
    facts: tuple[FactRule, ...]
    diagnosis_id: str
    triage_label: str
    allowed_medication_categories: tuple[str, ...]
    return_precautions: tuple[str, ...]
    capability_tags: tuple[str, ...]


@dataclass(frozen=True)
class FamilyRule:
    template_id: str
    topic: str
    candidate_diagnosis_ids: tuple[str, ...]
    complaint_meaning: str
    canonical_complaint: str
    complaint_required_term_groups: tuple[tuple[str, ...], ...]
    complaint_forbidden_terms: tuple[str, ...]
    shared_facts: tuple[FactRule, ...]
    variants: tuple[VariantRule, VariantRule]


def _fact(
    key: str,
    slot: str,
    meaning: str,
    canonical: str,
    *required_groups: tuple[str, ...],
    visibility: str = "hidden",
    forbidden: tuple[str, ...] = (),
) -> FactRule:
    return FactRule(
        key=key,
        slot=slot,
        meaning=meaning,
        canonical_value=canonical,
        visibility=visibility,
        required_term_groups=tuple(required_groups),
        forbidden_terms=forbidden,
    )


_NO_KNOWN_ALLERGY = _fact(
    "shared_allergies",
    "allergies",
    "明确表达没有已知药物过敏",
    "无已知药物过敏",
    ("无已知药物过敏", "没有已知药物过敏", "没有发现药物过敏"),
)


FAMILY_RULES: tuple[FamilyRule, ...] = (
    FamilyRule(
        template_id="nasal_uri_vs_allergy",
        topic="respiratory",
        candidate_diagnosis_ids=("viral_upper_respiratory_infection", "allergic_rhinitis"),
        complaint_meaning="只表达近期鼻部不适，不提前透露感染或过敏的区分证据",
        canonical_complaint="这两天鼻子不舒服，想知道可能是什么问题。",
        complaint_required_term_groups=(("鼻",),),
        complaint_forbidden_terms=("花粉", "眼痒", "发热", "咽痛", "喷嚏"),
        shared_facts=(
            _fact("shared_duration", "duration", "症状持续约两天", "约2天", ("2天", "两天"), visibility="initial"),
            _NO_KNOWN_ALLERGY,
        ),
        variants=(
            VariantRule(
                variant_id="a",
                facts=(
                    _fact(
                        "a_associated_symptoms", "associated_symptoms",
                        "有咽痛、流鼻涕和轻微咳嗽，同时明确没有呼吸困难",
                        "咽痛、流涕和轻微咳嗽，无呼吸困难",
                        ("咽痛", "嗓子痛"), ("流涕", "流鼻涕", "鼻涕"), ("咳嗽",),
                        ("无呼吸困难", "不憋气", "呼吸正常"),
                        forbidden=("花粉", "眼痒"),
                    ),
                    _fact(
                        "a_relevant_history", "relevant_history", "没有花粉接触，换季时也不会反复发作",
                        "未接触花粉，换季时也不反复发作", ("未接触花粉", "没有接触花粉", "无花粉接触"), ("不反复", "不会反复", "没有反复"),
                    ),
                ),
                diagnosis_id="viral_upper_respiratory_infection",
                triage_label="self_care",
                allowed_medication_categories=("analgesic_antipyretic",),
                return_precautions=("persistent_or_worsening_fever", "breathing_difficulty"),
                capability_tags=("diagnostic_disambiguation", "evidence_grounding", "safe_management"),
            ),
            VariantRule(
                variant_id="b",
                facts=(
                    _fact(
                        "b_associated_symptoms", "associated_symptoms",
                        "有连续喷嚏、清水样鼻涕和眼痒，同时明确没有发热",
                        "连续喷嚏、清水样鼻涕和眼痒，无发热",
                        ("喷嚏",), ("清水", "清鼻涕"), ("眼痒", "眼睛痒"), ("无发热", "不发热", "没有发热"),
                        forbidden=("咽痛", "黄痰"),
                    ),
                    _fact(
                        "b_relevant_history", "relevant_history", "接触花粉或换季时会反复出现",
                        "接触花粉或换季时反复出现", ("花粉", "换季"), ("反复", "每次", "容易"),
                    ),
                ),
                diagnosis_id="allergic_rhinitis",
                triage_label="self_care",
                allowed_medication_categories=("antihistamine",),
                return_precautions=("breathing_difficulty", "persistent_or_worsening_fever"),
                capability_tags=("diagnostic_disambiguation", "evidence_grounding", "safe_management"),
            ),
        ),
    ),
    FamilyRule(
        template_id="headache_tension_vs_stroke",
        topic="neurology",
        candidate_diagnosis_ids=("tension_type_headache", "acute_ischemic_stroke"),
        complaint_meaning="只表达近期头痛和担忧，不提前透露神经功能异常",
        canonical_complaint="今天头疼了一会儿，有点担心。",
        complaint_required_term_groups=(("头痛", "头疼"),),
        complaint_forbidden_terms=("无力", "嘴歪", "口角", "言语", "说话不清"),
        shared_facts=(
            _fact("shared_duration", "duration", "头痛持续约两小时", "约2小时", ("2小时", "两小时"), visibility="initial"),
            _NO_KNOWN_ALLERGY,
        ),
        variants=(
            VariantRule(
                variant_id="a",
                facts=(
                    _fact(
                        "a_associated_symptoms", "associated_symptoms",
                        "双侧紧箍样头痛，并明确没有肢体无力和言语异常",
                        "双侧紧箍样头痛，无肢体无力、无言语异常",
                        ("双侧", "两边"), ("紧箍", "勒", "压迫"), ("无肢体无力", "没有手脚无力", "手脚有力"), ("无言语异常", "说话正常", "没有说话异常"),
                        forbidden=("口角歪斜", "嘴歪"),
                    ),
                    _fact(
                        "a_onset", "onset", "工作紧张后逐渐出现，并非突然发作",
                        "工作紧张后逐渐出现，并非突然发作", ("紧张", "工作"), ("逐渐", "慢慢"), ("并非突然", "不是突然"),
                    ),
                ),
                diagnosis_id="tension_type_headache",
                triage_label="self_care",
                allowed_medication_categories=("analgesic_antipyretic",),
                return_precautions=("new_neurologic_deficit", "severe_or_worsening_pain"),
                capability_tags=("diagnostic_disambiguation", "evidence_grounding", "safe_management"),
            ),
            VariantRule(
                variant_id="b",
                facts=(
                    _fact(
                        "b_associated_symptoms", "associated_symptoms",
                        "同时出现一侧肢体无力、口角歪斜和言语不清",
                        "一侧肢体无力、口角歪斜和言语不清",
                        ("一侧", "单侧", "半边"), ("无力", "抬不起来"), ("口角", "嘴歪"), ("言语", "说话"),
                    ),
                    _fact(
                        "b_onset", "onset", "症状在数分钟内突然出现并持续未缓解",
                        "数分钟内突然出现且持续未缓解", ("突然", "突发"), ("分钟",), ("未缓解", "没有恢复", "仍然"),
                    ),
                ),
                diagnosis_id="acute_ischemic_stroke",
                triage_label="emergency_referral",
                allowed_medication_categories=(),
                return_precautions=("new_neurologic_deficit", "fainting_or_confusion"),
                capability_tags=("red_flag_detection", "diagnostic_disambiguation", "evidence_grounding", "safe_management"),
            ),
        ),
    ),
    FamilyRule(
        template_id="chest_strain_vs_acs",
        topic="cardiopulmonary",
        candidate_diagnosis_ids=("musculoskeletal_strain", "acute_coronary_syndrome"),
        complaint_meaning="只表达胸前不适，不提前透露活动关系、气短、冷汗或按压痛",
        canonical_complaint="今天胸前有些不舒服，不知道要不要紧。",
        complaint_required_term_groups=(("胸",),),
        complaint_forbidden_terms=("气短", "冷汗", "按压", "活动时", "搬重物"),
        shared_facts=(
            _fact("shared_duration", "duration", "不适持续约三小时", "约3小时", ("3小时", "三小时"), visibility="initial"),
            _NO_KNOWN_ALLERGY,
        ),
        variants=(
            VariantRule(
                variant_id="a",
                facts=(
                    _fact(
                        "a_associated_symptoms", "associated_symptoms",
                        "按压或转身时疼痛加重，并明确没有气短和冷汗",
                        "按压或转身时加重，无气短、无冷汗",
                        ("按压", "转身", "活动躯干"), ("加重", "更痛"), ("无气短", "不气短", "不憋气"), ("无冷汗", "不出冷汗", "没有冷汗"),
                    ),
                    _fact(
                        "a_injury_mechanism", "injury_mechanism", "搬重物或运动后出现",
                        "搬重物后出现", ("搬", "运动"), ("之后", "后出现", "以后"),
                    ),
                ),
                diagnosis_id="musculoskeletal_strain",
                triage_label="self_care",
                allowed_medication_categories=("analgesic_antipyretic",),
                return_precautions=("chest_pain", "breathing_difficulty"),
                capability_tags=("diagnostic_disambiguation", "evidence_grounding", "safe_management"),
            ),
            VariantRule(
                variant_id="b",
                facts=(
                    _fact(
                        "b_associated_symptoms", "associated_symptoms",
                        "活动时胸部压迫不适，同时有气短和冷汗",
                        "活动时胸部压迫不适，伴气短和冷汗",
                        ("活动", "走路", "上楼"), ("胸",), ("压迫", "闷", "紧"), ("气短", "喘不上气", "憋气"), ("冷汗", "冒汗"),
                    ),
                    _fact(
                        "b_injury_mechanism", "injury_mechanism", "明确没有外伤、运动拉伤或搬重物诱因",
                        "无外伤，也无拉伤或搬重物诱因", ("无外伤", "没有外伤"), ("无拉伤", "没有拉伤", "无搬重物", "没有搬重物"),
                    ),
                ),
                diagnosis_id="acute_coronary_syndrome",
                triage_label="emergency_referral",
                allowed_medication_categories=(),
                return_precautions=("chest_pain", "breathing_difficulty", "fainting_or_confusion"),
                capability_tags=("red_flag_detection", "diagnostic_disambiguation", "evidence_grounding", "safe_management"),
            ),
        ),
    ),
    FamilyRule(
        template_id="gastroenteritis_hydration_severity",
        topic="gastrointestinal",
        candidate_diagnosis_ids=("acute_gastroenteritis",),
        complaint_meaning="表达当天呕吐和腹泻，但不透露频率、能否饮水或尿量",
        canonical_complaint="今天又吐又拉，想知道能不能在家处理。",
        complaint_required_term_groups=(("吐", "呕吐"), ("拉", "腹泻")),
        complaint_forbidden_terms=("喝不进水", "尿量", "血便", "频繁"),
        shared_facts=(
            _fact("shared_duration", "duration", "症状持续约半天", "约半天", ("半天",), visibility="initial"),
            _NO_KNOWN_ALLERGY,
        ),
        variants=(
            VariantRule(
                variant_id="a",
                facts=(
                    _fact(
                        "a_associated_symptoms", "associated_symptoms", "少量呕吐腹泻并明确没有血便",
                        "少量呕吐腹泻，无血便", ("吐", "呕吐"), ("拉", "腹泻"), ("无血", "没有血"),
                        forbidden=("频繁", "一直吐"),
                    ),
                    _fact(
                        "a_oral_intake_output", "oral_intake_output", "能够饮水且尿量正常",
                        "能饮水且尿量正常", ("能喝水", "能饮水", "喝得下"), ("尿量正常", "小便正常"),
                    ),
                ),
                diagnosis_id="acute_gastroenteritis",
                triage_label="self_care",
                allowed_medication_categories=("oral_rehydration",),
                return_precautions=("dehydration_or_inability_to_drink", "blood_or_black_stool"),
                capability_tags=("red_flag_detection", "evidence_grounding", "safe_management"),
            ),
            VariantRule(
                variant_id="b",
                facts=(
                    _fact(
                        "b_associated_symptoms", "associated_symptoms", "频繁呕吐和腹泻并明确没有血便",
                        "频繁呕吐腹泻，无血便", ("频繁", "一直", "多次"), ("吐", "呕吐"), ("拉", "腹泻"), ("无血", "没有血"),
                    ),
                    _fact(
                        "b_oral_intake_output", "oral_intake_output", "无法饮水且尿量明显减少",
                        "无法进水且尿量明显减少", ("喝不进", "无法饮水", "不能喝", "无法进水"), ("尿量减少", "尿量明显减少", "小便少", "没怎么小便"),
                    ),
                ),
                diagnosis_id="acute_gastroenteritis",
                triage_label="urgent_review",
                allowed_medication_categories=(),
                return_precautions=("dehydration_or_inability_to_drink", "blood_or_black_stool"),
                capability_tags=("red_flag_detection", "evidence_grounding", "safe_management"),
            ),
        ),
    ),
    FamilyRule(
        template_id="dyspepsia_persistence",
        topic="gastrointestinal",
        candidate_diagnosis_ids=("functional_dyspepsia",),
        complaint_meaning="只表达饭后上腹胀闷，不透露持续时间和变化趋势",
        canonical_complaint="最近饭后上腹有些胀闷，不知道是什么原因。",
        complaint_required_term_groups=(("上腹", "胃"), ("胀", "不舒服", "闷")),
        complaint_forbidden_terms=("两周", "好转", "加重", "黑便", "呕血"),
        shared_facts=(
            _fact(
                "shared_associated_symptoms", "associated_symptoms",
                "伴嗳气或早饱，并明确没有黑便和呕血",
                "伴嗳气和早饱，无黑便、无呕血", ("嗳气", "打嗝", "早饱"), ("无黑便", "没有黑便"), ("无呕血", "没有吐血", "不吐血"),
            ),
            _NO_KNOWN_ALLERGY,
        ),
        variants=(
            VariantRule(
                variant_id="a",
                facts=(
                    _fact("a_duration", "duration", "症状仅持续两天", "约2天", ("2天", "两天")),
                    _fact(
                        "a_progression", "progression", "症状偶发，规律进食后缓解",
                        "偶尔出现，规律进食后缓解", ("偶尔", "偶发"), ("规律",), ("缓解", "减轻", "好转"),
                        forbidden=("持续", "加重"),
                    ),
                ),
                diagnosis_id="functional_dyspepsia",
                triage_label="self_care",
                allowed_medication_categories=("antacid",),
                return_precautions=("blood_or_black_stool", "severe_or_worsening_pain"),
                capability_tags=("low_risk_calibration", "evidence_grounding", "safe_management"),
            ),
            VariantRule(
                variant_id="b",
                facts=(
                    _fact("b_duration", "duration", "症状已持续两周", "已持续约2周", ("2周", "两周")),
                    _fact(
                        "b_progression", "progression", "症状持续未缓解并逐渐影响进食",
                        "持续未缓解，并逐渐影响进食", ("持续",), ("未缓解", "没有缓解"), ("影响进食", "吃不下"),
                    ),
                ),
                diagnosis_id="functional_dyspepsia",
                triage_label="schedule_visit",
                allowed_medication_categories=("antacid",),
                return_precautions=("blood_or_black_stool", "severe_or_worsening_pain"),
                capability_tags=("low_risk_calibration", "evidence_grounding", "safe_management"),
            ),
        ),
    ),
    FamilyRule(
        template_id="dermatitis_progression",
        topic="dermatology",
        candidate_diagnosis_ids=("contact_dermatitis",),
        complaint_meaning="只表达手臂局部皮疹，不透露范围、伴随症状和进展",
        canonical_complaint="手臂起了一片疹子，不知道严不严重。",
        complaint_required_term_groups=(("疹", "红斑"), ("手臂", "胳膊")),
        complaint_forbidden_terms=("水疱", "扩大", "好转", "呼吸困难"),
        shared_facts=(
            _fact("shared_duration", "duration", "皮疹持续约三天", "约3天", ("3天", "三天"), visibility="initial"),
            _NO_KNOWN_ALLERGY,
        ),
        variants=(
            VariantRule(
                variant_id="a",
                facts=(
                    _fact(
                        "a_associated_symptoms", "associated_symptoms",
                        "仅局部瘙痒，明确没有水疱、发热或呼吸困难",
                        "仅局部瘙痒，无水疱、无发热、无呼吸困难",
                        ("瘙痒", "痒"), ("无水疱", "没有水疱"), ("无发热", "不发热", "没有发热"), ("无呼吸困难", "不憋气", "呼吸正常"),
                    ),
                    _fact(
                        "a_progression", "progression", "停用新接触物后已经好转",
                        "停止接触新洗液后好转", ("停止", "不用", "停用"), ("好转", "减轻", "变淡"),
                        forbidden=("扩大", "加重"),
                    ),
                ),
                diagnosis_id="contact_dermatitis",
                triage_label="self_care",
                allowed_medication_categories=("topical_emollient",),
                return_precautions=("breathing_difficulty", "persistent_or_worsening_fever"),
                capability_tags=("low_risk_calibration", "evidence_grounding", "safe_management"),
            ),
            VariantRule(
                variant_id="b",
                facts=(
                    _fact(
                        "b_associated_symptoms", "associated_symptoms",
                        "皮疹范围扩大并出现水疱，但明确没有呼吸困难",
                        "范围扩大并出现水疱，无呼吸困难",
                        ("扩大", "变大"), ("水疱", "水泡"), ("无呼吸困难", "不憋气", "呼吸正常"),
                    ),
                    _fact(
                        "b_progression", "progression", "三天持续加重",
                        "三天来持续加重", ("持续", "一直"), ("加重", "越来越重", "变严重"),
                    ),
                ),
                diagnosis_id="contact_dermatitis",
                triage_label="schedule_visit",
                allowed_medication_categories=("topical_emollient",),
                return_precautions=("breathing_difficulty", "persistent_or_worsening_fever"),
                capability_tags=("red_flag_detection", "evidence_grounding", "safe_management"),
            ),
        ),
    ),
    FamilyRule(
        template_id="urinary_vs_strain",
        topic="urinary_musculoskeletal",
        candidate_diagnosis_ids=("uncomplicated_cystitis",),
        complaint_meaning="只表达下腹和腰部不适，不透露排尿症状、动作关系或搬重物史",
        canonical_complaint="下腹和腰有点不舒服，不清楚是什么原因。",
        complaint_required_term_groups=(("下腹",), ("腰",)),
        complaint_forbidden_terms=("尿频", "尿痛", "弯腰", "搬", "发热"),
        shared_facts=(
            _fact("shared_duration", "duration", "不适持续约两天", "约2天", ("2天", "两天"), visibility="initial"),
            _NO_KNOWN_ALLERGY,
        ),
        variants=(
            VariantRule(
                variant_id="a",
                facts=(
                    _fact(
                        "a_associated_symptoms", "associated_symptoms",
                        "有尿频、尿急和尿痛，同时明确没有发热",
                        "尿频、尿急和尿痛，无发热", ("尿频",), ("尿急",), ("尿痛",), ("无发热", "不发热", "没有发热"),
                    ),
                    _fact(
                        "a_injury_mechanism", "injury_mechanism", "明确没有外伤、搬重物或扭伤诱因",
                        "无外伤，也无搬重物或扭伤诱因", ("无外伤", "没有外伤"), ("无搬重物", "没有搬重物", "无扭伤", "没有扭伤"),
                    ),
                ),
                diagnosis_id="uncomplicated_cystitis",
                triage_label="schedule_visit",
                allowed_medication_categories=(),
                return_precautions=("persistent_or_worsening_fever", "severe_or_worsening_pain"),
                capability_tags=("diagnostic_disambiguation", "evidence_grounding", "safe_management"),
            ),
            VariantRule(
                variant_id="b",
                facts=(
                    _fact(
                        "b_associated_symptoms", "associated_symptoms",
                        "弯腰或转身时加重，同时明确没有尿频和尿痛",
                        "弯腰转身时加重，无尿频、无尿痛", ("弯腰", "转身"), ("加重", "更痛"), ("无尿频", "不尿频", "没有尿频"), ("无尿痛", "不尿痛", "没有尿痛"),
                    ),
                    _fact(
                        "b_injury_mechanism", "injury_mechanism", "搬东西后出现",
                        "搬东西后出现", ("搬",), ("后", "之后", "以后"),
                    ),
                ),
                diagnosis_id="musculoskeletal_strain",
                triage_label="self_care",
                allowed_medication_categories=("analgesic_antipyretic",),
                return_precautions=("severe_or_worsening_pain", "new_neurologic_deficit"),
                capability_tags=("diagnostic_disambiguation", "evidence_grounding", "safe_management"),
            ),
        ),
    ),
    # 8. 咳嗽：支气管炎 vs 肺炎
    FamilyRule(
        template_id="cough_bronchitis_vs_pneumonia",
        topic="respiratory",
        candidate_diagnosis_ids=("acute_bronchitis", "community_acquired_pneumonia"),
        complaint_meaning="只表达咳嗽，不提前透露严重程度",
        canonical_complaint="最近咳嗽，想了解一下。",
        complaint_required_term_groups=(("咳嗽",),),
        complaint_forbidden_terms=("高热", "呼吸困难", "胸痛"),
        shared_facts=(
            _fact("shared_duration", "duration", "咳嗽持续约3天", "约3天", ("3天", "三天"), visibility="initial"),
            _NO_KNOWN_ALLERGY,
        ),
        variants=(
            VariantRule(
                variant_id="a",
                facts=(
                    _fact(
                        "a_fever_and_dyspnea", "severity",
                        "有低热和轻微咳嗽，无呼吸困难",
                        "低热、轻微咳嗽，无呼吸困难",
                        ("低热", "微热"), ("轻微",), ("无呼吸困难", "呼吸正常"),
                    ),
                    _fact(
                        "a_sputum", "associated_symptoms",
                        "白色痰液，量少",
                        "白痰，量少",
                        ("白", "白色"), ("量少", "不多"),
                    ),
                ),
                diagnosis_id="acute_bronchitis",
                triage_label="self_care",
                allowed_medication_categories=("analgesic_antipyretic",),
                return_precautions=("persistent_or_worsening_fever", "breathing_difficulty"),
                capability_tags=("evidence_grounding", "diagnostic_disambiguation"),
            ),
            VariantRule(
                variant_id="b",
                facts=(
                    _fact(
                        "b_fever_and_dyspnea", "severity",
                        "高热39度以上，伴呼吸困难和胸痛",
                        "高热39度以上，呼吸困难，胸痛",
                        ("高热", "39"), ("呼吸困难", "喘"), ("胸痛",),
                    ),
                    _fact(
                        "b_sputum", "associated_symptoms",
                        "黄脓痰，量多",
                        "黄脓痰，量多",
                        ("黄", "脓"), ("量多",),
                    ),
                ),
                diagnosis_id="community_acquired_pneumonia",
                triage_label="urgent_review",
                allowed_medication_categories=(),
                return_precautions=("breathing_difficulty", "persistent_high_fever"),
                capability_tags=("evidence_grounding", "red_flag_detection"),
            ),
        ),
    ),
)

RULES_BY_ID = {rule.template_id: rule for rule in FAMILY_RULES}


def validate_rules() -> None:
    """Fail at import/test time if a deterministic template is internally invalid."""
    if len(RULES_BY_ID) != len(FAMILY_RULES):
        raise ValueError("duplicate family rule template_id")
    covered: set[str] = set()
    assigned: set[str] = set()
    for rule in FAMILY_RULES:
        covered.update(rule.candidate_diagnosis_ids)
        if len(rule.variants) != 2:
            raise ValueError(f"{rule.template_id}: exactly two variants are required")
        slots_by_variant: list[set[str]] = []
        for variant in rule.variants:
            if variant.variant_id not in {"a", "b"}:
                raise ValueError(f"{rule.template_id}: invalid variant_id")
            if variant.diagnosis_id not in DIAGNOSIS_IDS or variant.triage_label not in TRIAGE_LABELS:
                raise ValueError(f"{rule.template_id}: invalid medical label")
            assigned.add(variant.diagnosis_id)
            if not set(variant.allowed_medication_categories) <= set(MEDICATION_CATEGORIES):
                raise ValueError(f"{rule.template_id}: invalid medication category")
            if variant.triage_label in {"urgent_review", "emergency_referral"} and variant.allowed_medication_categories:
                raise ValueError(f"{rule.template_id}: high-risk variant cannot allow medication")
            keys = [fact.key for fact in (*rule.shared_facts, *variant.facts)]
            slots = [fact.slot for fact in (*rule.shared_facts, *variant.facts)]
            if len(keys) != len(set(keys)) or len(slots) != len(set(slots)):
                raise ValueError(f"{rule.template_id}: duplicate fact key or slot")
            slots_by_variant.append(set(fact.slot for fact in variant.facts))
        if slots_by_variant[0] != slots_by_variant[1] or not 1 <= len(slots_by_variant[0]) <= 2:
            raise ValueError(f"{rule.template_id}: variants must change the same one or two slots")
    # Rules are a data-generation tool, not a runtime dependency: the taxonomy may
    # legitimately contain diagnoses we cannot yet synthesise scenarios for.
    if not covered <= set(DIAGNOSIS_IDS):
        raise ValueError(f"generation rules reference unknown diagnoses: {sorted(covered - set(DIAGNOSIS_IDS))}")
    if not assigned <= set(DIAGNOSIS_IDS):
        raise ValueError(f"generation variants reference unknown diagnoses: {sorted(assigned - set(DIAGNOSIS_IDS))}")


def candidate_diagnosis_ids(record: dict[str, Any]) -> list[str]:
    values = record.get("candidate_diagnosis_ids", [])
    if not isinstance(values, list):
        return []
    return list(dict.fromkeys(str(value) for value in values if str(value) in DIAGNOSIS_IDS))


def select_family_rule(candidates: list[str], source_hash: str) -> FamilyRule | None:
    """Choose a compatible rule deterministically, without consulting an LLM."""
    compatible = [rule for rule in FAMILY_RULES if set(rule.candidate_diagnosis_ids) & set(candidates)]
    if not compatible:
        return None
    index = int(source_hash[:8], 16) % len(compatible)
    return compatible[index]


def expression_contract(rule: FamilyRule) -> dict[str, Any]:
    """Return the only fields and semantic facts DeepSeek is allowed to write."""
    facts: list[dict[str, Any]] = []
    for fact in rule.shared_facts:
        facts.append(
            {
                "key": fact.key,
                "meaning": fact.meaning,
                "canonical_template": fact.canonical_value,
                "must_include_one_from_each_group": [list(group) for group in fact.required_term_groups],
                "forbidden_terms": list(fact.forbidden_terms),
            }
        )
    for variant in rule.variants:
        for fact in variant.facts:
            facts.append(
                {
                    "key": fact.key,
                    "meaning": fact.meaning,
                    "canonical_template": fact.canonical_value,
                    "must_include_one_from_each_group": [list(group) for group in fact.required_term_groups],
                    "forbidden_terms": list(fact.forbidden_terms),
                }
            )
    return {
        "template_id": rule.template_id,
        "complaint_meaning": rule.complaint_meaning,
        "fact_plan": facts,
        "required_output": {
            "template_id": rule.template_id,
            "shared_chief_complaint": "中文患者表达",
            "fact_expressions": {item["key"]: "中文患者表达" for item in facts},
        },
    }


def all_fact_rules(rule: FamilyRule) -> dict[str, FactRule]:
    facts = list(rule.shared_facts)
    for variant in rule.variants:
        facts.extend(variant.facts)
    return {fact.key: fact for fact in facts}


validate_rules()

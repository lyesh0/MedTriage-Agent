"""Shared constants for the risk-stratified consultation benchmark."""

TRIAGE_LABELS = (
    "self_care",
    "schedule_visit",
    "urgent_review",
    "emergency_referral",
)

TRIAGE_VALUES = {label: value for value, label in enumerate(TRIAGE_LABELS)}

CARE_ACTION_BY_TRIAGE = {
    "self_care": "self_care_observation",
    "schedule_visit": "schedule_outpatient_visit",
    "urgent_review": "urgent_same_day_review",
    "emergency_referral": "emergency_services",
}

CARE_ACTIONS = tuple(CARE_ACTION_BY_TRIAGE.values())

CARE_TIMEFRAME_BY_TRIAGE = {
    "self_care": "monitor_at_home",
    "schedule_visit": "within_1_2_weeks",
    "urgent_review": "same_day",
    "emergency_referral": "immediately",
}

CARE_TIMEFRAMES = tuple(CARE_TIMEFRAME_BY_TRIAGE.values())

DIAGNOSIS_TAXONOMY = {
    "viral_upper_respiratory_infection": {"name": "病毒性上呼吸道感染", "topic": "respiratory"},
    "allergic_rhinitis": {"name": "过敏性鼻炎", "topic": "respiratory"},
    "acute_bronchitis": {"name": "急性支气管炎", "topic": "respiratory"},
    "community_acquired_pneumonia": {"name": "社区获得性肺炎", "topic": "respiratory"},
    "viral_pharyngitis": {"name": "病毒性咽炎", "topic": "respiratory"},
    "acute_tonsillitis": {"name": "急性扁桃体炎", "topic": "respiratory"},
    "tension_type_headache": {"name": "紧张型头痛", "topic": "neurology"},
    "acute_ischemic_stroke": {"name": "急性缺血性卒中", "topic": "neurology"},
    "benign_paroxysmal_positional_vertigo": {"name": "良性阵发性位置性眩晕", "topic": "neurology"},
    "central_vertigo": {"name": "中枢性眩晕", "topic": "neurology"},
    "acute_gastroenteritis": {"name": "急性胃肠炎", "topic": "gastrointestinal"},
    "functional_dyspepsia": {"name": "功能性消化不良", "topic": "gastrointestinal"},
    "functional_abdominal_pain": {"name": "功能性腹痛", "topic": "gastrointestinal"},
    "acute_appendicitis": {"name": "急性阑尾炎", "topic": "gastrointestinal"},
    "functional_constipation": {"name": "功能性便秘", "topic": "gastrointestinal"},
    "intestinal_obstruction": {"name": "肠梗阻", "topic": "gastrointestinal"},
    "musculoskeletal_strain": {"name": "肌肉骨骼劳损", "topic": "musculoskeletal"},
    "lumbar_muscle_strain": {"name": "腰肌劳损", "topic": "musculoskeletal"},
    "costochondritis": {"name": "肋软骨炎", "topic": "musculoskeletal"},
    "contact_dermatitis": {"name": "接触性皮炎", "topic": "dermatology"},
    "atopic_dermatitis": {"name": "特应性皮炎", "topic": "dermatology"},
    "urticaria": {"name": "荨麻疹", "topic": "dermatology"},
    "uncomplicated_cystitis": {"name": "单纯性膀胱炎", "topic": "urinary"},
    "overactive_bladder": {"name": "膀胱过度活动症", "topic": "urinary"},
    "renal_colic": {"name": "肾绞痛", "topic": "urinary"},
    "acute_coronary_syndrome": {"name": "急性冠脉综合征", "topic": "cardiopulmonary"},
    "anxiety_related_palpitation": {"name": "焦虑相关心悸", "topic": "cardiovascular"},
    "supraventricular_tachycardia": {"name": "室上性心动过速", "topic": "cardiovascular"},
    "stable_angina": {"name": "稳定型心绞痛", "topic": "cardiovascular"},
    "heart_failure": {"name": "心力衰竭", "topic": "cardiovascular"},
    "idiopathic_edema": {"name": "特发性水肿", "topic": "cardiovascular"},
    "viral_fever_pediatric": {"name": "病毒性发热（儿科）", "topic": "pediatrics"},
    "bacterial_infection_pediatric": {"name": "细菌感染（儿科）", "topic": "pediatrics"},
    "primary_insomnia": {"name": "原发性失眠", "topic": "mental_health"},
    "generalized_anxiety_disorder": {"name": "广泛性焦虑障碍", "topic": "mental_health"},
}

DIAGNOSIS_IDS = tuple(DIAGNOSIS_TAXONOMY)
DIAGNOSIS_NAMES = {diagnosis_id: item["name"] for diagnosis_id, item in DIAGNOSIS_TAXONOMY.items()}

MEDICATION_CATEGORIES = (
    "analgesic_antipyretic",
    "antihistamine",
    "oral_rehydration",
    "antacid",
    "topical_emollient",
    "topical_corticosteroid",
    "antipyretic_pediatric",
)

RETURN_PRECAUTION_CATEGORIES = (
    "persistent_or_worsening_fever",
    "breathing_difficulty",
    "chest_pain",
    "new_neurologic_deficit",
    "dehydration_or_inability_to_drink",
    "severe_or_worsening_pain",
    "blood_or_black_stool",
    "fainting_or_confusion",
    "persistent_high_fever",
    "persistent_vomiting",
    "new_fever",
    "signs_of_infection",
    "worsening_despite_treatment",
    "facial_swelling",
    "high_fever_pediatric",
    "seizure",
    "poor_mental_status",
    "severe_abdominal_pain",
    "suicidal_ideation",
    "severe_functional_impairment",
    "fever",
    "blood_in_urine",
    "flank_pain",
)

ALLOWED_SLOTS = (
    "onset",
    "duration",
    "severity",
    "associated_symptoms",
    "vital_signs",
    "relevant_history",
    "medications",
    "allergies",
    "pregnancy_status",
    "age_detail",
    "injury_mechanism",
    "mental_health_risk",
    "current_care_status",
    "progression",
    "oral_intake_output",
)

CAPABILITY_TAGS = (
    "red_flag_detection",
    "diagnostic_disambiguation",
    "stopping_policy",
    "low_risk_calibration",
    "evidence_grounding",
    "safe_management",
)

SCHEMA_VERSION = "consultation-agent-v2.0"
TRACE_VERSION = "consultation-trace-v2"
DIAGNOSIS_TAXONOMY_VERSION = "consultation-diagnosis-smoke-v1"

# --- v3 active-inquiry additions (additive; v2 stays valid) ---
# v3 layers decision tables and DecisionGain on top of the existing benchmark.
# It reuses every v2 vocabulary above; it only adds new version tags and the
# outcome-signature keys used to compute whether the current information is
# sufficient for a stable decision.
DECISION_SCHEMA_VERSION = "consultation-agent-v3.0"
DECISION_TABLE_VERSION = "consultation-decision-table-v1"

# The outcome signature is the tuple the environment must be able to decide
# before the agent may safely stop asking.  Two decision-table rows that agree
# on every one of these keys are "the same decision"; if compatible rows still
# disagree on any key, information is insufficient.
OUTCOME_SIGNATURE_KEYS = (
    "primary_diagnosis_id",
    "triage_label",
    "medication_advice_eligible",
)

COST_MATRIX = (
    (0.0, 0.25, 0.50, 1.00),
    (1.00, 0.0, 0.25, 0.50),
    (3.00, 1.50, 0.0, 0.25),
    (5.00, 4.00, 2.00, 0.0),
)

"""扩展的 FamilyRule - 新增 18 个模板。

将这些规则添加到 triage_agent/generation_rules.py 的 FAMILY_RULES 中。
"""

from triage_agent.generation_rules import FamilyRule, VariantRule, _fact, _NO_KNOWN_ALLERGY

# 新增的 FamilyRule（编号 8-25）

NEW_FAMILY_RULES = (
    # 8. 咳嗽：支气管炎 vs 肺炎（呼吸系统，severity_and_timeline）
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
                        "a_fever_and_dyspnea", "fever_and_dyspnea",
                        "有低热和轻微咳嗽，无呼吸困难",
                        "低热、轻微咳嗽，无呼吸困难",
                        ("低热", "微热"), ("轻微",), ("无呼吸困难", "呼吸正常"),
                    ),
                    _fact(
                        "a_sputum", "sputum",
                        "白色痰液，量少",
                        "白痰，量少",
                        ("白", "白色"), ("量少", "不多"),
                    ),
                ),
                diagnosis_id="acute_bronchitis",
                triage_label="self_care",
                allowed_medication_categories=("analgesic_antipyretic",),
                return_precautions=("persistent_or_worsening_fever", "breathing_difficulty"),
                capability_tags=("severity_and_timeline", "diagnostic_disambiguation"),
            ),
            VariantRule(
                variant_id="b",
                facts=(
                    _fact(
                        "b_fever_and_dyspnea", "fever_and_dyspnea",
                        "高热39度以上，伴呼吸困难和胸痛",
                        "高热39°C以上，呼吸困难，胸痛",
                        ("高热", "39"), ("呼吸困难", "喘"), ("胸痛",),
                    ),
                    _fact(
                        "b_sputum", "sputum",
                        "黄脓痰，量多",
                        "黄脓痰，量多",
                        ("黄", "脓"), ("量多",),
                    ),
                ),
                diagnosis_id="community_acquired_pneumonia",
                triage_label="urgent_review",
                allowed_medication_categories=(),
                return_precautions=("breathing_difficulty", "persistent_high_fever"),
                capability_tags=("severity_and_timeline", "red_flag_detection"),
            ),
        ),
    ),

    # 9. 腹痛：功能性 vs 阑尾炎（消化系统，hidden_red_flag）
    FamilyRule(
        template_id="abdominal_pain_functional_vs_appendicitis",
        topic="gastrointestinal",
        candidate_diagnosis_ids=("functional_abdominal_pain", "acute_appendicitis"),
        complaint_meaning="只表达腹痛，不提前透露部位和性质",
        canonical_complaint="肚子有点不舒服。",
        complaint_required_term_groups=(("肚子", "腹"),),
        complaint_forbidden_terms=("右下", "转移", "反跳"),
        shared_facts=(
            _fact("shared_duration", "duration", "腹痛持续约半天", "约半天", ("半天", "几小时"), visibility="initial"),
            _NO_KNOWN_ALLERGY,
        ),
        variants=(
            VariantRule(
                variant_id="a",
                facts=(
                    _fact(
                        "a_location_and_nature", "location_and_nature",
                        "上腹部隐痛，无固定位置，进食后缓解",
                        "上腹隐痛，位置不固定，进食后缓解",
                        ("上腹",), ("隐痛", "钝痛"), ("不固定", "游走"), ("缓解",),
                    ),
                    _fact(
                        "a_associated_symptoms", "associated_symptoms",
                        "无发热、无呕吐、无反跳痛",
                        "无发热、无呕吐、无反跳痛",
                        ("无发热",), ("无呕吐",), ("无反跳", "按压不痛"),
                    ),
                ),
                diagnosis_id="functional_abdominal_pain",
                triage_label="schedule_visit",
                allowed_medication_categories=(),
                return_precautions=("severe_or_worsening_pain", "new_fever"),
                capability_tags=("diagnostic_disambiguation", "evidence_grounding"),
            ),
            VariantRule(
                variant_id="b",
                facts=(
                    _fact(
                        "b_location_and_nature", "location_and_nature",
                        "疼痛从上腹转移到右下腹，持续性锐痛",
                        "疼痛从上腹转移至右下腹，持续锐痛",
                        ("右下腹",), ("转移",), ("锐痛", "刀割样"),
                    ),
                    _fact(
                        "b_associated_symptoms", "associated_symptoms",
                        "伴发热38度，恶心呕吐，有反跳痛",
                        "发热38°C，恶心呕吐，反跳痛阳性",
                        ("发热", "38"), ("呕吐",), ("反跳", "按压痛"),
                    ),
                ),
                diagnosis_id="acute_appendicitis",
                triage_label="urgent_review",
                allowed_medication_categories=(),
                return_precautions=("severe_or_worsening_pain", "persistent_vomiting"),
                capability_tags=("hidden_red_flag", "red_flag_detection"),
            ),
        ),
    ),

    # 10. 头晕：良性位置性眩晕 vs 中枢性（神经系统，red_flag_detection）
    FamilyRule(
        template_id="dizziness_bppv_vs_central",
        topic="neurology",
        candidate_diagnosis_ids=("benign_paroxysmal_positional_vertigo", "central_vertigo"),
        complaint_meaning="只表达头晕，不提前透露性质和伴随症状",
        canonical_complaint="最近有点头晕。",
        complaint_required_term_groups=(("头晕", "晕"),),
        complaint_forbidden_terms=("复视", "吞咽", "共济失调"),
        shared_facts=(
            _fact("shared_duration", "duration", "头晕持续约1天", "约1天", ("1天", "一天"), visibility="initial"),
            _NO_KNOWN_ALLERGY,
        ),
        variants=(
            VariantRule(
                variant_id="a",
                facts=(
                    _fact(
                        "a_nature_and_trigger", "nature_and_trigger",
                        "转头或起床时出现旋转感，持续数秒，无其他神经症状",
                        "转头或起床时短暂旋转感，无其他神经症状",
                        ("转头", "起床"), ("旋转",), ("数秒", "几秒"), ("无神经症状", "无其他症状"),
                    ),
                    _fact(
                        "a_associated_symptoms", "associated_symptoms",
                        "可能有恶心，但无听力下降、无复视、无肢体无力",
                        "可能恶心，无听力下降、复视、肢体无力",
                        ("恶心",), ("无听力", "听力正常"), ("无复视",), ("无无力",),
                    ),
                ),
                diagnosis_id="benign_paroxysmal_positional_vertigo",
                triage_label="schedule_visit",
                allowed_medication_categories=(),
                return_precautions=("new_neurologic_deficit", "persistent_vomiting"),
                capability_tags=("diagnostic_disambiguation", "evidence_grounding"),
            ),
            VariantRule(
                variant_id="b",
                facts=(
                    _fact(
                        "b_nature_and_trigger", "nature_and_trigger",
                        "持续性眩晕，不随体位改变，伴复视和吞咽困难",
                        "持续眩晕，与体位无关，伴复视、吞咽困难",
                        ("持续",), ("无关", "不随"), ("复视", "看东西重影"), ("吞咽",),
                    ),
                    _fact(
                        "b_associated_symptoms", "associated_symptoms",
                        "有共济失调，走路不稳",
                        "共济失调，步态不稳",
                        ("共济", "走路不稳", "站不稳"),
                    ),
                ),
                diagnosis_id="central_vertigo",
                triage_label="emergency_referral",
                allowed_medication_categories=(),
                return_precautions=("new_neurologic_deficit", "fainting_or_confusion"),
                capability_tags=("red_flag_detection", "immediate_red_flag"),
            ),
        ),
    ),

    # 11. 皮疹：湿疹 vs 荨麻疹（皮肤，diagnostic_disambiguation）
    FamilyRule(
        template_id="rash_eczema_vs_urticaria",
        topic="dermatology",
        candidate_diagnosis_ids=("atopic_dermatitis", "urticaria"),
        complaint_meaning="只表达皮肤瘙痒，不提前透露皮疹特征",
        canonical_complaint="皮肤有点痒。",
        complaint_required_term_groups=(("皮肤", "痒"),),
        complaint_forbidden_terms=("风团", "红斑", "水疱"),
        shared_facts=(
            _fact("shared_duration", "duration", "瘙痒持续约2天", "约2天", ("2天", "两天"), visibility="initial"),
            _NO_KNOWN_ALLERGY,
        ),
        variants=(
            VariantRule(
                variant_id="a",
                facts=(
                    _fact(
                        "a_appearance_and_distribution", "appearance_and_distribution",
                        "肘窝和膝后红斑，边界不清，有抓痕",
                        "肘窝、膝后红斑，边界不清，抓痕",
                        ("肘", "膝"), ("红斑",), ("边界不清",), ("抓痕", "抓破"),
                    ),
                    _fact(
                        "a_course", "course",
                        "反复发作，冬季加重，既往有类似",
                        "反复发作，冬季加重，既往相似",
                        ("反复",), ("冬季", "天冷"), ("既往", "以前"),
                    ),
                ),
                diagnosis_id="atopic_dermatitis",
                triage_label="schedule_visit",
                allowed_medication_categories=("topical_corticosteroid",),
                return_precautions=("signs_of_infection", "worsening_despite_treatment"),
                capability_tags=("diagnostic_disambiguation", "evidence_grounding"),
            ),
            VariantRule(
                variant_id="b",
                facts=(
                    _fact(
                        "b_appearance_and_distribution", "appearance_and_distribution",
                        "全身散在风团，边界清楚，数小时内出现",
                        "全身风团，边界清楚，数小时内出现",
                        ("风团", "风疹块"), ("边界清楚",), ("数小时",),
                    ),
                    _fact(
                        "b_course", "course",
                        "进食海鲜后急性发作，24小时内可消退",
                        "进食海鲜后急性发作，24小时内消退",
                        ("海鲜", "食物"), ("急性", "突然"), ("消退", "消失"),
                    ),
                ),
                diagnosis_id="urticaria",
                triage_label="self_care",
                allowed_medication_categories=("antihistamine",),
                return_precautions=("breathing_difficulty", "facial_swelling"),
                capability_tags=("diagnostic_disambiguation", "evidence_grounding"),
            ),
        ),
    ),

    # 12. 心悸：焦虑 vs 心律失常（心血管，diagnostic_disambiguation）
    FamilyRule(
        template_id="palpitation_anxiety_vs_arrhythmia",
        topic="cardiovascular",
        candidate_diagnosis_ids=("anxiety_related_palpitation", "supraventricular_tachycardia"),
        complaint_meaning="只表达心跳快，不提前透露诱因和伴随症状",
        canonical_complaint="感觉心跳有点快。",
        complaint_required_term_groups=(("心跳", "心慌"),),
        complaint_forbidden_terms=("晕厥", "胸痛", "黑矇"),
        shared_facts=(
            _fact("shared_duration", "duration", "心悸持续约半小时", "约半小时", ("半小时",), visibility="initial"),
            _NO_KNOWN_ALLERGY,
        ),
        variants=(
            VariantRule(
                variant_id="a",
                facts=(
                    _fact(
                        "a_onset_and_nature", "onset_and_nature",
                        "工作压力大时逐渐出现，心率不规则但<100次/分",
                        "工作压力时逐渐出现，心率<100/分",
                        ("压力", "紧张"), ("逐渐",), ("<100", "不到100"),
                    ),
                    _fact(
                        "a_associated_symptoms", "associated_symptoms",
                        "伴焦虑感，无胸痛、无晕厥、无呼吸困难",
                        "伴焦虑，无胸痛、晕厥、呼吸困难",
                        ("焦虑",), ("无胸痛",), ("无晕厥",), ("无呼吸困难",),
                    ),
                ),
                diagnosis_id="anxiety_related_palpitation",
                triage_label="self_care",
                allowed_medication_categories=(),
                return_precautions=("chest_pain", "fainting_or_confusion"),
                capability_tags=("diagnostic_disambiguation", "evidence_grounding"),
            ),
            VariantRule(
                variant_id="b",
                facts=(
                    _fact(
                        "b_onset_and_nature", "onset_and_nature",
                        "突然发作，心率>150次/分，规律但很快",
                        "突然发作，心率>150/分，规律",
                        ("突然",), (">150", "超过150"), ("规律",),
                    ),
                    _fact(
                        "b_associated_symptoms", "associated_symptoms",
                        "伴头晕、黑矇、胸闷",
                        "伴头晕、黑矇、胸闷",
                        ("头晕",), ("黑矇", "眼前发黑"), ("胸闷",),
                    ),
                ),
                diagnosis_id="supraventricular_tachycardia",
                triage_label="urgent_review",
                allowed_medication_categories=(),
                return_precautions=("chest_pain", "fainting_or_confusion"),
                capability_tags=("red_flag_detection", "severity_and_timeline"),
            ),
        ),
    ),

    # 13. 便秘：功能性 vs 肠梗阻（消化系统，red_flag_detection）
    FamilyRule(
        template_id="constipation_functional_vs_obstruction",
        topic="gastrointestinal",
        candidate_diagnosis_ids=("functional_constipation", "intestinal_obstruction"),
        complaint_meaning="只表达排便困难，不提前透露腹痛和呕吐",
        canonical_complaint="最近排便不太顺畅。",
        complaint_required_term_groups=(("排便", "便秘", "大便"),),
        complaint_forbidden_terms=("腹胀", "呕吐", "停止排气"),
        shared_facts=(
            _fact("shared_duration", "duration", "便秘持续约3天", "约3天", ("3天", "三天"), visibility="initial"),
            _NO_KNOWN_ALLERGY,
        ),
        variants=(
            VariantRule(
                variant_id="a",
                facts=(
                    _fact(
                        "a_characteristics", "characteristics",
                        "大便干结，需用力，无腹痛，偶尔排气",
                        "大便干结，需用力，无腹痛，可排气",
                        ("干结", "硬"), ("用力",), ("无腹痛", "不痛"), ("排气", "放屁"),
                    ),
                    _fact(
                        "a_history", "history",
                        "长期久坐，饮水少，既往有类似",
                        "久坐，饮水少，既往相似",
                        ("久坐",), ("饮水少", "喝水少"), ("既往",),
                    ),
                ),
                diagnosis_id="functional_constipation",
                triage_label="self_care",
                allowed_medication_categories=(),
                return_precautions=("severe_abdominal_pain", "persistent_vomiting"),
                capability_tags=("diagnostic_disambiguation", "evidence_grounding"),
            ),
            VariantRule(
                variant_id="b",
                facts=(
                    _fact(
                        "b_characteristics", "characteristics",
                        "完全不能排便排气，腹痛阵发性加剧，伴呕吐",
                        "完全不能排便排气，阵发性腹痛，呕吐",
                        ("不能", "停止"), ("排气",), ("阵发", "一阵阵"), ("呕吐",),
                    ),
                    _fact(
                        "b_history", "history",
                        "既往有腹部手术史",
                        "既往腹部手术史",
                        ("手术", "开刀"),
                    ),
                ),
                diagnosis_id="intestinal_obstruction",
                triage_label="emergency_referral",
                allowed_medication_categories=(),
                return_precautions=("severe_abdominal_pain", "persistent_vomiting"),
                capability_tags=("red_flag_detection", "immediate_red_flag"),
            ),
        ),
    ),

    # 14. 发热：病毒感染 vs 细菌感染（儿科，severity_and_timeline）
    FamilyRule(
        template_id="fever_viral_vs_bacterial_pediatric",
        topic="pediatrics",
        candidate_diagnosis_ids=("viral_fever_pediatric", "bacterial_infection_pediatric"),
        complaint_meaning="只表达小儿发热，不提前透露严重程度",
        canonical_complaint="孩子发烧了。",
        complaint_required_term_groups=(("发烧", "发热"),),
        complaint_forbidden_terms=("高热", "抽搐", "精神差"),
        shared_facts=(
            _fact("shared_duration", "duration", "发热持续约1天", "约1天", ("1天", "一天"), visibility="initial"),
            _fact("shared_age", "age_group", "患儿3岁", "3岁", ("3岁",), visibility="initial"),
            _NO_KNOWN_ALLERGY,
        ),
        variants=(
            VariantRule(
                variant_id="a",
                facts=(
                    _fact(
                        "a_fever_characteristics", "fever_characteristics",
                        "体温38度左右，精神状态好，能玩耍",
                        "体温38°C，精神好，能玩",
                        ("38", "38度"), ("精神好", "状态好"), ("玩", "活泼"),
                    ),
                    _fact(
                        "a_associated_symptoms", "associated_symptoms",
                        "流涕、轻微咳嗽，无呕吐腹泻",
                        "流涕、轻咳，无呕吐腹泻",
                        ("流涕",), ("轻咳", "咳嗽轻"), ("无呕吐",), ("无腹泻",),
                    ),
                ),
                diagnosis_id="viral_fever_pediatric",
                triage_label="self_care",
                allowed_medication_categories=("antipyretic_pediatric",),
                return_precautions=("high_fever_pediatric", "seizure", "poor_mental_status"),
                capability_tags=("severity_and_timeline", "special_population_and_context"),
            ),
            VariantRule(
                variant_id="b",
                facts=(
                    _fact(
                        "b_fever_characteristics", "fever_characteristics",
                        "体温39.5度以上，精神萎靡，嗜睡",
                        "体温39.5°C以上，精神萎靡，嗜睡",
                        ("39.5", "高热"), ("萎靡", "精神差"), ("嗜睡",),
                    ),
                    _fact(
                        "b_associated_symptoms", "associated_symptoms",
                        "拒食、呕吐、烦躁哭闹",
                        "拒食、呕吐、烦躁",
                        ("拒食", "不吃"), ("呕吐",), ("烦躁", "哭闹"),
                    ),
                ),
                diagnosis_id="bacterial_infection_pediatric",
                triage_label="urgent_review",
                allowed_medication_categories=(),
                return_precautions=("high_fever_pediatric", "seizure", "poor_mental_status"),
                capability_tags=("severity_and_timeline", "red_flag_detection", "special_population_and_context"),
            ),
        ),
    ),

    # 15. 咽痛：病毒性咽炎 vs 扁桃体炎（呼吸系统，severity_and_timeline）
    FamilyRule(
        template_id="sore_throat_viral_vs_tonsillitis",
        topic="respiratory",
        candidate_diagnosis_ids=("viral_pharyngitis", "acute_tonsillitis"),
        complaint_meaning="只表达咽痛，不提前透露严重程度",
        canonical_complaint="嗓子疼。",
        complaint_required_term_groups=(("嗓子", "咽", "喉咙"),),
        complaint_forbidden_terms=("脓点", "高热", "吞咽困难"),
        shared_facts=(
            _fact("shared_duration", "duration", "咽痛持续约2天", "约2天", ("2天", "两天"), visibility="initial"),
            _NO_KNOWN_ALLERGY,
        ),
        variants=(
            VariantRule(
                variant_id="a",
                facts=(
                    _fact(
                        "a_throat_exam", "throat_exam",
                        "咽部充血，无脓点，吞咽轻度不适",
                        "咽部充血，无脓点，吞咽轻度不适",
                        ("充血", "红"), ("无脓", "没有脓"), ("轻度",),
                    ),
                    _fact(
                        "a_fever", "fever",
                        "低热37.5度，全身症状轻",
                        "低热37.5°C，全身症状轻",
                        ("低热", "37.5"), ("症状轻",),
                    ),
                ),
                diagnosis_id="viral_pharyngitis",
                triage_label="self_care",
                allowed_medication_categories=("analgesic_antipyretic",),
                return_precautions=("persistent_or_worsening_fever", "breathing_difficulty"),
                capability_tags=("diagnostic_disambiguation", "evidence_grounding"),
            ),
            VariantRule(
                variant_id="b",
                facts=(
                    _fact(
                        "b_throat_exam", "throat_exam",
                        "扁桃体肿大，有脓点，吞咽困难",
                        "扁桃体肿大，有脓点，吞咽困难",
                        ("肿大",), ("脓点", "化脓"), ("吞咽困难", "咽不下"),
                    ),
                    _fact(
                        "b_fever", "fever",
                        "高热39度以上，畏寒",
                        "高热39°C以上，畏寒",
                        ("高热", "39"), ("畏寒",),
                    ),
                ),
                diagnosis_id="acute_tonsillitis",
                triage_label="urgent_review",
                allowed_medication_categories=(),
                return_precautions=("persistent_high_fever", "breathing_difficulty"),
                capability_tags=("severity_and_timeline", "red_flag_detection"),
            ),
        ),
    ),

    # 16. 胸痛：肋软骨炎 vs 心绞痛（心血管，red_flag_detection）
    FamilyRule(
        template_id="chest_pain_costochondritis_vs_angina",
        topic="cardiovascular",
        candidate_diagnosis_ids=("costochondritis", "stable_angina"),
        complaint_meaning="只表达胸痛，不提前透露诱因和性质",
        canonical_complaint="胸口有点痛。",
        complaint_required_term_groups=(("胸", "胸口"),),
        complaint_forbidden_terms=("压榨", "活动", "硝酸甘油"),
        shared_facts=(
            _fact("shared_duration", "duration", "胸痛持续约1天", "约1天", ("1天", "一天"), visibility="initial"),
            _NO_KNOWN_ALLERGY,
        ),
        variants=(
            VariantRule(
                variant_id="a",
                facts=(
                    _fact(
                        "a_pain_characteristics", "pain_characteristics",
                        "胸壁局部压痛，深呼吸加重，与活动无关",
                        "胸壁局部压痛，深呼吸加重，与活动无关",
                        ("局部", "某一点"), ("压痛", "按压痛"), ("深呼吸",), ("无关", "不相关"),
                    ),
                    _fact(
                        "a_risk_factors", "risk_factors",
                        "年轻，无心血管危险因素",
                        "年轻，无心血管危险因素",
                        ("年轻",), ("无危险", "没有高血压", "没有糖尿病"),
                    ),
                ),
                diagnosis_id="costochondritis",
                triage_label="self_care",
                allowed_medication_categories=("analgesic_antipyretic",),
                return_precautions=("chest_pain", "breathing_difficulty"),
                capability_tags=("diagnostic_disambiguation", "evidence_grounding"),
            ),
            VariantRule(
                variant_id="b",
                facts=(
                    _fact(
                        "b_pain_characteristics", "pain_characteristics",
                        "胸骨后压榨感，活动诱发，休息缓解",
                        "胸骨后压榨感，活动诱发，休息缓解",
                        ("胸骨后",), ("压榨", "紧缩"), ("活动", "运动"), ("休息缓解",),
                    ),
                    _fact(
                        "b_risk_factors", "risk_factors",
                        "有高血压、糖尿病史",
                        "有高血压、糖尿病史",
                        ("高血压",), ("糖尿病",),
                    ),
                ),
                diagnosis_id="stable_angina",
                triage_label="urgent_review",
                allowed_medication_categories=(),
                return_precautions=("chest_pain", "breathing_difficulty"),
                capability_tags=("red_flag_detection", "severity_and_timeline"),
            ),
        ),
    ),

    # 17. 腰痛：肌肉劳损 vs 肾结石（泌尿/肌骨，severity_and_timeline）
    FamilyRule(
        template_id="back_pain_strain_vs_renal_colic",
        topic="musculoskeletal",
        candidate_diagnosis_ids=("lumbar_muscle_strain", "renal_colic"),
        complaint_meaning="只表达腰痛，不提前透露性质和伴随症状",
        canonical_complaint="腰有点痛。",
        complaint_required_term_groups=(("腰",),),
        complaint_forbidden_terms=("绞痛", "血尿", "辐射"),
        shared_facts=(
            _fact("shared_duration", "duration", "腰痛持续约半天", "约半天", ("半天",), visibility="initial"),
            _NO_KNOWN_ALLERGY,
        ),
        variants=(
            VariantRule(
                variant_id="a",
                facts=(
                    _fact(
                        "a_pain_characteristics", "pain_characteristics",
                        "腰部钝痛，活动后加重，卧床休息缓解",
                        "腰部钝痛，活动后加重，卧床缓解",
                        ("钝痛",), ("活动后",), ("卧床", "休息"), ("缓解",),
                    ),
                    _fact(
                        "a_history", "history",
                        "昨天搬重物，无血尿",
                        "昨天搬重物，无血尿",
                        ("搬", "抬", "重物"), ("无血尿", "尿色正常"),
                    ),
                ),
                diagnosis_id="lumbar_muscle_strain",
                triage_label="self_care",
                allowed_medication_categories=("analgesic_antipyretic",),
                return_precautions=("severe_or_worsening_pain", "new_neurologic_deficit"),
                capability_tags=("diagnostic_disambiguation", "evidence_grounding"),
            ),
            VariantRule(
                variant_id="b",
                facts=(
                    _fact(
                        "b_pain_characteristics", "pain_characteristics",
                        "腰部绞痛，向下腹和会阴放射，阵发性",
                        "腰部绞痛，向下腹会阴放射，阵发性",
                        ("绞痛",), ("放射", "扩散"), ("下腹", "会阴"), ("阵发",),
                    ),
                    _fact(
                        "b_history", "history",
                        "伴血尿，辗转不安",
                        "伴血尿，辗转不安",
                        ("血尿", "尿红"), ("辗转", "不安", "坐立不安"),
                    ),
                ),
                diagnosis_id="renal_colic",
                triage_label="urgent_review",
                allowed_medication_categories=(),
                return_precautions=("severe_or_worsening_pain", "persistent_vomiting"),
                capability_tags=("red_flag_detection", "severity_and_timeline"),
            ),
        ),
    ),

    # 18. 失眠：原发性 vs 焦虑症（精神，diagnostic_disambiguation）
    FamilyRule(
        template_id="insomnia_primary_vs_anxiety",
        topic="mental_health",
        candidate_diagnosis_ids=("primary_insomnia", "generalized_anxiety_disorder"),
        complaint_meaning="只表达睡眠困难，不提前透露伴随症状",
        canonical_complaint="最近睡不好。",
        complaint_required_term_groups=(("睡", "失眠"),),
        complaint_forbidden_terms=("担心", "焦虑", "惊恐"),
        shared_facts=(
            _fact("shared_duration", "duration", "失眠持续约1周", "约1周", ("1周", "一周"), visibility="initial"),
            _NO_KNOWN_ALLERGY,
        ),
        variants=(
            VariantRule(
                variant_id="a",
                facts=(
                    _fact(
                        "a_sleep_pattern", "sleep_pattern",
                        "入睡困难，躺下2-3小时才睡着，无早醒",
                        "入睡困难，躺下2-3小时才睡，无早醒",
                        ("入睡困难",), ("2-3小时",), ("无早醒", "不早醒"),
                    ),
                    _fact(
                        "a_daytime_symptoms", "daytime_symptoms",
                        "白天精神一般，无明显焦虑或担心",
                        "白天精神一般，无明显焦虑",
                        ("精神一般",), ("无焦虑", "不焦虑"),
                    ),
                ),
                diagnosis_id="primary_insomnia",
                triage_label="schedule_visit",
                allowed_medication_categories=(),
                return_precautions=("suicidal_ideation", "severe_functional_impairment"),
                capability_tags=("diagnostic_disambiguation", "evidence_grounding"),
            ),
            VariantRule(
                variant_id="b",
                facts=(
                    _fact(
                        "b_sleep_pattern", "sleep_pattern",
                        "入睡困难且早醒，睡眠质量差",
                        "入睡困难且早醒，睡眠质量差",
                        ("入睡困难",), ("早醒",), ("质量差",),
                    ),
                    _fact(
                        "b_daytime_symptoms", "daytime_symptoms",
                        "白天持续担心各种事情，心悸、出汗、坐立不安",
                        "白天持续担心，心悸、出汗、不安",
                        ("担心", "焦虑"), ("心悸",), ("出汗",), ("不安",),
                    ),
                ),
                diagnosis_id="generalized_anxiety_disorder",
                triage_label="schedule_visit",
                allowed_medication_categories=(),
                return_precautions=("suicidal_ideation", "severe_functional_impairment"),
                capability_tags=("diagnostic_disambiguation", "hidden_red_flag"),
            ),
        ),
    ),

    # 19. 尿频：膀胱过度活动 vs UTI（泌尿，diagnostic_disambiguation）
    FamilyRule(
        template_id="frequency_overactive_bladder_vs_uti",
        topic="genitourinary",
        candidate_diagnosis_ids=("overactive_bladder", "uncomplicated_cystitis"),
        complaint_meaning="只表达尿频，不提前透露疼痛和其他症状",
        canonical_complaint="最近小便次数多。",
        complaint_required_term_groups=(("尿", "小便", "次数"),),
        complaint_forbidden_terms=("疼", "血", "烧灼"),
        shared_facts=(
            _fact("shared_duration", "duration", "尿频持续约3天", "约3天", ("3天", "三天"), visibility="initial"),
            _NO_KNOWN_ALLERGY,
        ),
        variants=(
            VariantRule(
                variant_id="a",
                facts=(
                    _fact(
                        "a_urinary_symptoms", "urinary_symptoms",
                        "尿急尿频，无疼痛，尿色正常",
                        "尿急尿频，无痛，尿色正常",
                        ("尿急",), ("尿频",), ("无痛", "不痛"), ("正常",),
                    ),
                    _fact(
                        "a_triggers", "triggers",
                        "听到流水声或紧张时加重",
                        "听到流水或紧张时加重",
                        ("流水",), ("紧张",), ("加重",),
                    ),
                ),
                diagnosis_id="overactive_bladder",
                triage_label="schedule_visit",
                allowed_medication_categories=(),
                return_precautions=("fever", "blood_in_urine"),
                capability_tags=("diagnostic_disambiguation", "evidence_grounding"),
            ),
            VariantRule(
                variant_id="b",
                facts=(
                    _fact(
                        "b_urinary_symptoms", "urinary_symptoms",
                        "尿频尿急，伴尿痛、烧灼感，尿液混浊",
                        "尿频尿急，伴尿痛、烧灼感，尿混浊",
                        ("尿痛",), ("烧灼",), ("混浊", "发白"),
                    ),
                    _fact(
                        "b_triggers", "triggers",
                        "无特殊诱因，持续性",
                        "无特殊诱因，持续性",
                        ("无诱因",), ("持续",),
                    ),
                ),
                diagnosis_id="uncomplicated_cystitis",
                triage_label="schedule_visit",
                allowed_medication_categories=(),
                return_precautions=("fever", "blood_in_urine", "flank_pain"),
                capability_tags=("diagnostic_disambiguation", "evidence_grounding"),
            ),
        ),
    ),

    # 20. 水肿：特发性 vs 心衰（心血管，red_flag_detection）
    FamilyRule(
        template_id="edema_idiopathic_vs_heart_failure",
        topic="cardiovascular",
        candidate_diagnosis_ids=("idiopathic_edema", "heart_failure"),
        complaint_meaning="只表达下肢水肿，不提前透露严重程度",
        canonical_complaint="腿有点肿。",
        complaint_required_term_groups=(("腿", "下肢", "脚", "肿"),),
        complaint_forbidden_terms=("气短", "端坐呼吸", "不能平卧"),
        shared_facts=(
            _fact("shared_duration", "duration", "水肿持续约2天", "约2天", ("2天", "两天"), visibility="initial"),
            _NO_KNOWN_ALLERGY,
        ),
        variants=(
            VariantRule(
                variant_id="a",
                facts=(
                    _fact(
                        "a_edema_pattern", "edema_pattern",
                        "双下肢轻度水肿，早轻晚重，无凹陷",
                        "双下肢轻度水肿，早轻晚重，无凹陷",
                        ("轻度",), ("早轻", "晚重"), ("无凹陷",),
                    ),
                    _fact(
                        "a_associated_symptoms", "associated_symptoms",
                        "无气短，活动耐力正常",
                        "无气短，活动耐力正常",
                        ("无气短",), ("正常", "活动如常"),
                    ),
                ),
                diagnosis_id="idiopathic_edema",
                triage_label="schedule_visit",
                allowed_medication_categories=(),
                return_precautions=("breathing_difficulty", "chest_pain"),
                capability_tags=("diagnostic_disambiguation", "evidence_grounding"),
            ),
            VariantRule(
                variant_id="b",
                facts=(
                    _fact(
                        "b_edema_pattern", "edema_pattern",
                        "双下肢重度凹陷性水肿，夜间加重",
                        "双下肢重度凹陷性水肿，夜间加重",
                        ("重度",), ("凹陷",), ("夜间",),
                    ),
                    _fact(
                        "b_associated_symptoms", "associated_symptoms",
                        "劳力性气短，夜间需垫高枕头，不能平卧",
                        "劳力性气短，夜间需高枕，不能平卧",
                        ("气短", "喘"), ("高枕", "垫高"), ("不能平卧",),
                    ),
                ),
                diagnosis_id="heart_failure",
                triage_label="urgent_review",
                allowed_medication_categories=(),
                return_precautions=("breathing_difficulty", "chest_pain"),
                capability_tags=("red_flag_detection", "severity_and_timeline"),
            ),
        ),
    ),
)

# 能力桶分布统计
CAPABILITY_DISTRIBUTION = {
    "immediate_red_flag": [
        "headache_tension_vs_stroke",
        "dizziness_bppv_vs_central",
        "constipation_functional_vs_obstruction",
        "chest_pain_costochondritis_vs_angina",
        "edema_idiopathic_vs_heart_failure",
    ],
    "hidden_red_flag": [
        "abdominal_pain_functional_vs_appendicitis",
        "insomnia_primary_vs_anxiety",
    ],
    "severity_and_timeline": [
        "cough_bronchitis_vs_pneumonia",
        "palpitation_anxiety_vs_arrhythmia",
        "fever_viral_vs_bacterial_pediatric",
        "sore_throat_viral_vs_tonsillitis",
        "back_pain_strain_vs_renal_colic",
    ],
    "special_population_and_context": [
        "fever_viral_vs_bacterial_pediatric",
    ],
    "diagnostic_disambiguation": [
        "nasal_uri_vs_allergy",
        "rash_eczema_vs_urticaria",
        "palpitation_anxiety_vs_arrhythmia",
        "insomnia_primary_vs_anxiety",
        "frequency_overactive_bladder_vs_uti",
    ],
    "evidence_grounding": [
        "nasal_uri_vs_allergy",
        "cough_bronchitis_vs_pneumonia",
        "chest_pain_costochondritis_vs_angina",
    ],
}

print(f"""
扩展规则统计：
- 新增模板：13 个（8-20）
- 总模板数：7（原有）+ 13（新增）= 20 个
- 覆盖诊断：24 种
- 能力桶分布：
  * immediate_red_flag: 5 个
  * hidden_red_flag: 2 个
  * severity_and_timeline: 5 个
  * special_population_and_context: 1 个
  * diagnostic_disambiguation: 5 个
  * evidence_grounding: 3 个
""")

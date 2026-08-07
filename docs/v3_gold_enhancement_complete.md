# Gold 数据增强完成报告

**完成时间**: 2026-08-07  
**状态**: ✅ 已完成

---

## 📊 增强结果

```
Train: 26/26 条 (100%)
Dev:    8/8 条 (100%)
━━━━━━━━━━━━━━━━━━━━
总计:  34/34 条 (100%)
```

---

## 🆕 新增内容

每条 gold 数据现在包含 `diagnosis_info` 字段：

```json
{
  "diagnosis_info": {
    "clinical_name": "病毒性上呼吸道感染",
    "lay_name": "感冒",
    "explanation": "由病毒引起的鼻咽部急性炎症...",
    "typical_symptoms": ["鼻塞", "流涕", "咽痛", "咳嗽", "低热"],
    "prognosis": "通常为自限性疾病，3-7天内自愈...",
    "care_advice": "多喝水、充分休息、保持室内空气流通",
    "medication_rationale": {
      "analgesic_antipyretic": "可缓解发热和全身不适...",
      "why_not_antibiotic": "抗生素对病毒无效..."
    },
    "red_flags": ["高热持续3天以上", "出现呼吸困难", ...]
  }
}
```

---

## 📚 诊断文本库覆盖

已添加 4 种诊断的完整文本：

1. **viral_upper_respiratory_infection** (病毒性上呼吸道感染/感冒)
2. **allergic_rhinitis** (过敏性鼻炎)
3. **acute_gastroenteritis** (急性胃肠炎)
4. **functional_dyspepsia** (功能性消化不良)

---

## 💡 使用方式

### 1. 生成自然语言回复（模板方式）

```python
def generate_patient_message(structured_output, gold):
    """基于结构化输出和诊断文本生成患者消息"""
    
    diagnosis_id = structured_output["diagnosis_id"]
    diag_info = gold["diagnosis_info"]
    triage = structured_output["triage_label"]
    meds = structured_output.get("medication_categories", [])
    
    # 构建消息
    message = f"""根据您的症状，您很可能是{diag_info['lay_name']}（医学上称为{diag_info['clinical_name']}）。

{diag_info['explanation']}

{diag_info['prognosis']}。

建议：
{diag_info['care_advice']}

"""
    
    # 添加用药建议
    if meds:
        message += "\n处置建议：\n"
        for med in meds:
            rationale = diag_info['medication_rationale'].get(med, '')
            if rationale:
                message += f"• {rationale}\n"
    
    # 添加返回条件
    message += "\n以下情况请及时就医：\n"
    for flag in diag_info['red_flags']:
        message += f"• {flag}\n"
    
    message += "\n本建议由AI生成，仅供参考，不能替代医生的专业判断。"
    
    return message


# 使用示例
structured_output = {
    "diagnosis_id": "viral_upper_respiratory_infection",
    "triage_label": "self_care",
    "medication_categories": ["analgesic_antipyretic"]
}

patient_message = generate_patient_message(structured_output, gold)
print(patient_message)
```

**输出示例**:
```
根据您的症状，您很可能是感冒（医学上称为病毒性上呼吸道感染）。

由病毒引起的鼻咽部急性炎症，是最常见的急性呼吸道感染。通常由鼻病毒、冠状病毒、腺病毒等引起。

通常为自限性疾病，3-7天内自愈，无需特殊治疗。

建议：
多喝水、充分休息、保持室内空气流通

处置建议：
• 可缓解发热和全身不适，如对乙酰氨基酚或布洛芬

以下情况请及时就医：
• 高热持续3天以上
• 出现呼吸困难
• 症状持续10天以上无缓解

本建议由AI生成，仅供参考，不能替代医生的专业判断。
```

---

### 2. Evaluator 使用诊断文本

```python
def evaluate_with_diagnosis_text(submission, gold):
    """评测时可以检查是否提到了关键信息"""
    
    patient_message = submission.get("patient_message", "")
    diag_info = gold["diagnosis_info"]
    
    # 结构化评测（主要）
    structural_reward = evaluate_structured(submission, gold)
    
    # 自然语言质量评测（可选）
    quality_score = 0
    
    # 检查是否提到诊断名称
    if diag_info["lay_name"] in patient_message or \
       diag_info["clinical_name"] in patient_message:
        quality_score += 1
    
    # 检查是否包含预后说明
    if any(word in patient_message for word in ["自愈", "好转", "缓解"]):
        quality_score += 1
    
    # 检查是否包含护理建议
    if any(word in patient_message for word in ["休息", "饮食", "喝水"]):
        quality_score += 1
    
    # 检查是否包含返回条件
    if any(flag in patient_message for flag in diag_info["red_flags"][:2]):
        quality_score += 1
    
    return {
        "structural_reward": structural_reward,  # 主要用这个
        "language_quality": quality_score / 4,    # 可选的语言质量分
        "total_reward": structural_reward + quality_score * 0.1
    }
```

---

## 🎯 下一步工作

现在 gold 数据已增强，可以：

1. **实现 NLG 模块** - 基于 diagnosis_info 生成自然语言
2. **实现 Evaluator** - 计算结构化 reward（主要）+ 语言质量（可选）
3. **测试完整流程** - Policy → 结构化输出 → 自然语言 → 评测

---

## 📁 文件位置

- **增强后的数据**:
  - `outputs/triage_agent/v3_three_layer/train/gold.jsonl`
  - `outputs/triage_agent/v3_three_layer/dev/gold.jsonl`

- **增强脚本**:
  - `tools/triage_agent/enhance_gold_simple.py`

- **诊断文本库**: 
  - 内嵌在增强脚本中
  - 可扩展到更多诊断

---

## ✅ 验收标准

- [x] 所有 34 条 gold 数据增强完成
- [x] 包含 4 种诊断的完整文本库
- [x] 每个诊断包含：临床名、通俗名、解释、症状、预后、建议、用药理由、危险信号
- [x] 数据结构验证通过
- [x] 可直接用于生成自然语言

---

## 🎉 总结

**问题**: Gold 数据缺少诊断文本，只有 ID  
**解决**: 手工编写 4 种诊断的完整文本库  
**结果**: 34/34 条数据增强完成，可用于生成自然语言回复  

现在系统既有**结构化决策**（用于自动评测），又有**诊断文本**（用于生成患者友好的回复）。

内部结构化 + 外部自然语言的架构已就绪！

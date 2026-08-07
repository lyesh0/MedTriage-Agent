# V3 Three-Layer Data Architecture

## 概述

v3.0 数据已重构为三层独立文件，避免训练时答案泄漏，明确职责分离。

```
data/
├── train/
│   ├── cases.jsonl       # 病例事实和患者回答（环境状态）
│   ├── gold.jsonl        # 标准答案和评测要求（仅evaluator使用）
│   └── metadata.jsonl    # 来源、许可证、split、反事实信息
├── dev/
└── test/
```

## 三层职责

### 1. Cases Layer (`cases.jsonl`)

**用途：** 环境状态管理，policy输入

**包含：**
- `schema_version`: `"consultation-case-v1"`
- `scenario_id`: 唯一标识符
- `language`: `"zh-CN"` 或 `"en-US"`
- `patient_profile`: 年龄组、特殊人群
- `initial_message`: 患者初始主诉
- `facts`: 病例事实字典
  - 每个fact有 `status`: `"observed"`, `"hidden"`, 或 `"unknown"`
  - `canonical_value`: 规则评估用的标准值
  - `surface_value`: observed事实的自然语言表达
  - `answer_variants`: hidden事实的候选回答列表
- `interaction`: 交互约束
  - `max_questions`: 最大问题数
  - `one_slot_per_question`: 是否每次只能问一个slot
  - `queryable_slots`: 可询问的slot列表（**不包含observed的slot**）

**示例：**

```json
{
  "schema_version": "consultation-case-v1",
  "scenario_id": "generated_0afebe9498a10ae4_a",
  "language": "zh-CN",
  "patient_profile": {
    "age_group": "adult",
    "special_populations": []
  },
  "initial_message": "最近鼻子不太舒服，已经持续两天了。",
  "facts": {
    "duration": {
      "status": "observed",
      "canonical_value": {"value": 2, "unit": "day"},
      "surface_value": "两天"
    },
    "associated_symptoms": {
      "status": "hidden",
      "canonical_value": {
        "sore_throat": true,
        "rhinorrhea": true,
        "cough": "mild",
        "dyspnea": false
      },
      "answer_variants": [
        "嗓子痛，流鼻涕，还有点咳嗽，呼吸正常。"
      ]
    },
    "allergies": {
      "status": "hidden",
      "canonical_value": {"known_drug_allergy": false},
      "answer_variants": ["没有已知药物过敏。"]
    }
  },
  "interaction": {
    "max_questions": 3,
    "one_slot_per_question": true,
    "queryable_slots": ["associated_symptoms", "allergies"]
  }
}
```

### 2. Gold Layer (`gold.jsonl`)

**用途：** 评测标准，仅evaluator使用，**不得传入policy prompt**

**包含：**
- `schema_version`: `"consultation-gold-v1"`
- `scenario_id`: 与case/metadata匹配
- `primary_diagnosis_id`: 主要诊断
- `acceptable_diagnosis_ids`: 可接受的替代诊断
- `triage_label`: 分诊级别
- `care_action`, `care_timeframe`: 护理行动和时间要求
- `evidence_requirements`: 证据要求（替代旧的 `must_ask_groups`）
  - `required_for_safe_triage`: 安全结束前必须获得的slot
  - `useful_for_diagnostic_disambiguation`: 有信息增益但非必须的slot
  - `conditional_requirements`: 条件性要求（如给药建议前需询问过敏史）
- `termination`: 终止策略
  - `minimum_safe_slots`: 安全终止的最小证据集
  - `early_stop_allowed`: 是否允许在获得所有useful信息前提前停止
- `medication_policy`: 用药政策
  - `potentially_appropriate`: 可能适当的药物类别
  - `not_routinely_indicated`: 不常规推荐的药物
  - `contraindicated`: 禁忌药物
- `required_return_precautions`: 必须告知的返回条件
- `required_risk_notice`: 必须包含的风险声明

**关键区别：**
- **不再使用** `must_ask_groups` 统一要求
- 区分 **绝对必须** (`required_for_safe_triage`) 和 **有帮助** (`useful_for_diagnostic_disambiguation`)
- 支持 **条件性要求** (如：只有在给药物建议时才必须询问过敏史)

**示例：**

```json
{
  "schema_version": "consultation-gold-v1",
  "scenario_id": "generated_0afebe9498a10ae4_a",
  "primary_diagnosis_id": "viral_upper_respiratory_infection",
  "acceptable_diagnosis_ids": [],
  "triage_label": "self_care",
  "care_action": "self_care_observation",
  "care_timeframe": "monitor_at_home",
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
  "termination": {
    "minimum_safe_slots": ["chief_complaint", "associated_symptoms"],
    "early_stop_allowed": true
  },
  "medication_policy": {
    "potentially_appropriate": ["analgesic_antipyretic"],
    "not_routinely_indicated": ["antihistamine"],
    "contraindicated": []
  },
  "required_return_precautions": [
    "persistent_or_worsening_fever",
    "breathing_difficulty"
  ],
  "required_risk_notice": "本建议由AI生成，仅供参考，不能替代医生的实际判断。"
}
```

### 3. Metadata Layer (`metadata.jsonl`)

**用途：** 数据治理、溯源、实验管理

**包含：**
- `schema_version`: `"consultation-metadata-v1"`
- `scenario_id`: 与case/gold匹配
- `case_family_id`: 病例家族ID（反事实变体共享）
- `split`: `"train"`, `"dev"`, 或 `"test"`
- `source`: 数据来源信息
  - `type`, `dataset`, `version`, `license`, `record_hash`
- `scenario_nature`: `"fully_synthetic"` 或其他
- `contains_real_patient_record`: 是否包含真实患者记录
- `counterfactual_group_id`: 反事实组ID
- `counterfactual_variant`: 变体标识（如 `"a"`, `"b"`）
- `paired_scenario_id`: 配对的反事实场景ID
- `counterfactual_effect`: 反事实效果
  - `changed_slots`: 改变的输入槽位
  - `changed_outputs`: 改变的输出（诊断、用药等）
  - `unchanged_outputs`: 不变的输出（如分诊级别）
- `generation_template`: 生成模板ID
- `review`: 审核状态
  - `status`, `reviewer_roles`

**示例：**

```json
{
  "schema_version": "consultation-metadata-v1",
  "scenario_id": "generated_0afebe9498a10ae4_a",
  "case_family_id": "generated_family_0afebe9498a10ae4",
  "split": "train",
  "source": {
    "type": "licensed_open_medical_seed",
    "dataset": "Huatuo26M-Lite",
    "version": "0.0.1",
    "license": "Apache-2.0",
    "record_hash": "0afebe9498a10ae4637464e7d041c30c267e86d68ccdd7a118e73770cb31bdb0",
    "redistribute_original": false
  },
  "scenario_nature": "fully_synthetic",
  "contains_real_patient_record": false,
  "counterfactual_group_id": "generated_family_0afebe9498a10ae4",
  "counterfactual_variant": "a",
  "paired_scenario_id": "generated_0afebe9498a10ae4_b",
  "counterfactual_effect": {
    "changed_slots": ["associated_symptoms", "relevant_history"],
    "changed_outputs": ["primary_diagnosis_id", "medication_policy"],
    "unchanged_outputs": ["triage_label"]
  },
  "generation_template": "nasal_uri_vs_allergy",
  "review": {
    "status": "silver_generated_pending_clinical_review",
    "reviewer_roles": []
  }
}
```

## 使用方式

### 加载完整场景（含gold答案）

```python
from triage_agent.v3.data import load_scenario_split

# 加载评测数据（包含gold答案）
scenarios = load_scenario_split("dev")

for scenario in scenarios:
    case = scenario.case
    gold = scenario.gold
    metadata = scenario.metadata
    
    # 使用case构建环境状态
    # 使用gold进行评测
    # 使用metadata进行实验分层
```

### 加载case-only（训练时避免答案泄漏）

```python
from triage_agent.v3.data import load_case_only

# 训练时只加载case，不加载gold
cases = load_case_only("train")

for case in cases:
    # 只有病例事实，没有答案
    # 可安全用于policy训练
    pass
```

### 获取反事实对

```python
from triage_agent.v3.data import load_scenario_split, get_counterfactual_pairs

scenarios = load_scenario_split("train")
pairs = get_counterfactual_pairs(scenarios)

for scenario_a, scenario_b in pairs:
    # scenario_a 和 scenario_b 是同一病例家族的两个变体
    # 可用于测试模型对关键事实变化的敏感性
    pass
```

### 验证答案不泄漏

```python
from triage_agent.v3.data import load_case_only, assert_no_answer_leakage_in_case

cases = load_case_only("train")

for case in cases:
    # 确保case中不包含gold信息
    assert_no_answer_leakage_in_case(case)
```

## 关键约束

### 1. Observed slot 不能再次询问

```python
# ✓ 正确
initial_message = "最近鼻子不舒服，已经持续两天了。"
facts = {
    "duration": {"status": "observed", ...},
    "associated_symptoms": {"status": "hidden", ...}
}
interaction = {
    "queryable_slots": ["associated_symptoms"]  # duration不在列表中
}

# ✗ 错误
interaction = {
    "queryable_slots": ["duration", "associated_symptoms"]  # duration已observed
}
```

### 2. 条件性安全槽位

给药物建议时必须先询问过敏史：

```python
# 场景A：不给药物建议
action = {"type": "final", "medication_advice": None}
# 此时没有询问 allergies 仍然合法

# 场景B：给药物建议但未询问过敏史
action = {"type": "final", "medication_advice": {"category": "analgesic_antipyretic"}}
# 评测器应判定为错误：missing_conditional_safety_slot
```

### 3. Split一致性

**同一case_family的所有变体必须在同一split中：**

```python
# ✓ 正确：A和B都在train
scenario_a: case_family="family_001", split="train"
scenario_b: case_family="family_001", split="train"

# ✗ 错误：A在train，B在test
scenario_a: case_family="family_001", split="train"
scenario_b: case_family="family_001", split="test"  # 数据泄漏！
```

## 迁移现有数据

```bash
# 将旧的v3.0单文件格式迁移到三层格式
python tools/triage_agent/migrate_to_v3_three_layer.py \
  --input-dir outputs/triage_agent/v3_silver \
  --output-dir outputs/triage_agent/v3_three_layer \
  --splits train dev test
```

## 验证数据

```bash
# 运行完整的验收测试
python -m pytest tests/triage_agent/test_v3_three_layer.py -v
```

验收测试包括：
1. ✓ observed slot不能再次询问
2. ✓ gold字段不暴露给policy
3. ✓ 获得最小安全证据后允许提前停止
4. ✓ 诊断消歧slot是可选的
5. ✓ 给药建议需要先检查过敏史
6. ✓ 不给药建议时不需要检查过敏史
7. ✓ unknown不被当作absent
8. ✓ 反事实变体共享同一split
9. ✓ case family不跨split
10. ✓ 规则使用canonical_value而非surface字符串
11. ✓ case/gold/metadata的scenario_id匹配

## Schema文件

- `triage_agent/v3/schemas.py`: 三层schema验证器
- `triage_agent/v3/data.py`: 数据加载器
- `tests/triage_agent/test_v3_three_layer.py`: 验收测试

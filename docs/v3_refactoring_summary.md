# V3 Three-Layer Architecture Refactoring Summary

## 完成时间
2026-08-07

## 问题背景

旧的 v3.0 单文件格式存在以下问题：
1. **答案泄漏风险**：单条 JSON 同时包含病例事实和标准答案，训练时容易泄漏
2. **职责混杂**：环境状态、评测标准、数据治理信息混在一起
3. **字段冲突**：`must_ask_groups` 无法区分"绝对必须"和"有帮助但非必须"的证据
4. **条件性要求缺失**：无法表达"只有在给药物建议时才必须询问过敏史"
5. **数据治理困难**：来源、许可证、反事实信息与核心数据混杂

## 解决方案

将单文件拆分为三层独立文件，通过 `scenario_id` 关联：

```
data/
├── cases.jsonl       # 病例事实和患者回答（环境读取）
├── gold.jsonl        # 标准答案和评测要求（仅evaluator读取）
└── metadata.jsonl    # 来源、许可证、split、反事实和审核信息
```

## 已完成的工作

### 1. Schema 定义 (`triage_agent/schemas_v3.py`)

创建了三个独立的 schema 验证器：
- `validate_case()`: 验证 cases.jsonl 格式
- `validate_gold()`: 验证 gold.jsonl 格式
- `validate_metadata()`: 验证 metadata.jsonl 格式

关键验证逻辑：
- Observed slots 不能出现在 queryable_slots 中
- Case 层不能包含诊断、分诊、用药答案
- Gold 层区分三类证据要求：required_for_safe_triage, useful_for_diagnostic_disambiguation, conditional_requirements
- Metadata 层确保 case_family_id 的所有变体在同一 split 中

### 2. 数据迁移脚本 (`tools/triage_agent/migrate_to_v3_three_layer.py`)

实现功能：
- 读取旧的 v3.0 单文件格式
- 拆分为 cases/gold/metadata 三层
- 转换 `hidden_facts` → `facts` 字典（带 status: observed/hidden/unknown）
- 转换 `must_ask_groups` → 结构化的 evidence_requirements
- 提取条件性要求（medication_advice → 需要 allergies）
- 验证 scenario_id 在三个文件中一致
- 检查 case_family 不跨 split

运行结果：
- Train: 26 条记录成功迁移
- Dev: 8 条记录成功迁移
- Test: 0 条（待临床审核）

### 3. 数据加载器 (`triage_agent/scenario_data_v3.py`)

提供统一接口加载三层数据：

```python
# 加载完整场景（含gold）
scenarios = load_scenario_split("train")

# 只加载case（训练时避免答案泄漏）
cases = load_case_only("train")

# 提取反事实对
pairs = get_counterfactual_pairs(scenarios)

# 验证答案不泄漏
assert_no_answer_leakage_in_case(case)
```

### 4. 验收测试 (`tests/triage_agent/test_v3_three_layer.py`)

实现了所有 11 个验收标准：

✓ 1. observed slot 不能再次询问
✓ 2. gold 字段不暴露给 policy
✓ 3. 获得最小安全证据后允许提前停止
✓ 4. 诊断消歧 slot 是可选的
✓ 5. 给药建议需要先检查过敏史
✓ 6. 不给药建议时不需要检查过敏史
✓ 7. unknown 不被当作 absent
✓ 8. 反事实变体共享同一 split
✓ 9. case family 不跨 split
✓ 10. 规则使用 canonical_value 而非 surface 字符串
✓ 11. case/gold/metadata 的 scenario_id 匹配

所有测试通过（19/19）。

### 5. 文档 (`docs/v3_three_layer_architecture.md`)

完整的使用指南，包括：
- 三层职责说明
- Schema 示例
- 使用方式
- 关键约束
- 迁移命令
- 验证命令

### 6. README 更新

在主 README 中添加了 v3 三层架构的说明，链接到详细文档。

## 数据结构对比

### 旧格式 (v3.0 单文件)

```json
{
  "scenario_id": "...",
  "hidden_facts": [...],
  "allowed_slots": [...],
  "must_ask_groups": [[...]],  // 无法区分必须 vs 有帮助
  "gold": {
    "primary_diagnosis_id": "...",  // 答案泄漏风险
    "triage_label": "...",
    "required_medication_safety_slots": [...]  // 与 must_ask_groups 混杂
  },
  "source": {...},  // 治理信息混在核心数据中
  "counterfactual_pair_id": "..."
}
```

### 新格式 (v3 三层)

**cases.jsonl:**
```json
{
  "scenario_id": "...",
  "facts": {
    "duration": {
      "status": "observed",  // 明确状态
      "canonical_value": {"value": 2, "unit": "day"},
      "surface_value": "两天"
    },
    "associated_symptoms": {
      "status": "hidden",
      "canonical_value": {...},
      "answer_variants": [...]
    }
  },
  "interaction": {
    "queryable_slots": ["associated_symptoms"]  // 不包含 observed 的 slot
  }
}
```

**gold.jsonl:**
```json
{
  "scenario_id": "...",
  "primary_diagnosis_id": "...",  // 独立文件，不泄漏
  "evidence_requirements": {
    "required_for_safe_triage": ["associated_symptoms"],  // 明确区分
    "useful_for_diagnostic_disambiguation": ["relevant_history"],
    "conditional_requirements": [  // 新增条件性要求
      {"condition": "medication_advice_provided", "required_slots": ["allergies"]}
    ]
  }
}
```

**metadata.jsonl:**
```json
{
  "scenario_id": "...",
  "case_family_id": "...",
  "split": "train",  // 确保 family 不跨 split
  "source": {...},  // 数据治理信息独立
  "counterfactual_effect": {
    "changed_slots": [...],
    "changed_outputs": [...]
  }
}
```

## 关键设计决策

### 1. Fact 状态系统

- `observed`: 在 initial_message 中已知，不能再询问
- `hidden`: 需要询问才能获得
- `unknown`: 患者不知道（区别于明确的阴性结果）

### 2. 证据要求分层

不再使用统一的 `must_ask_groups`，改为：

- **required_for_safe_triage**: 安全结束前必须获得
- **useful_for_diagnostic_disambiguation**: 有信息增益，但不是所有轨迹都必须问
- **conditional_requirements**: 只有触发某种行为时才必须询问

示例：
- `associated_symptoms` → required_for_safe_triage（必须）
- `relevant_history` → useful_for_diagnostic_disambiguation（有帮助）
- `allergies` → conditional（只有给药建议时必须）

### 3. 职责分离

| 层 | 用途 | 可见性 |
|---|---|---|
| Cases | 环境状态管理 | Policy + Evaluator |
| Gold | 评测标准 | **仅 Evaluator** |
| Metadata | 数据治理 | 实验管理系统 |

### 4. Split 一致性

同一 `case_family_id` 或 `counterfactual_group_id` 的所有样本必须在同一 split 中，避免：
- 反事实变体 A 在 train，变体 B 在 test（数据泄漏）
- 同一病例家族跨 split（评测不公平）

## 向后兼容性

- 旧的 `triage_agent/schemas.py` 和 `triage_agent/scenario_data.py` 保留不变
- 新代码使用 `schemas_v3.py` 和 `scenario_data_v3.py`
- 迁移脚本可将旧数据转换为新格式
- 测试覆盖两种格式

## 下一步工作

需要修改以支持新格式：

1. **环境状态管理** (`triage_agent/environment.py`)
   - 从 cases.jsonl 读取 facts
   - 根据 status 判断哪些 slot 已 observed
   - 使用 queryable_slots 验证询问合法性

2. **Evaluator** (`triage_agent/evaluators.py`)
   - 从 gold.jsonl 读取评测标准
   - 实现条件性要求检查
   - 区分 required vs useful 证据

3. **数据生成脚本** (`tools/triage_agent/construct_silver_data.py`)
   - 直接生成三层格式
   - 确保 observed slot 正确标记
   - 自动推断条件性要求

4. **GRPO 训练脚本** (`tools/triage_agent/train_grpo.py`)
   - 使用 `load_case_only()` 避免答案泄漏
   - 验证 policy 输入不包含 gold 信息

5. **Prompt 构造逻辑**
   - 从 case 构造 initial observation
   - 标记 observed facts
   - 列出 queryable_slots

## 验证结果

### 数据完整性
```
✓ Train: 26 scenarios, 13 counterfactual pairs
✓ Dev: 8 scenarios, 4 counterfactual pairs
✓ All scenario_ids match across case/gold/metadata
✓ No case_family crosses split boundaries
```

### Schema 验证
```
✓ All cases validate against consultation-case-v1
✓ All golds validate against consultation-gold-v1
✓ All metadatas validate against consultation-metadata-v1
```

### 答案泄漏检查
```
✓ No primary_diagnosis_id in cases
✓ No triage_label in cases
✓ No medication_policy in cases
✓ No required_for_safe_triage in cases
✓ No minimum_safe_slots in cases
```

### 测试覆盖
```
19 tests, 19 passed, 0 failed
- TestObservedSlotCannotBeAskedAgain: 2/2 passed
- TestGoldFieldsNotExposedToPolicy: 2/2 passed
- TestEarlyStopAllowedAfterMinimumEvidence: 2/2 passed
- TestDisambiguationSlotIsOptional: 1/1 passed
- TestMedicationRequiresAllergyCheck: 1/1 passed
- TestNoMedicationDoesNotRequireAllergyCheck: 1/1 passed
- TestUnknownNotTreatedAsAbsent: 1/1 passed
- TestCounterfactualVariantsShareSplit: 1/1 passed
- TestCaseFamilyDoesNotCrossSplit: 1/1 passed
- TestRulesUseCanonicalValues: 2/2 passed
- TestCaseGoldMetadataHaveMatchingScenarioId: 2/2 passed
- TestSchemaValidation: 3/3 passed
```

## 文件清单

新增文件：
- `triage_agent/schemas_v3.py` - 三层 schema 验证器
- `triage_agent/scenario_data_v3.py` - 三层数据加载器
- `tools/triage_agent/migrate_to_v3_three_layer.py` - 数据迁移脚本
- `tests/triage_agent/test_v3_three_layer.py` - 验收测试
- `docs/v3_three_layer_architecture.md` - 使用文档
- `docs/v3_refactoring_summary.md` - 本文档

修改文件：
- `README.md` - 添加 v3 三层架构说明

数据输出：
- `outputs/triage_agent/v3_three_layer/train/cases.jsonl` (26 条)
- `outputs/triage_agent/v3_three_layer/train/gold.jsonl` (26 条)
- `outputs/triage_agent/v3_three_layer/train/metadata.jsonl` (26 条)
- `outputs/triage_agent/v3_three_layer/dev/cases.jsonl` (8 条)
- `outputs/triage_agent/v3_three_layer/dev/gold.jsonl` (8 条)
- `outputs/triage_agent/v3_three_layer/dev/metadata.jsonl` (8 条)

## 结论

v3 三层架构重构成功完成，所有验收标准通过。新架构：

1. **避免答案泄漏**：cases.jsonl 不包含诊断、分诊、用药答案
2. **职责明确**：环境状态、评测标准、数据治理完全分离
3. **支持条件性要求**：可表达"给药建议前必须询问过敏史"
4. **区分证据类型**：required vs useful vs conditional
5. **确保 split 一致性**：反事实变体和病例家族不跨 split
6. **可追溯性**：metadata 独立管理数据来源和审核状态

下一步需要修改环境、evaluator 和训练脚本以使用新格式。

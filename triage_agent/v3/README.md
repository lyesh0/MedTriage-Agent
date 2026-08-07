# V3 Three-Layer Data Architecture

V3 三层数据架构的独立实现，与 V2 代码完全隔离。

## 快速开始

```python
# 导入 v3 模块
from triage_agent.v3.data import load_scenario_split, load_case_only

# 评测时加载完整场景（含 gold 答案）
scenarios = load_scenario_split("dev")
for scenario in scenarios:
    case = scenario.case
    gold = scenario.gold
    metadata = scenario.metadata

# 训练时只加载 case（避免答案泄漏）
cases = load_case_only("train")
for case in cases:
    # 只有病例事实，没有诊断答案
    pass
```

## 模块

- **`schemas.py`**: 三层 schema 验证器
  - `validate_case()` - 验证 cases.jsonl
  - `validate_gold()` - 验证 gold.jsonl
  - `validate_metadata()` - 验证 metadata.jsonl

- **`data.py`**: 数据加载器
  - `load_scenario_split()` - 加载完整场景（含 gold）
  - `load_case_only()` - 只加载 case（训练用）
  - `get_counterfactual_pairs()` - 提取反事实对
  - `assert_no_answer_leakage_in_case()` - 验证无答案泄漏

## 数据格式

```
outputs/triage_agent/v3_three_layer/
├── train/
│   ├── cases.jsonl       # 病例事实和患者回答
│   ├── gold.jsonl        # 标准答案和评测要求（仅 evaluator 用）
│   └── metadata.jsonl    # 来源、许可证、split、反事实信息
├── dev/
└── test/
```

## 关键特性

✅ **避免答案泄漏**: cases.jsonl 不包含诊断、分诊、用药答案  
✅ **条件性要求**: 支持"给药建议前必须询问过敏史"  
✅ **证据分层**: 区分 required / useful / conditional  
✅ **Split 一致性**: 反事实变体在同一 split 中  
✅ **状态区分**: observed / hidden / unknown  

## 文档

- [完整架构文档](../../docs/v3_three_layer_architecture.md)
- [包结构文档](../../docs/v3_package_structure.md)
- [集成路线图](../../docs/v3_integration_roadmap.md)
- [重构总结](../../docs/v3_refactoring_summary.md)

## 测试

```bash
# 运行 v3 测试
python -m pytest tests/triage_agent/test_v3_three_layer.py -v
```

## 数据迁移

```bash
# 从 v2 单文件格式迁移到 v3 三层格式
python tools/triage_agent/migrate_to_v3_three_layer.py \
  --input-dir outputs/triage_agent/v3_silver \
  --output-dir outputs/triage_agent/v3_three_layer
```

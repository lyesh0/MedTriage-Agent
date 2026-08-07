# V3 Package Structure

## 概述

所有 v3 三层数据架构相关代码已组织到独立的 `triage_agent.v3` 子包中，与现有 v2 代码完全隔离。

## 目录结构

```
triage_agent/
├── v3/                          # V3 三层架构子包
│   ├── __init__.py             # 包初始化
│   ├── schemas.py              # 三层 schema 验证器
│   └── data.py                 # 数据加载器
├── environment.py              # V2 环境（保持不变）
├── schemas.py                  # V2 schema（保持不变）
├── scenario_data.py            # V2 数据加载（保持不变）
└── ...                         # 其他 v2 模块

tests/triage_agent/
└── test_v3_three_layer.py      # V3 验收测试

tools/triage_agent/
└── migrate_to_v3_three_layer.py # V3 数据迁移脚本

docs/
├── v3_three_layer_architecture.md  # V3 使用指南
├── v3_refactoring_summary.md       # V3 重构总结
└── v3_integration_roadmap.md       # V3 集成路线图

outputs/triage_agent/
├── v3_silver/                  # V2 单文件格式（旧）
└── v3_three_layer/             # V3 三层格式（新）
    ├── train/
    │   ├── cases.jsonl
    │   ├── gold.jsonl
    │   └── metadata.jsonl
    ├── dev/
    └── test/
```

## 包导入

### V3 模块导入

```python
# 导入 schema 验证器
from triage_agent.v3.schemas import (
    validate_case,
    validate_gold,
    validate_metadata,
    assert_valid_case,
    assert_valid_gold,
    assert_valid_metadata,
    ValidationError,
)

# 导入数据加载器
from triage_agent.v3.data import (
    load_scenario_split,
    load_case_only,
    get_counterfactual_pairs,
    assert_no_answer_leakage_in_case,
    ConsultationScenario,
)

# 或者导入整个模块
from triage_agent.v3 import schemas, data
```

### V2 模块导入（保持不变）

```python
# V2 代码继续使用原有导入路径
from triage_agent.schemas import validate_scenario, assert_valid_scenario
from triage_agent.scenario_data import load_scenario_split
from triage_agent.environment import ConsultationEnv
```

## 版本隔离原则

### ✓ 做到的隔离

1. **代码隔离**：v3 代码在独立的 `triage_agent.v3` 子包中
2. **数据隔离**：v3 数据在 `outputs/triage_agent/v3_three_layer/` 目录
3. **测试隔离**：v3 测试在独立的 `test_v3_three_layer.py` 文件
4. **文档隔离**：v3 文档带 `v3_` 前缀

### ✓ 保持的兼容性

1. **V2 代码完全不变**：现有 environment.py, schemas.py, scenario_data.py 未修改
2. **V2 数据仍可用**：`outputs/triage_agent/v3_silver/` 中的单文件格式数据保留
3. **向后兼容**：旧代码可以继续运行，不受 v3 影响

## Schema 版本

### V3 Schemas

```python
"consultation-case-v1"      # cases.jsonl
"consultation-gold-v1"      # gold.jsonl
"consultation-metadata-v1"  # metadata.jsonl
```

### V2 Schemas (保持不变)

```python
"consultation-agent-v2.0"   # 单文件格式
"consultation-agent-v3.0"   # 单文件格式（旧 v3，即将弃用）
```

## 数据路径

### V3 默认数据路径

```python
# triage_agent/v3/data.py
DEFAULT_V3_DATA_DIR = ROOT / "outputs/triage_agent/v3_three_layer"
```

### V2 默认数据路径

```python
# triage_agent/scenario_data.py
DEFAULT_V3_DATA_DIR = ROOT / "outputs/triage_agent/v3_silver"
```

## 使用场景

### 场景 1: 继续使用 V2 代码

```python
# 不需要任何修改，继续使用现有代码
from triage_agent.scenario_data import load_scenario_split
scenarios = load_scenario_split("train")
```

### 场景 2: 开始使用 V3 三层格式

```python
# 使用新的 v3 子包
from triage_agent.v3.data import load_case_only
cases = load_case_only("train")
```

### 场景 3: 迁移数据到 V3 格式

```bash
# 运行迁移脚本
python tools/triage_agent/migrate_to_v3_three_layer.py \
  --input-dir outputs/triage_agent/v3_silver \
  --output-dir outputs/triage_agent/v3_three_layer
```

## 下一步集成工作

按照 `docs/v3_integration_roadmap.md`，需要创建：

1. `triage_agent/v3/environment.py` - V3 环境适配器
2. `triage_agent/v3/evaluator.py` - V3 评测器（支持条件性要求）
3. `tests/triage_agent/test_v3_environment.py` - V3 环境测试
4. `tests/triage_agent/test_v3_evaluator.py` - V3 评测器测试

这些新模块也将放在 `triage_agent.v3` 子包中，保持版本隔离。

## 文件清单

### V3 核心文件

- ✅ `triage_agent/v3/__init__.py` - 包初始化
- ✅ `triage_agent/v3/schemas.py` - Schema 验证器
- ✅ `triage_agent/v3/data.py` - 数据加载器
- ⏳ `triage_agent/v3/environment.py` - 环境适配器（待实现）
- ⏳ `triage_agent/v3/evaluator.py` - 评测器（待实现）

### 测试文件

- ✅ `tests/triage_agent/test_v3_three_layer.py` - 数据结构验收测试
- ⏳ `tests/triage_agent/test_v3_environment.py` - 环境测试（待实现）
- ⏳ `tests/triage_agent/test_v3_evaluator.py` - 评测器测试（待实现）

### 工具文件

- ✅ `tools/triage_agent/migrate_to_v3_three_layer.py` - 数据迁移脚本
- ✅ `tools/triage_agent/v3_three_layer_quickstart.sh` - 快速开始脚本

### 文档文件

- ✅ `docs/v3_three_layer_architecture.md` - 架构文档
- ✅ `docs/v3_refactoring_summary.md` - 重构总结
- ✅ `docs/v3_integration_roadmap.md` - 集成路线图
- ✅ `docs/v3_package_structure.md` - 本文档

## 验证状态

### ✅ 已通过验证

- [x] 包导入正常
- [x] Schema 验证器工作正常
- [x] 数据加载器工作正常
- [x] 所有 19 个验收测试通过
- [x] 数据迁移脚本工作正常
- [x] 文档更新完成

### ⏳ 待实现

- [ ] V3 环境适配器
- [ ] V3 评测器
- [ ] 训练管道集成
- [ ] 数据生成脚本更新

## 总结

V3 三层架构代码已成功组织到独立的 `triage_agent.v3` 子包中：

✅ **完全隔离**：v3 代码与 v2 代码互不干扰
✅ **向后兼容**：现有代码继续正常工作
✅ **清晰结构**：所有 v3 相关代码在统一位置
✅ **易于维护**：版本边界清晰，易于理解和修改

下一步按照集成路线图逐步实现 environment 和 evaluator 适配器。

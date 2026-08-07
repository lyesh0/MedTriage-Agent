# Phase 1.1 Complete: V3 Environment Adapter

**完成时间**: 2026-08-07  
**状态**: ✅ 已完成

---

## 📦 实现内容

### 1. V3 环境适配器 (`triage_agent/v3/environment.py`)

创建了 `ConsultationEnvV3` 类，从三层格式的 case 字典初始化环境。

**关键特性**:
- ✅ 从 `case` dict 初始化（不是完整 scenario）
- ✅ 区分 `observed` vs `hidden` facts（通过 `status` 字段）
- ✅ 使用 `queryable_slots` 进行询问验证
- ✅ 返回 `canonical_value` 用于规则评估
- ✅ `gold` 可选（训练时为 `None`，避免答案泄漏）

**与 V2 的主要区别**:

| 方面 | V2 | V3 |
|-----|----|----|
| 初始化 | `scenario` dict (混杂格式) | `case` dict (只含环境状态) |
| Facts 结构 | `hidden_facts` 数组 + `initial_fact_ids` | `facts` 字典 + `status` 字段 |
| 询问验证 | `allowed_slots` | `queryable_slots` (排除 observed) |
| Observed 状态 | 通过 `initial_fact_ids` 推断 | 显式 `status: "observed"` |
| 答案格式 | `fact_id` + `answer` | `slot` + `answer` + `canonical_value` |
| Gold 数据 | 混在 scenario 中 | 独立参数，可为 `None` |

### 2. 单元测试 (`tests/triage_agent/test_v3_environment.py`)

**21 个测试全部通过** ✅

测试覆盖：
- ✅ 环境初始化和重置
- ✅ Observed slots 识别
- ✅ **不能询问 observed slots** (关键验收标准)
- ✅ 询问验证（unknown slot, not queryable, duplicate, budget exceeded）
- ✅ Episode closed 后的错误处理
- ✅ 答案变体选择（确定性、多样性）
- ✅ **Canonical value 返回** (用于规则评估)
- ✅ Known slots 跟踪
- ✅ Submission 处理
- ✅ Trace 生成
- ✅ **Gold 可选** (训练模式)

---

## ✅ 验收标准

### 功能验收

- [x] 环境能从 case dict 初始化
- [x] Observed slots 不能被询问（返回 `slot_already_observed` 错误）
- [x] `queryable_slots` 正确排除 observed slots
- [x] ask_patient 返回 `canonical_value` 用于规则评估
- [x] Gold 为 None 时环境正常工作（训练模式）
- [x] 所有单元测试通过 (21/21)

### 代码质量

- [x] 清晰的类型注解
- [x] 完整的文档字符串
- [x] 与 V2 代码完全隔离
- [x] 测试覆盖充分

---

## 📝 核心实现

### Observed Slots 检查

```python
def __post_init__(self) -> None:
    # Identify queryable slots (excludes observed slots)
    self._queryable_slots: set[str] = set(
        self.case.get("interaction", {}).get("queryable_slots", [])
    )

def ask_patient(self, slot: str, question: str) -> dict[str, Any]:
    # V3: Check if slot is queryable (excludes observed slots)
    if slot not in self._queryable_slots:
        if slot in self.observed_slots:
            return self._error("slot_already_observed", 
                             "该槽位已在初始消息中提供，不能重复询问。")
```

### Canonical Value 返回

```python
# Get fact for slot
fact = self._facts.get(slot)

# Select answer variant
answer = self._select_answer_variant(fact)
canonical_value = fact.get("canonical_value")

result = {
    "status": "revealed",
    "slot": slot,
    "answer": answer,
    "canonical_value": canonical_value,  # For rule evaluation
    "ask_count": self.ask_count,
    "remaining_asks": self.remaining_asks,
}
```

### 训练模式支持

```python
@dataclass
class ConsultationEnvV3:
    case: dict[str, Any]
    gold: dict[str, Any] | None = None  # Optional, None during training
    
    # Environment works without gold
    def __post_init__(self) -> None:
        from .schemas import assert_valid_case
        assert_valid_case(self.case)
        # No gold validation - gold is optional
```

---

## 🔍 测试示例

### 示例 1: 不能询问 observed slot

```python
case = {
    "initial_message": "最近鼻子不太舒服，已经持续两天了。",
    "facts": {
        "duration": {"status": "observed", ...},  # Already known
        "associated_symptoms": {"status": "hidden", ...}
    },
    "interaction": {
        "queryable_slots": ["associated_symptoms"]  # duration NOT included
    }
}

env = ConsultationEnvV3(case)
env.reset()

result = env.ask_patient("duration", "这种情况持续多久了？")
# Result: {"status": "error", "error_code": "slot_already_observed"}
```

### 示例 2: Canonical value 用于规则

```python
result = env.ask_patient("associated_symptoms", "有其他症状吗？")

# Result includes both natural language answer and canonical value
{
    "status": "revealed",
    "slot": "associated_symptoms",
    "answer": "嗓子痛，流鼻涕，还有点咳嗽。",  # For user display
    "canonical_value": {  # For rule evaluation
        "sore_throat": True,
        "rhinorrhea": True,
        "cough": "mild"
    }
}
```

### 示例 3: 训练模式（无 gold）

```python
from triage_agent.v3.data import load_case_only

# Load cases only (no gold) for training
cases = load_case_only("train")

for case in cases:
    # Create environment without gold (prevents answer leakage)
    env = ConsultationEnvV3(case, gold=None)
    
    # Environment works normally
    obs = env.reset()
    result = env.ask_patient("associated_symptoms", "症状？")
    # Training can proceed without gold answers
```

---

## 🎯 使用方式

### 评测模式（含 gold）

```python
from triage_agent.v3.data import load_scenario_split
from triage_agent.v3.environment import ConsultationEnvV3

scenarios = load_scenario_split("dev")

for scenario in scenarios:
    env = ConsultationEnvV3(scenario.case, gold=scenario.gold)
    obs = env.reset()
    
    # Interact with environment
    result = env.ask_patient("associated_symptoms", "有哪些伴随症状？")
    
    # Submit consultation
    env.submit_consultation({...})
    
    # Get trace for evaluation
    trace = env.trace()
```

### 训练模式（无 gold）

```python
from triage_agent.v3.data import load_case_only
from triage_agent.v3.environment import ConsultationEnvV3

# Load cases only (no answer leakage)
cases = load_case_only("train")

for case in cases:
    # Create environment without gold
    env = ConsultationEnvV3(case, gold=None)
    
    # Policy can interact without seeing answers
    obs = env.reset()
    # ... policy rollout ...
```

---

## 📂 文件清单

- ✅ `triage_agent/v3/environment.py` - 环境适配器实现
- ✅ `tests/triage_agent/test_v3_environment.py` - 21个单元测试
- ✅ `triage_agent/v3/__init__.py` - 更新导出

---

## 🚀 下一步：Phase 1.2 Evaluator

现在环境适配器已完成，下一步需要实现 V3 评测器（`triage_agent/v3/evaluator.py`）：

**待实现功能**:
- [ ] 从 `gold` 读取评测标准
- [ ] 检查 `minimum_safe_slots` 是否满足
- [ ] 实现条件性要求检查（medication → allergies）
- [ ] 区分 required vs useful 证据
- [ ] 评估诊断、分诊、用药政策

**预计工作量**: 1-2小时

---

## 🎉 总结

Phase 1.1 成功完成！V3 环境适配器：

✅ **功能完整**: 支持三层数据格式  
✅ **关键特性**: 正确处理 observed/hidden 状态  
✅ **训练友好**: Gold 可选，避免答案泄漏  
✅ **测试充分**: 21/21 测试通过  
✅ **代码质量**: 清晰、文档完整、与 V2 隔离  

现在可以安全地在 V3 环境中运行 policy，并且保证训练时不会泄漏答案。

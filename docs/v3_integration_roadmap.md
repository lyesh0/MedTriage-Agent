# V3 Three-Layer Integration Roadmap

## 优先级与依赖关系

```
Phase 1: 核心适配 (必须，阻塞训练)
├── 1.1 环境适配器 (ConsultationEnv 读取 cases.jsonl)
├── 1.2 Evaluator 适配 (支持条件性要求)
└── 1.3 单元测试更新

Phase 2: 数据生成 (高优先级，扩展数据集)
├── 2.1 直接生成三层格式
├── 2.2 Canonical value 解析器
└── 2.3 条件性要求推断

Phase 3: 训练管道 (中优先级，启用 GRPO)
├── 3.1 GRPO 训练脚本适配
├── 3.2 数据加载管道更新
└── 3.3 验证训练时无答案泄漏

Phase 4: 评测与可视化 (低优先级，体验优化)
├── 4.1 评测报告更新
└── 4.2 可视化工具适配
```

## Phase 1: 核心适配 (立即执行)

### 1.1 环境适配器 ⚠️ **关键路径**

**文件**: `triage_agent/environment.py`

**需要修改**:
1. 从 `case` 而非完整 scenario 初始化环境
2. 区分 `observed` vs `hidden` facts
3. 使用 `queryable_slots` 验证 ask_patient
4. 使用 `canonical_value` 进行规则评估

**伪代码**:
```python
class ConsultationEnv:
    def __init__(self, case: dict, gold: dict | None = None):
        self.case = case
        self.gold = gold  # 仅用于评测，训练时为 None
        
        # 从 case.facts 提取 observed 和 hidden
        self.observed_facts = {
            slot: fact for slot, fact in case["facts"].items()
            if fact["status"] == "observed"
        }
        self.hidden_facts = {
            slot: fact for slot, fact in case["facts"].items()
            if fact["status"] == "hidden"
        }
        
        # Queryable slots (不包含已 observed 的)
        self.queryable_slots = set(case["interaction"]["queryable_slots"])
        
    def ask_patient(self, slot: str) -> dict:
        # 验证 slot 可询问
        if slot not in self.queryable_slots:
            return {"valid": False, "reason": "slot not queryable"}
        
        if slot in self.observed_facts:
            return {"valid": False, "reason": "slot already observed"}
        
        # 返回 answer_variants 之一
        fact = self.hidden_facts[slot]
        return {
            "valid": True,
            "answer": random.choice(fact["answer_variants"]),
            "canonical_value": fact["canonical_value"]  # 用于规则评估
        }
```

**验收标准**:
- ✓ 环境能从 case dict 初始化
- ✓ ask_patient 拒绝 observed slots
- ✓ ask_patient 拒绝不在 queryable_slots 中的 slot
- ✓ 返回 canonical_value 用于规则评估

### 1.2 Evaluator 适配 ⚠️ **关键路径**

**文件**: 创建 `triage_agent/evaluator_v3.py`

**需要实现**:
1. 从 `gold` 读取评测标准
2. 检查 `minimum_safe_slots` 是否满足
3. 实现条件性要求检查
4. 区分 required vs useful 证据

**伪代码**:
```python
def evaluate_submission(
    case: dict,
    gold: dict,
    trajectory: list[dict],
    submission: dict
) -> dict:
    # 收集已询问的 slots
    asked_slots = {action["slot"] for action in trajectory if action["type"] == "ask"}
    observed_slots = {slot for slot, fact in case["facts"].items() if fact["status"] == "observed"}
    known_slots = asked_slots | observed_slots
    
    # 检查最小安全证据
    minimum_safe = set(gold["termination"]["minimum_safe_slots"])
    minimum_safe.discard("chief_complaint")  # 总是满足
    
    missing_safe = minimum_safe - known_slots
    if missing_safe:
        return {
            "valid": False,
            "error_type": "missing_required_evidence",
            "missing_slots": list(missing_safe)
        }
    
    # 检查条件性要求
    conditionals = gold["evidence_requirements"]["conditional_requirements"]
    for cond in conditionals:
        if cond["condition"] == "medication_advice_provided":
            if submission.get("medication_categories"):
                required = set(cond["required_slots"])
                missing = required - known_slots
                if missing:
                    return {
                        "valid": False,
                        "error_type": "missing_conditional_safety_slot",
                        "missing_slots": list(missing)
                    }
    
    # 正常评测逻辑...
    return {"valid": True, ...}
```

**验收标准**:
- ✓ 检查 minimum_safe_slots
- ✓ 给药建议时必须询问过敏史
- ✓ 不给药建议时不强制过敏史
- ✓ useful_for_diagnostic 是可选的

### 1.3 单元测试更新

**文件**: `tests/triage_agent/test_environment_v3.py`, `tests/triage_agent/test_evaluator_v3.py`

**测试用例**:
```python
def test_cannot_ask_observed_slot():
    case = load_case("scenario_with_observed_duration")
    env = ConsultationEnv(case)
    
    result = env.ask_patient("duration")
    assert not result["valid"]
    assert "already observed" in result["reason"]

def test_medication_requires_allergy_check():
    case, gold = load_case_and_gold("scenario_a")
    trajectory = [{"type": "ask", "slot": "associated_symptoms"}]
    submission = {"medication_categories": ["analgesic_antipyretic"]}
    
    result = evaluate_submission(case, gold, trajectory, submission)
    assert not result["valid"]
    assert result["error_type"] == "missing_conditional_safety_slot"
    assert "allergies" in result["missing_slots"]
```

---

## Phase 2: 数据生成适配

### 2.1 直接生成三层格式

**文件**: `tools/triage_agent/construct_silver_data.py`

**修改重点**:
```python
def generate_scenario_family(seed_record, rule):
    # 生成病例对 A/B
    for variant in ["a", "b"]:
        case, gold, metadata = build_three_layer_scenario(...)
        
        # 写入三层文件
        write_jsonl(output_dir / split / "cases.jsonl", case)
        write_jsonl(output_dir / split / "gold.jsonl", gold)
        write_jsonl(output_dir / split / "metadata.jsonl", metadata)
```

### 2.2 Canonical value 解析器

**需求**: 将 DeepSeek 的中文表达解析为结构化 canonical_value

**示例**:
```python
def parse_canonical_value(slot: str, expression: str, rule_key: str) -> Any:
    if "duration" in slot:
        # "大约两天了" → {"value": 2, "unit": "day"}
        match = re.search(r"(\d+)\s*天", expression)
        if match:
            return {"value": int(match.group(1)), "unit": "day"}
    
    if "associated_symptoms" in slot:
        # "嗓子痛，流鼻涕，还有点咳嗽" → structured dict
        return {
            "sore_throat": "嗓子痛" in expression,
            "rhinorrhea": "流鼻涕" in expression or "流涕" in expression,
            "cough": "咳嗽" in expression,
            ...
        }
    
    # 其他情况返回原始文本
    return expression
```

---

## Phase 3: 训练管道适配

### 3.1 GRPO 训练脚本

**文件**: `tools/triage_agent/train_grpo.py`

**修改**:
```python
from triage_agent.scenario_data_v3 import load_case_only, load_scenario_split

def load_training_data():
    # 训练时只加载 case (无答案泄漏)
    train_cases = load_case_only("train", data_dir=DATA_DIR)
    
    # Dev 评测需要 gold
    dev_scenarios = load_scenario_split("dev", data_dir=DATA_DIR)
    
    return train_cases, dev_scenarios

def training_loop():
    cases, dev_scenarios = load_training_data()
    
    for case in cases:
        # 验证无答案泄漏
        assert_no_answer_leakage_in_case(case)
        
        # 构建环境 (不传入 gold)
        env = ConsultationEnv(case, gold=None)
        
        # 采样轨迹...
        # 计算 reward (需要 gold，从独立加载)
```

---

## 实施顺序建议

### 今天 (Day 1): Phase 1.1 环境适配器
```bash
# 1. 创建环境适配器
# 2. 支持从 case dict 初始化
# 3. 实现 queryable_slots 验证
# 4. 添加基础测试
```

### 明天 (Day 2): Phase 1.2 Evaluator
```bash
# 1. 创建 evaluator_v3.py
# 2. 实现条件性要求检查
# 3. 实现 minimum_safe_slots 检查
# 4. 添加完整测试
```

### Day 3: Phase 1.3 + 集成测试
```bash
# 1. 端到端测试
# 2. 验证旧代码仍可用 (向后兼容)
# 3. 文档更新
```

### Day 4-5: Phase 2 数据生成
```bash
# 1. 修改 construct_silver_data.py
# 2. 实现 canonical_value 解析
# 3. 重新生成完整数据集
```

### Day 6-7: Phase 3 训练管道
```bash
# 1. 修改 train_grpo.py
# 2. 验证无答案泄漏
# 3. 运行完整训练流程
```

---

## 风险与缓解

| 风险 | 影响 | 缓解措施 |
|-----|------|---------|
| 向后兼容性破坏 | 高 | 保留旧代码，创建 _v3 新文件 |
| Canonical value 解析复杂 | 中 | 先支持简单情况，逐步完善 |
| 测试覆盖不足 | 高 | 每个 phase 先写测试再实现 |
| 训练时答案泄漏 | 严重 | 强制 assert_no_answer_leakage_in_case |

---

## 成功标准

### Phase 1 完成标志
- [ ] ConsultationEnv 能从 case 初始化
- [ ] Observed slots 不能被询问
- [ ] Evaluator 支持条件性要求
- [ ] 所有单元测试通过

### Phase 2 完成标志
- [ ] construct_silver_data.py 直接生成三层格式
- [ ] Canonical values 正确解析
- [ ] 重新生成的数据通过所有验收测试

### Phase 3 完成标志
- [ ] train_grpo.py 使用 load_case_only
- [ ] 训练过程无答案泄漏
- [ ] Dev 评测正确使用 gold
- [ ] 完整训练流程运行成功

---

## 立即行动项 (今天开始)

**推荐从 Phase 1.1 开始**，因为：
1. 环境是所有后续工作的基础
2. 改动相对独立
3. 可以立即测试

开始命令：
```bash
# 创建分支
git checkout -b feat/v3-environment-adapter

# 复制现有环境为基础
cp triage_agent/environment.py triage_agent/environment_v3.py

# 开始实施...
```

需要我帮你实施 Phase 1.1 环境适配器吗？

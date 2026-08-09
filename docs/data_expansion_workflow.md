# 数据扩展本地工作流

> 你在本地跑数据生成/校验，推到 GitHub；远程（GPU 训练环境）从 GitHub 拉取，不走 LLM API。

## 为什么这样做

- **本地**：你控制 DeepSeek API key、成本可控、能调试、能人工审核银标。
- **GitHub 作中转**：远程环境不需要配 API key、不花 LLM 调用钱，只拉数据。
- **校验在本地和远程都跑**：本地推之前 gate，远程拉之后再 gate，双保险。

---

## 当前 v3 数据生成方式（已有，不需 LLM）

14 条 v3 病例是从 `triage_agent/decision_families.py` 的 `FAMILY_RULES` **自动派生**的，0 成本：

```python
from triage_agent.decision_families import build_all_scenarios
scenarios = build_all_scenarios()  # 14 条，包含 fact_table + decision + gold
```

这批数据已经通过 schema 校验、两道 gate、60 个测试。如果你要**扩到 20–30 诊断**，有两条路：

### 路径 A：继续手写 family rules（推荐，质量可控）

在 `decision_families.py` 的 `FAMILY_RULES` 里新增 family，按现有格式：

```python
FamilyRule(
    topic="新主题（如 '头痛鉴别'）",
    chief_complaint="...",
    initial_facts=[...],
    variants=[
        DiagnosisVariant(...),  # variant A
        DiagnosisVariant(...),  # variant B
    ],
)
```

- **优点**：决策表自动派生、质量高、你完全掌控逻辑、不需 LLM。
- **缺点**：手工设计每个 family 的对比变体，费时间（但这是医学 reasoning benchmark 的核心工作，逃不掉）。

### 路径 B：用 DeepSeek 生成银标，再人工审核（快但需审核）

复用现有 `tools/triage_agent/run_huatuo_silver_construction.py` 或新写一个生成器，让 DeepSeek 输出 v3 schema 的 JSON（含 `fact_table` 和 `decision`）。但**必须本地人工审核**，因为 LLM 会编出不合理的决策表或事实冲突。

---

## 本地工作流（路径 A 或 B 都适用）

### 1. 本地生成/扩充数据

**路径 A**（手写 rules）：

```bash
# 1. 编辑 triage_agent/decision_families.py，新增 FAMILY_RULES
# 2. 验证生成正确
python3 -c "from triage_agent.decision_families import build_all_scenarios; print(len(build_all_scenarios()))"
# 3. 导出为 JSONL（如果需要持久化到文件）
python3 tools/triage_agent/export_decision_families.py \
  --output data/triage_agent/v3_expanded.jsonl
```

**路径 B**（LLM 生成银标）：

```bash
# 假设你写了 tools/triage_agent/generate_v3_silver.py
export DEEPSEEK_API_KEY="你的 key"
python3 tools/triage_agent/generate_v3_silver.py \
  --seed-cases data/triage_agent/huatuo_seed_cases.jsonl \
  --output data/triage_agent/v3_silver_draft.jsonl \
  --count 50
```

### 2. 本地校验（必须，不能跳）

```bash
# schema 校验
python3 tools/triage_agent/validate_scenarios.py \
  --file data/triage_agent/v3_expanded.jsonl --strict

# reward-hacking gate（确保 OracleMinimal 仍是最高）
python3 tools/triage_agent/run_reward_hacking_audit.py \
  --scenarios data/triage_agent/v3_expanded.jsonl

# 跑测试（确保新数据没破坏现有逻辑）
python3 -m pytest tests/triage_agent -q
```

**任何一个失败都不能推。** 如果 reward-hacking gate 失败，说明新数据里有病例的 reward 几何不对（比如 AlwaysSubmit 在某个红旗病例上反而更高了），必须回去改数据或 family rules。

### 3. 人工抽查（路径 B 必须，路径 A 建议）

```bash
# 随机抽 5 条，人工看 fact_table 和 decision 是否合理
python3 -c "
import json, random
lines = open('data/triage_agent/v3_expanded.jsonl').readlines()
for line in random.sample(lines, min(5, len(lines))):
    sc = json.loads(line)
    print(f\"scenario_id: {sc['scenario_id']}\")
    print(f\"chief_complaint: {sc['chief_complaint']}\")
    print(f\"decision outcomes: {[row['outcome'] for row in sc['decision']['table']['rows']]}\")
    print('---')
"
```

检查：
- 两个 variant 的 outcome 是否真的冲突（需要追问才能区分）？
- fact_table 里的 canonical value 是否合理（不能是 "无" "否" 这种太模糊的）？
- gold 的 primary_diagnosis_id 和 triage_label 是否和决策表的某一行对得上？

### 4. 提交到 Git + 推到 GitHub

```bash
git add data/triage_agent/v3_expanded.jsonl
git commit -m "data: add v3 expanded scenarios (20 families, 40 cases)"
git push origin feat/active-inquiry-v3-grpo  # 或你当前分支
```

---

## 远程环境工作流（GPU 训练机器）

### 1. 从 GitHub 拉最新数据

```bash
cd /path/to/MedTriage-Agent
git pull origin feat/active-inquiry-v3-grpo
```

### 2. 再跑一次校验（双保险）

```bash
# schema
python3 tools/triage_agent/validate_scenarios.py \
  --file data/triage_agent/v3_expanded.jsonl --strict

# gate
python3 tools/triage_agent/run_reward_hacking_audit.py \
  --scenarios data/triage_agent/v3_expanded.jsonl

# 测试
python3 -m pytest tests/triage_agent -q
```

如果远程 gate 失败但本地过了，检查：
- 远程代码版本是否和本地一致（`git log -1`）？
- Python 版本 / 依赖版本是否一致？

### 3. 用新数据训练

```bash
# dry-run 先确认新数据的 zero-std 比例（应该仍 ≤ 0.30）
python3 tools/triage_agent/train_grpo.py --dry-run \
  --scenarios data/triage_agent/v3_expanded.jsonl

# 真机 GRPO
python3 tools/triage_agent/train_grpo.py \
  --scenarios data/triage_agent/v3_expanded.jsonl \
  --model Qwen/Qwen3-4B-Instruct \
  --group-size 8 --steps 500
```

---

## 路径 A vs B 的权衡建议

| 维度 | 路径 A（手写 rules） | 路径 B（LLM 生成 + 审核） |
|---|---|---|
| **质量** | 高，你完全掌控 | 中，需要人工抓 LLM 的编造/冲突 |
| **速度** | 慢，每个 family 要想清楚对比维度 | 快，批量生成 |
| **成本** | 0（只花你时间） | DeepSeek API 调用费（按你预算） |
| **适合场景** | 你要发论文、数据是核心资产 | 你先快速扩到 50 条探索，再精筛 |
| **我的推荐** | **优先 A**，因为 decision table 是 reasoning 核心，LLM 容易生成"看起来合理、实际逻辑有漏洞"的对 | 如果时间紧，B 可以用，但人工审核**不能省** |

---

## 常见问题

**Q: 新增 family 后，reward-hacking gate 失败了，怎么办？**

A: 可能原因：
1. 新 family 的某个 variant 是红旗（emergency），但初始信息已经很明显，AlwaysSubmit 也能猜对 → OracleMinimal 优势不明显。**修法**：把红旗事实挪到 hidden_facts，初始信息模糊一点。
2. 新 family 的决策表有 bug（两个 variant 的 outcome signature 完全一样）→ 不需要追问就充分 → OracleMinimal 和 AlwaysSubmit 平局。**修法**：检查 `DiagnosisVariant` 的 `diagnosis_id` / `triage_label` / `medication_eligible` 是否真的不同。

**Q: 我能不能在本地跑 GRPO 训练？**

A: 可以，如果你本地有 GPU（2×4090 或以上）+ 装了 torch/TRL。但通常本地用来**调小批数据 + 验证管线**，大规模跑放远程更省事（不占你的机器、可以后台跑几小时）。

**Q: 扩到多少条数据算够？**

A: 看目标：
- **验证 v3 管线能跑** → 当前 14 条够了（已过两道 gate）。
- **发论文主效果** → 至少 50–100 条 test（10–20 个 family × 5 变体），训练集更多。
- **你的 300 元预算** → 如果全走 LLM 生成，50 条银标 ≈ 100–200 元（DeepSeek 便宜），留一半预算给训练。如果手写 rules，0 元但花你时间。

**Q: 我能不能先在本地 SQLite 里存，再批量导出 JSONL？**

A: 可以，但推荐**直接写 JSONL**（append mode），因为：
- JSONL 是最终格式，省一次转换；
- Git 能 diff JSONL（SQLite 二进制文件 diff 不友好）；
- 校验脚本直接读 JSONL。

如果你已经有 SQLite workflow，可以写个 `export_from_sqlite.py` 转一次，但后续新增建议直接 append JSONL。

---

## 下一步

1. **决定路径**：手写 rules（A）还是 LLM 生成（B）？
2. **本地跑一遍**上面的 1–4 步，确保 gate 绿。
3. **推到 GitHub**，远程拉取、再 gate 一次。
4. **告诉我结果**：多少条、gate 过没过、有没有卡住的地方。

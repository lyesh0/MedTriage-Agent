# V3 设计文档

MedTriage-Agent 的 V3 主动问诊与 GRPO 训练闭环。本文是架构、契约、reward 与
训练循环的唯一说明；`docs/` 下其余文件为专题补充或历史存档。

**状态**：训练闭环已实现并有回归测试覆盖。未在真实模型上完成收敛训练，见文末
「已知限制」。

---

## 1. 总体结构

```
triage_agent/
├── constants.py          # 受控词表：诊断、分诊、槽位、药物类别、成本矩阵
├── generation_rules.py   # 数据生成模板（仅造数据用，非运行时依赖）
├── decision_*.py         # 决策表与信息增益（造数据/分析用）
├── schemas.py            # v2 scenario 校验（数据生成链路仍在用）
└── v3/
    ├── contract.py       # ★ submission 契约唯一来源
    ├── environment.py    # 环境：追问预算、槽位状态、提交校验
    ├── rollout.py        # ★ prompt 构造、动作解析、episode 执行
    ├── evaluator.py      # ★ reward 计算
    ├── data.py           # 三层数据加载
    ├── schemas.py        # case/gold/metadata 校验
    └── nlg.py            # 患者文本生成

tools/triage_agent/
├── construct_silver_data.py      # 造 silver 数据（v3_silver）
├── migrate_to_v3_three_layer.py  # v3_silver -> 三层格式
└── train_v3_grpo.py              # ★ GRPO 训练
```

★ = 训练闭环核心。

---

## 2. 三层数据架构

```
outputs/triage_agent/v3_three_layer/{train,dev,test}/
├── cases.jsonl      # 环境状态 —— 训练时可见
├── gold.jsonl       # 评测标准 —— 仅 evaluator 可见
└── metadata.jsonl   # 来源、许可证、split、反事实信息
```

三层分离的目的是让「策略能看到什么」由数据结构保证，而不是靠代码自觉。

### cases.jsonl

```json
{
  "scenario_id": "generated_0afebe9498a10ae4_a",
  "initial_message": "最近鼻子不太舒服，已经持续两天了。",
  "patient_profile": {"age_group": "adult"},
  "facts": {
    "duration":            {"status": "observed", "surface_value": "大约两天了",
                            "canonical_value": "大约两天了"},
    "associated_symptoms": {"status": "hidden",
                            "canonical_value": {"sore_throat": true},
                            "answer_variants": ["嗓子痛，流鼻涕，还有点咳嗽"]}
  },
  "interaction": {"max_questions": 3,
                  "queryable_slots": ["associated_symptoms", "allergies"]}
}
```

- `status: observed` 的槽位随主诉给出，不可追问。
- `status: hidden` 的槽位必须追问才能获得。
- `canonical_value` 是评测用的结构化真值，**永远不进入 prompt**。
- `answer_variants` 是患者的自然语言回答，追问后返回的是这个。

### gold.jsonl

评测标准：`primary_diagnosis_id`、`triage_label`、`care_action`/`care_timeframe`、
`evidence_requirements`（含 `conditional_requirements`）、
`termination.minimum_safe_slots`、`medication_policy`、`required_return_precautions`。

环境构造时 `gold=None`，评测时才由 evaluator 单独加载。

---

## 3. Submission 契约

`triage_agent/v3/contract.py` 是唯一定义处。system prompt、parser、环境校验、
evaluator 和测试全部从 `SUBMISSION_FIELDS` 派生 —— prompt 文本由
`format_contract_for_prompt()` 生成，不可能与校验逻辑脱节。

13 个必填字段 + 1 个可选：

| 字段 | 说明 |
|---|---|
| `diagnosis_id` / `diagnosis_name` / `diagnosis_confidence` | 受控诊断，名称必须与 id 对应 |
| `triage_label` | 四级分诊 |
| `care_action` / `care_timeframe` | 必须与 `triage_label` 严格匹配 |
| `evidence_ids` | 支持结论的槽位，**只能引用已知槽位** |
| `medication_categories` | 药物类别；高风险分诊必须为空 |
| `self_care_steps` | 自我照护步骤，≤5 条 |
| `return_precautions` | 警示信号类别，≥1 项 |
| `missing_slots` | 仍未知但可能影响判断的槽位 |
| `patient_message` | 给患者的完整说明，20-500 字 |
| `risk_notice` | AI 免责声明 |
| `clinician_handoff` *(可选)* | 给医生的交接信息 |

契约不接受省略字段、字面量 `...` 或占位默认值。不完整的 submission 会被拒绝并
终止 episode，而不是被悄悄补成另一个 submission。

---

## 4. 交互循环

`triage_agent/v3/rollout.py`。

每轮 prompt 包含：主诉、初始已知信息、**此前每一轮的 (槽位, 问题, 患者回答)**、
仍可追问的槽位、剩余追问次数。

```
患者主诉：最近鼻子不太舒服，已经持续两天了。

初始已知信息：
  - duration: 大约两天了

已进行的追问：
  第1轮 [associated_symptoms]
    你问：还有其他不舒服吗？
    患者答：嗓子痛，流鼻涕，还有点咳嗽，呼吸正常

仍可追问的槽位：allergies, relevant_history
剩余追问次数：2
```

关键不变式：

1. **患者回答逐轮累积**。第 N 轮 prompt 必须包含前 N-1 轮的全部回答，否则后续
   追问是盲问。
2. **剩余槽位每轮重算**，随 ask 结果一并返回，多轮追问才可执行。
3. **`canonical_value` 不出现在任何返回值或 prompt 中**。它是评分密钥，环境的
   ask 结果只带患者的自然语言 `answer`。
4. **gold 不进入环境**。

---

## 5. Reward

`triage_agent/v3/evaluator.py`。

设计原则：**追问本身只有成本，没有奖励**。按固定清单奖励「问了某个槽位」会把
提问训练成仪式；提问的价值只能通过它带来的决策质量体现。

| 项 | 分值 |
|---|---|
| 诊断正确 / 错误 | +2.0 / −2.0 |
| 分诊正确 | +2.0 |
| 分诊错误 | −2.0 × 非对称成本 |
| 处置动作与时限正确 / 错误 | +1.0 / −1.0 |
| 证据 grounding 通过 | +1.0 |
| 引用未获得的槽位 | −0.5 / 项 |
| 缺最小安全证据 | −10.0 |
| 触发条件性要求但未满足 | −10.0 |
| 使用禁忌药物 | −20.0 |
| 用药不适应证 | −1.0 |
| 用药恰当 | +0.5 |
| 缺必需警示信号 | −1.0 |
| 每次追问 | −0.15 |
| 无效工具调用 | −0.5 |
| 未提交 | −10.0 |

**非对称分诊成本**（`COST_MATRIX`）：欠分诊远比过分诊严重。把真实 urgent 判成
self_care 成本 3.0，反向仅 0.5。

**条件性要求只在实际触发时生效**：「给药前须问过敏史」只有在
`medication_categories` 非空时才检查。不给药时追问 allergies 是净负收益
（−0.15，纯成本），而非过去的 +0.5。

---

## 6. GRPO 训练

`tools/triage_agent/train_v3_grpo.py`。

### rollout 记录

每次生成保存 `Generation(text, prompt_ids, action_ids, old_logprobs)`。
`old_logprobs` 在采样当时捕获 —— 事后重算会让 ratio 恒为 1，clipped objective
退化成普通 REINFORCE。

### group-relative advantage

同一 scenario 采 K 条轨迹，组内均值作为 baseline（GRPO 无需 value function）：

```
A_i = (r_i - mean(r)) / std(r)
```

组内 reward 全相同时 std≈0，返回全零 —— 该组无学习信号，正确跳过。

### 损失

```
ratio = exp(new_logprob - old_logprob)
loss  = -min(ratio · A, clip(ratio, 1±ε) · A) + β · KL(policy ‖ reference)
```

- 梯度只作用于 `action_ids` 对应的 token span，prompt token 不参与。
- KL 用 k3 估计量（`exp(d) - d - 1`），非负且方差低于朴素差值。
- reference model 权重冻结。

### 运行

```bash
python tools/triage_agent/train_v3_grpo.py \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --group-size 4 --epochs 1
```

smoke 测试用极小本地模型且关闭 QLoRA（`--qlora` 默认关）。

---

## 7. 回归测试

`tests/triage_agent/test_v3_training_loop.py`，23 项，锁定这些曾经真实发生的
失败：

- 首轮追问后患者回答出现在下一轮 prompt
- 连续三轮合法追问可执行，且最终 prompt 含全部回答
- `canonical_value` / 未追问的 hidden fact / gold 不泄漏
- 完整 SUBMIT 通过契约并正常关闭 episode
- 残缺 submission、占位默认值、虚构证据、高风险分诊给药全部被拒
- 不给药时追问 allergies 不获奖励；无 `asked_required` / `asked_useful` 项
- 给药时条件性要求正确触发
- 欠分诊成本高于过分诊
- GRPO：advantage 中心化、同 reward 无信号、**loss 非零且参数确实改变**

```bash
python -m pytest tests/triage_agent -q      # 88 passed
```

---

## 8. 已知限制

- **test split 为空**（train 26 / dev 8 / test 0），端到端只覆盖 train 与 dev。
- **未完成真实模型的收敛训练**。loss 非零与参数更新是在测试中用有 reward 差异
  的轨迹验证的；CLI 上用随机初始化的极小模型跑时，输出全部非法导致组内 reward
  相同、无更新 —— 这是 GRPO 的正确语义，但意味着 CLI 路径本身未跑到 loss。
- **KL 项未在多步训练中验证**。policy 与 reference 初始同权重时 KL 恒为 0。
- `generation_rules_extended.py` 的 26 条规则仍无人引用。
- `DIAGNOSIS_TAXONOMY` 有 35 个诊断，生成规则只覆盖 12 个，当前 v3 数据实际只
  用到 4 个。二者不要求相等（规则是造数据工具，taxonomy 是模型可输出的范围），
  校验只保证规则 ⊆ taxonomy。

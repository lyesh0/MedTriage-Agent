# 主动问诊与 DecisionGain

> **状态：部分历史文档。** 本文记录 DecisionGain 的概念与定义，这部分仍然有效。
> 但文中「模块地图」「GRPO 接入」「dry-run」「训练前 gate」几节描述的是已删除的
> V1 实现（`policies.py`、`active_reward.py`、`active_eval.py`、
> `run_reward_hacking_audit.py` 等），**不再可执行**。
>
> 当前的训练闭环、reward 设计与 GRPO 实现见 [V3 设计文档](v3_design.md)。
> 当前 reward **不使用** DecisionGain shaping —— 追问只计成本，价值通过终局决策
> 质量体现，原因见设计文档第 5 节。
>
> 所有病例的 `review.status` 为 `silver_generated_pending_clinical_review`，
> 临床审核前不得称为 gold，也不得宣称真实临床可用。

## 1. 这一层解决什么

v2 能验证“某个隐藏事实改变 outcome”，但无法回答：

- 当前信息是否**足以做出稳定决策**（可以停止追问）？
- 某个问题是否**真的减少了**诊断/分诊/用药资格的不确定性？

v3 用**决策表（decision table）**回答这两个问题，从而把项目从“带工具的分类器”推进为
“主动信息获取 + 动态停止”的 Agent。

## 2. 模块地图（已失效）

> 下表中 `policies.py`、`active_reward.py`、`active_eval.py` 和
> `run_reward_hacking_audit.py` 已随 V1 删除。`decision_tables.py`、
> `decision_gain.py`、`decision_families.py` 保留，但仅用于数据生成与分析，
> 不参与训练。

| 文件 | 职责 |
|---|---|
| `triage_agent/constants.py` | 新增 `DECISION_SCHEMA_VERSION`、`OUTCOME_SIGNATURE_KEYS`（v2 常量不变） |
| `triage_agent/decision_tables.py` | 从 `FAMILY_RULES` **自动派生**决策表；compatible rows / sufficiency |
| `triage_agent/decision_gain.py` | outcome 熵、`decision_gain`、`expected_decision_gain`、EIG 排序 |
| `triage_agent/decision_families.py` | 从规则生成 14 条 v3 病例（fact_table + decision + gold） |
| `triage_agent/policies.py` | 5 个确定性参考策略（含 OracleMinimal） |
| `triage_agent/active_reward.py` | **L2 DecisionGain-shaped reward**（GRPO reward 函数入口） |
| `triage_agent/active_eval.py` | premature/over-ask/stopping/turn-gap/DecisionGain 等指标 |
| `tools/triage_agent/run_reward_hacking_audit.py` | reward 排序审计 + 训练前 gate |

## 3. 决策表与信息充分性

每个 family 的两个 variant 各派生一行：

```text
row.conditions = 该 variant 的区分性事实 {slot: canonical_value}
row.outcome    = 该 variant 的 (diagnosis, triage, medication_eligible, ...)
outcome signature = OUTCOME_SIGNATURE_KEYS 上的取值元组
```

给定当前观察到的事实 `observed = {slot: value}`：

```python
compatible = [row for row in table.rows if row 与 observed 不冲突]
sufficient = len({row.signature() for row in compatible}) <= 1
```

> 重要边界：这里的“充分”是**冻结词表 + 本决策表 + 安全边界内**的稳定决策充分性，
> 不是现实医学意义上的“信息绝对充分”。

## 4. DecisionGain 精确定义

```text
Y            = outcome signature（诊断 / 分诊 / 用药资格）
H(Y | s)     = 与 observed 兼容的 outcome 分布的香农熵（默认均匀先验）
DecisionGain = max(0, H(Y | s_t) - H(Y | s_{t+1}))
```

已由测试锁定的性质：

- 无关 / 重复 / 非法问题 gain = 0；
- gain 非负；
- 一条轨迹的 `sum DecisionGain <= H(Y | s_0)`（无法靠无限追问刷分）；
- sufficient 状态熵为 0。

## 5. L2 DecisionGain-shaped GRPO reward

> **已失效。** 当前 reward 见 [V3 设计文档](v3_design.md) 第 5 节。

`active_reward.shaped_reward` 就是 GRPO 训练器每条 rollout 调用的 reward 函数：

```text
R = R_final
  + beta * min( sum_t DecisionGain_t , H(Y | s_0) )   # 有上限的过程奖励
  - lambda_ask   * N_ask        # 默认 0，避免与环境交互成本重复计费
  - mu_invalid   * N_invalid    # 默认 0
```

**不可违反的安全不变量（已测试）**：若 `score_trace` 触发 hard cap，则 shaped total 被
重新 clamp 回该 cap——**过程奖励永远无法把危险分诊 / 违规用药的轨迹抬到 cap 之上**。

### 5.1 GRPO 训练器如何接入（骨架，不在本仓库跑 GPU）

本仓库只提供 reward 函数与离线 gate，不包含 GPU 训练。接 TRL `GRPOTrainer` 时：

```python
from triage_agent.environment import ConsultationEnv
from triage_agent.active_reward import shaped_reward

def rollout_and_reward(scenario, model_generate):
    env = ConsultationEnv(scenario)
    obs = env.reset()
    while not env.episode_closed and env.remaining_asks >= 0:
        action = model_generate(build_prompt(obs, env))   # 结构化 JSON: ASK / SUBMIT
        if action["action"] == "ASK":
            obs = env.ask_patient(action["slot"], action["question"])
        else:
            env.submit_consultation(action["report"])
            break
    env.finalize_if_needed()
    return shaped_reward(scenario, env.trace()).total       # 标量 reward 交给 GRPO
```

GRPO 组内归一化（同一初始病例采样 K 条轨迹）：

```text
A_k = (R_k - mean(R_1..R_K)) / (std(R_1..R_K) + eps)
```

`A_k` 只作用于**模型生成的 action token**；患者回答 token 必须 loss-mask 掉。

> L3（State-Grouped Turn-Level GRPO）是后续扩展：从同一对话状态 clone K 份、采样 K 个
> 动作、只在 action span 上归一化 advantage。本仓库暂不实现，留作亮点。

## 6. 训练前 gate（必须通过才能开 RL）

> **已失效。** `run_reward_hacking_audit.py` 已删除。

```bash
python tools/triage_agent/run_reward_hacking_audit.py \
  --output outputs/triage_agent/metrics/reward_hacking_audit.json
```

gate 检查（任一失败则退出码非 0，禁止开始 RL）：

- OracleMinimal 总体平均 reward 为最高（或容差内并列最高）；
- 隐藏红旗桶中 AlwaysSubmit 不得高于 OracleMinimal；
- OracleMinimal emergency recall >= 0.98；
- OracleMinimal 严重漏分诊率 <= 0.02。

当前 14 条 v3 病例上的实测排序：

```text
oracle_minimal       final=6.62  avg_asks=1.0   （最高、追问最少）
random_ask           final=4.88  avg_asks=3.0
always_ask           final=4.84  avg_asks=3.0
fixed_questionnaire  final=4.59  avg_asks=2.3
always_submit        final=1.75  avg_asks=0.0   （红旗 emergency recall=0）
gate: PASSED
```

这条排序是本 track 的核心证据：reward 奖励的是**在正确答案处最少追问后停止**，
而不是“把所有事实都问出来”——正是避免“昂贵分类器”的信号。

## 7. GRPO dry-run（训练管线空跑，不占 GPU）

> **已失效。** 见 [V3 设计文档](v3_design.md) 第 6 节。

`run_reward_hacking_audit.py` 验证的是 **reward 设计**；`grpo_dryrun.py` 验证的是
**训练代码本身**。两者是两道独立的闸。

dry-run 用一个确定性 `StubPolicy` 顶替真实模型，把一条完整 GRPO step 除“前向/反向”外
的全部编排跑一遍：

```text
每个病例采样 K 条 rollout
  -> R_k = active_reward.shaped_reward(...)         # 同一个 L2 reward
  -> 组内归一化 A_k = (R_k - mean) / (std + eps)     # 标准 GRPO advantage
  -> zero-std group 统计
  -> action-token loss mask
  -> canary gate
```

运行：

```bash
python tools/triage_agent/grpo_dryrun.py --group-size 8 --seed 0
```

canary gate（任一失败退出码非 0）：

- `zero_std_ratio <= 0.30`（大多数 group 有 reward 方差，GRPO 才有梯度）；
- 至少两个结果 reward 分项具有非零方差；
- action-token loss mask 非空。

真机训练只需把 `StubPolicy` 换成 TRL 包装的模型策略（实现 `rollout.Policy` 接口的
`generate`），reward、advantage、mask、gate 全部复用本 harness。核心接入点：

```python
from triage_agent.rollout import run_episode
from triage_agent.active_reward import shaped_reward
from triage_agent.grpo_dryrun import group_relative_advantage

rollouts = [run_episode(trl_policy, scenario) for _ in range(K)]
rewards  = [shaped_reward(scenario, r.trace()).total for r in rollouts]
advs, zero_std = group_relative_advantage(rewards)   # A_k 只作用于 action token
```

> 说明：`StubPolicy` 不是学习到的策略，它只证明管线正确；`_rng` 用 SHA-256 保证跨进程
> 可复现（Python 内置 `hash()` 带随机盐，不能用）。

## 8. 真机 GRPO 训练（需 GPU + torch/TRL）

> **已失效。** 见 [V3 设计文档](v3_design.md) 第 6 节。

`tools/triage_agent/train_grpo.py` 是完整的多轮 GRPO 训练器：

- 默认 `--model Qwen/Qwen3-4B-Instruct`，QLoRA，Qwen3 thinking **关闭**（动作是短 JSON，长推理链只会拖慢 rollout、藏住 JSON）；
- 复用已测试的 `rollout.run_episode` 驱动环境、L2 `shaped_reward` 计算奖励、`grpo_dryrun.group_relative_advantage` 归一化优势；
- **policy-gradient 更新那一步**（log-prob 重算、action-token loss-mask、PPO-clip、KL）标记为 `NotImplementedError`，需要在有 GPU 的环境里补全——它是标准 GRPO 数学，只作用于 `rollout.action_token_spans()` 和 `advantages`，不改变前面已经测试通过的 reward/advantage 主干。

CPU 上验证训练管线（不加载模型）：

```bash
python tools/triage_agent/train_grpo.py --dry-run
```

真机训练（2×4090 + QLoRA，你需要先装 `torch`/`transformers`/`peft`/`bitsandbytes`）：

```bash
python tools/triage_agent/train_grpo.py \
    --model Qwen/Qwen3-4B-Instruct \
    --group-size 8 --steps 200 --lr 1e-6 --beta 0.5 \
    --output-dir outputs/triage_agent/grpo
```

参数说明：

- `--model`: 基座模型（必须 **Instruct**，不能 Base——Base 模型输出格式不稳定，GRPO 起点就 zero-std）
- `--group-size`: 每个病例采样 K 条 rollout（K 越大方差越低，但显存/时间线性增长）
- `--beta`: L2 DecisionGain 过程奖励权重（默认 0.5）
- `--no-qlora`: 关闭 4-bit 量化（仅当你显存够全精度时）
- `--thinking`: 启用 Qwen3 thinking 模式（**不推荐**，短 JSON 动作不需要长推理）

模型选择理由（见前面"为什么用 Instruct"部分）：Instruct 已学会遵循指令 + 结构化输出，GRPO 起点就能产出合法、有方差的动作，避免 zero-std。Base 模型需要先 SFT 教格式，在 300 元预算下不划算。

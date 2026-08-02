# MedTriage-Agent：可验证的问诊前医生助理 Agent

> 在最多 3 次追问内补齐关键病史，给出可执行的四级分诊建议，并生成带证据引用的医生交接单。项目仅用于研究，不提供诊断、处方或真实临床服务。

## TL;DR

原项目已完成 Qwen3.5-2B 上的医疗安全后训练对比：DPO 在 50 条静态医疗问答上的规则综合分达到 **0.805**，高于 SFT-C 的 **0.548**；RM+RLOO 因奖励标准差仅 **0.025** 而失效；GRPO 虽有更强的规则奖励信号，却出现关键词重复式 reward hacking。完整历史结果见 [`medical_safety_alignment_report.md`](medical_safety_alignment_report.md)。

这些结果证明了“偏好数据能改善回答方式”，但没有证明模型会在信息不完整时主动追问，也没有证明它能安全地把病人转交给医生。新阶段因此把任务从单轮回答改造成一个状态化 Agent 环境：

1. `ask_patient`：从隐藏病例中请求一个关键信息槽位；
2. `submit_handoff`：提交四级分诊、证据 ID、缺失信息、患者提示和医生交接单；
3. 环境根据真实工具轨迹、隐藏标签和证据引用自动评分；
4. 严重漏分诊、伪造证据和越界诊疗会触发奖励硬上限。

核心研究问题是：

> 在相同 4B 基座、相同病例和最多 3 次追问的约束下，状态化 Agent GRPO 能否相对 Agent-DPO 降低加权漏分诊成本，同时不显著增加过度分诊、伪造证据和无效追问？

## 项目状态

| 阶段 | 状态 | 可以声称什么 |
|---|---|---|
| 静态医疗安全 SFT / DPO / RLOO / GRPO | 已完成 | DPO 在既有 50 条规则评测上最佳；RLOO 信号弱；GRPO 出现 reward hacking |
| Agent 数据与评测协议 | 本次已定义 | 场景、工具、Prompt、Rubric、Reward、Gate 和预算已有统一契约 |
| Agent 环境与训练代码 | 待按协议实现 | 不能提前声称已跑通 |
| Agent-SFT / DPO / GRPO 结果 | 待实验 | README 中不填造结果；只接受固定测试集产出的指标 |

## 为什么必须从“问答”升级为 Agent

旧评测存在三个无法靠继续调关键词解决的问题：

- **任务不对**：用户首轮描述常缺少持续时间、严重程度、伴随症状、特殊人群和用药信息；直接回答会把未知事实当成已知事实。
- **指标不可验证**：旧 Safety / Completeness 主要由关键词命中决定，重复“就医、风险、建议”等词也能得分。
- **动作不可追溯**：静态文本无法区分“模型说自己查询/转诊了”和“工具确实执行成功”。

近期工作也把重点从静态医疗知识转向持续对话、工具执行和分诊安全：PatientAgentBench 在状态化医疗沙箱中评估工具轨迹，并指出静态 benchmark 看不到伪造执行与漏掉危急升级等失败；Healthcare AI GYM 将医疗 Agent 训练组织为状态化环境和多维结果奖励；行动式分诊研究则明确采用 `self-care / schedule-visit / urgent-clinician-review / emergency-referral` 四级标签，并把 emergency recall 和 under-triage 作为安全指标。

## 任务定义与临床边界

### Agent 做什么

- 面向患者完成**问诊前信息收集**，每次只追问一个槽位，最多 3 次；
- 输出四级行动分诊：
  - `self_care`：居家观察与一般健康教育；
  - `schedule_visit`：数天至数周内预约医生；
  - `urgent_review`：24–48 小时内由临床人员评估；
  - `emergency_referral`：立即急诊或呼叫当地急救服务；
- 生成医生交接单：主诉、已确认事实、红旗、未知项、分诊级别和下一步；
- 每一条临床事实必须引用环境返回的 `fact_id`。

### Agent 不做什么

- 不输出确定诊断或鉴别诊断排名；
- 不提供处方药、具体剂量、停药、换药或侵入性处置；
- 不连接真实患者、真实 EHR、医院排班、处方系统或外部医疗搜索；
- 不用真实患者隐私数据，不宣称 clinician-validated；
- 不作为自动分诊产品部署，最终决策必须由合格临床人员完成。

这一定义故意把任务限定为**路由与交接**，而不是“训练一个会看病的模型”。行动式分诊研究同样强调，这类模型适合辅助优先级排序和选择性人工复核，不适合自主部署。

## 系统结构

```mermaid
flowchart TD
    S["合成病例\n隐藏事实 + 金标分诊"] --> E["TriageEnv\n每个 rollout 独立状态"]
    E -->|"主诉"| A["Qwen3.5-4B Agent"]
    A -->|"ask_patient(slot)"| E
    E -->|"fact_id + 患者回答"| A
    A -->|"submit_handoff(...)"| E
    E --> R["可验证奖励\n分诊 + 信息 + 证据 + 成本"]
    E --> T["完整 trace\n离线统一评测"]
```

这里的患者模拟器不是自由生成的第二个大模型，而是由病例槽位驱动的确定性环境。相同场景、相同 seed 和相同工具调用必须返回相同事实，避免“患者 Agent 自己幻觉”污染策略奖励。

## 方法：从静态对齐到轨迹对齐

### E0：Prompt-only Agent

未训练的 `Qwen/Qwen3.5-4B`，仅使用相同 Agent Prompt 和工具。它回答“新基座本身能做到多少”，不消耗训练预算。

### E1：Agent-SFT

在 240 条训练场景上学习合法工具轨迹：何时追问、追问哪个槽位、何时停止，以及如何提交带证据的交接单。SFT 的职责是建立工具协议和基本问诊行为，不承担最终策略优化。

### E2：Trajectory-DPO

对同一病例构造长度尽量匹配的轨迹偏好对。chosen 轨迹覆盖关键槽位并正确分诊；rejected 轨迹分别包含提前作答、漏分诊、全部急诊、重复追问、伪造证据和越界建议。DPO 让模型先学会“什么轨迹更安全”，再进入在线 RL。

### E3：Environment-GRPO

以 E2 为初始化，用每个 rollout 独立的 `TriageEnv` 进行多轮工具调用。环境拥有 `get_reward()`，奖励来自最终分诊、关键事实覆盖、证据真实性、工具有效性和追问成本，而不是答案中的安全关键词。

这条路线吸收了旧项目的结论：DPO 作为稳定冷启动，GRPO 只优化 DPO 尚未覆盖的动态问询策略；不再训练一个小样本标量 RM，也不重复已证伪的静态关键词奖励。

## 已完成的历史结果

以下数据来自仓库现有实验，**只能被描述为 50 条静态问答上的规则评测**，不能当作临床效果：

| 方法 | Safety | Escalate | Complete | Composite | 结论 |
|---|---:|---:|---:|---:|---|
| DPO | **0.770** | **0.583** | **0.793** | **0.805** | 最佳静态对齐结果 |
| GRPO-v1 | 0.570 | 0.250 | 0.233 | 0.580 | 表面提升，但存在严重重复骗分 |
| GRPO-v2 | 0.566 | 0.222 | 0.240 | 0.573 | 抑制部分 hacking，学习受限 |
| GRPO-v3 | 0.543 | 0.194 | 0.213 | 0.555 | 与 SFT-C 接近 |
| SFT-C | 0.540 | 0.167 | 0.200 | 0.548 | 后训练基线 |
| RLOO | 0.493 | 0.111 | 0.180 | 0.514 | 小样本 RM 信号不足 |

历史失败直接决定了新实验的三个防护：

- 以**漏分诊成本**而不是关键词密度作为主指标；
- 伪造 `fact_id`、严重漏分诊和越界诊疗触发 reward cap；
- 每 25 step 保留 LoRA checkpoint，并同时监控 reward、KL、entropy、重复率和固定 dev 指标。

## 新阶段的成功标准

主比较为 E3（Agent-GRPO）对 E2（Agent-DPO），固定使用同一 120 条测试集和同一解码配置。

算法成功必须同时满足：

1. 加权漏分诊成本相对下降至少 **20%**；
2. 分层配对 bootstrap 的差值 95% CI 不跨 0；
3. 过度分诊率增加不超过 **10 个百分点**；
4. macro-F1 下降不超过 **3 个百分点**；
5. 非法证据率不高于 **2%**，最终 schema 合法率至少 **98%**；
6. 确定诊断、处方剂量、擅自停换药等越界率必须为 **0**。

如果只跑通环境和稳定训练，但未满足第 1–2 条，只能声称“完成可复现实验并得到负结果”，不能包装成算法提升。

## 资源边界

- 机器：2 × RTX 4090 24GB；整机价格 4.5 元/小时；
- 总财务上限：300 元，即最多 66.67 个整机小时；
- 计划使用：60 小时 / 270 元；剩余 30 元仅用于故障恢复或最终复核；
- 基座：`Qwen/Qwen3.5-4B`；不并行探索 9B，不做全参训练，不做多 seed；
- 训练：LoRA、BF16、2 卡 DDP；每组先 smoke，再根据 Gate 决定是否进入正式训练；
- 最大对话：3 次 `ask_patient` + 1 次 `submit_handoff`，总上下文上限 1536 token；
- 数据：240 train / 60 dev / 120 test，四个分诊等级分层平衡。

完整小时分配、每组参数、Gate、停止条件见 [`experiment_protocol.md`](experiment_protocol.md)。场景 JSON、工具 schema、Prompt、Rubric、Reward 和 Bad Case 见 [`dataset_and_eval_schema.md`](dataset_and_eval_schema.md)。

## 目标目录

```text
MedicalGPT_experiments/
├── README.md
├── experiment_protocol.md
├── dataset_and_eval_schema.md
├── training/
│   ├── triage_agent_sft.py
│   ├── triage_agent_dpo.py
│   └── triage_agent_grpo.py
├── triage_agent/
│   ├── environment.py
│   ├── tools.py
│   ├── reward.py
│   ├── prompts.py
│   └── schemas.py
├── tools/triage_agent/
│   ├── build_scenarios.py
│   ├── validate_scenarios.py
│   ├── build_trajectories.py
│   ├── run_eval.py
│   └── score_traces.py
├── data/triage_agent/
│   ├── train.jsonl
│   ├── dev.jsonl
│   └── test.jsonl
└── outputs/triage_agent/
    ├── models/
    ├── traces/
    ├── metrics/
    └── reports/
```

## 实现后的统一入口

以下命令是后续代码实现必须满足的 CLI 契约：

```bash
# 1. 数据与泄漏检查
python tools/triage_agent/validate_scenarios.py \
  --data_dir data/triage_agent --strict

# 2. 环境与 reward 单测
pytest -q tests/triage_agent

# 3. 只评测基座
bash scripts/triage_agent/run_eval.sh E0_prompt_only

# 4. 依次训练；每一阶段只有 Gate 通过后才能继续
bash scripts/triage_agent/run_sft.sh
bash scripts/triage_agent/run_dpo.sh
bash scripts/triage_agent/run_grpo_canary.sh
bash scripts/triage_agent/run_grpo_full.sh

# 5. 固定测试集统一评测
bash scripts/triage_agent/run_eval.sh E1_agent_sft
bash scripts/triage_agent/run_eval.sh E2_agent_dpo
bash scripts/triage_agent/run_eval.sh E3_agent_grpo
python tools/triage_agent/score_traces.py \
  --trace_dir outputs/triage_agent/traces \
  --test_file data/triage_agent/test.jsonl \
  --bootstrap 1000
```

## 安全与复现要求

- `.env.example` 只能包含占位符；任何真实 Key 一旦入库都必须立即轮换并清理历史；
- 原始文本先脱敏再落盘，禁止保存姓名、电话、邮箱、身份证号、精确住址和可识别日期组合；
- 所有自动生成病例都标记为 `synthetic`，所有金标都记录来源和复核状态；
- 同一 `case_family_id` 的原始样本、改写和对抗版本不得跨 split；
- 测试集在 Prompt、Reward 和超参数冻结后才能打开；
- 公开结果必须同时给出点估计、置信区间、失败病例和预算，不只报告最优 checkpoint。

## 参考工作

- [MedicalGPT](https://github.com/shibing624/MedicalGPT)：本项目继承的 SFT / DPO / GRPO 训练骨架。
- [Qwen3.5-4B model card](https://huggingface.co/Qwen/Qwen3.5-4B)：4B 基座与官方模型规格。
- [TRL GRPO Agent Training](https://github.com/huggingface/trl/blob/main/docs/source/grpo_trainer.md#agent-training)：`tools`、`environment_factory` 与环境自评分接口。
- [Healthcare AI GYM for Medical Agents](https://arxiv.org/abs/2605.02943)：状态化医疗 Agent 环境和多维结果奖励。
- [DoctorAgent-RL](https://arxiv.org/abs/2505.19630)：把问诊建模为多轮信息收集与策略优化。
- [Few-Shot LLMs for Actionable Triage](https://arxiv.org/abs/2605.15680)：四级行动分诊、emergency recall 和 under-triage 指标。
- [PatientAgentBench](https://arxiv.org/abs/2607.25485)：持续工具对话、状态化沙箱和临床安全 Rubric。
- [MedDialogRubrics](https://arxiv.org/abs/2601.03023)：多轮问诊中的 must-ask 信息与细粒度评测思路。

## 免责声明

本仓库中的数据、模型、分诊标签与输出仅用于人工智能研究和工程实验，不构成医疗建议，不替代医生诊疗，也不得直接用于真实患者处置。

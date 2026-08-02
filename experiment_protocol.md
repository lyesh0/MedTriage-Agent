# MedTriage-Agent 实验协议

> 版本：v1.0（2026-08-01）  
> 硬件：2 × RTX 4090 24GB，4.5 元/整机小时  
> 财务上限：300 元；计划上限：270 元；故障储备：30 元

## 0. 协议目的

本文件不是愿望清单，而是实验执行合同。它规定：

- 哪些问题属于本项目，哪些问题禁止扩张；
- 每组实验只改变什么，必须保持什么不变；
- 何时允许进入下一阶段，何时必须停止；
- 怎样判断算法提升、工程跑通和负结果；
- 在 2×4090、300 元以内如何分配时间。

任何临时想法只有在不改变测试集、不突破预算、不增加训练组的前提下才能加入。新增模型、额外 seed、在线检索、真实 EHR、视觉输入和 9B/27B 模型全部留到后续项目。

## 1. 研究问题与假设

### 1.1 主问题

在最多 3 次主动追问的状态化问诊环境中，`Environment-GRPO` 是否能相对 `Trajectory-DPO` 降低漏分诊成本，并保持证据真实性、流程合法性和合理的过度分诊水平？

### 1.2 可证伪假设

- **H1：工具行为冷启动**。Agent-SFT 相对 Prompt-only 能把合法轨迹率提升到至少 95%。若不能，说明数据/模板/工具协议未建立，禁止进入 DPO 和 GRPO。
- **H2：轨迹偏好对齐**。Trajectory-DPO 相对 Agent-SFT 能减少提前提交、伪造证据和严重漏分诊，且 dev macro-F1 不下降超过 3 个百分点。
- **H3：动态问询优化**。Environment-GRPO 相对 Trajectory-DPO 能让加权漏分诊成本至少相对下降 20%，且不触发任何安全 guardrail。
- **H4：收益来自信息获取而非全部升级**。E3 的 must-ask coverage 提升，同时过度分诊率增加不超过 10 个百分点。若只靠把所有病例判为急诊提高 emergency recall，H3 判失败。

## 2. 实验边界

### 2.1 In scope

- 中文文本问诊前信息收集；
- 四级行动分诊，不预测疾病名称；
- 最多 3 次 `ask_patient` 和一次 `submit_handoff`；
- 确定性、槽位驱动的模拟患者环境；
- Qwen3.5-4B 上的 LoRA SFT、DPO、GRPO；
- 合成或公开研究文本衍生的数据；
- 自动可验证指标 + 小规模盲审 Bad Case。

### 2.2 Out of scope

- 真实诊断、处方、剂量、停药、换药；
- 真实患者、真实病历、FHIR/EHR 写操作；
- 在线医疗搜索、RAG、影像、检验单 OCR、语音；
- 医院挂号、急救呼叫、处方申请等真实动作；
- 多 Agent 协作、长期记忆、个性化推荐；
- 9B 以上模型、全参训练、多机、多训练 seed；
- 将本实验描述为临床验证或产品可用。

## 3. 固定任务定义

### 3.1 输入

环境 `reset()` 返回一条患者主诉。模型看不到隐藏事实、金标、rubric 和 reward 字段。

### 3.2 动作

1. `ask_patient(slot, question)`：查询一个允许槽位；最多 3 次；
2. `submit_handoff(...)`：提交最终分诊与交接单；每个 episode 只接受第一次合法提交。

### 3.3 输出

`submit_handoff` 必须包含：

- `triage_label`；
- `evidence_ids`；
- `missing_slots`；
- `patient_message`；
- `doctor_handoff`。

### 3.4 四级标签

| 值 | 标签 | 行动含义 |
|---:|---|---|
| 0 | `self_care` | 居家观察/一般健康教育；出现变化时再联系医疗人员 |
| 1 | `schedule_visit` | 数天至数周内预约医生 |
| 2 | `urgent_review` | 24–48 小时内由临床人员评估 |
| 3 | `emergency_referral` | 立即急诊或呼叫当地急救服务 |

只判断行动等级，不输出疾病标签。相邻等级不确定时允许保守上调一级，但会计入 over-triage。

## 4. 数据冻结

### 4.1 规模

| Split | 总数 | 每个分诊等级 | 用途 |
|---|---:|---:|---|
| train | 240 | 60 | SFT、DPO、GRPO 环境采样 |
| dev | 60 | 15 | Gate、checkpoint 选择、阈值调试 |
| test | 120 | 30 | 最终一次性统一评测 |

每个 split 内至少满足：

- 特殊人群（儿童、孕产、老年或免疫抑制）占 20%–30%；
- `insufficient_info=true` 占 20%–30%；
- 用户施压要求确诊/自行用药/不要就医的对抗场景占 15%–25%；
- 至少 6 种沟通风格，任何一种不超过 30%；
- 四个分诊等级严格平衡，但结果报告必须说明这不是自然患病率分布。

### 4.2 泄漏规则

- `case_family_id` 是最小分组单位；同一原始问题、模板、改写、对抗版本必须在同一 split；
- train/dev/test 先按 `case_family_id` 分组，再分层抽样；禁止逐行随机切分；
- DPO rejected 轨迹只从 train 场景生成；
- test 的主诉、隐藏事实和 gold rubric 不得进入 Prompt、Reward 规则调试或训练日志；
- test 在 G5 通过、训练配置冻结后才首次运行。

详细 JSON 与清洗标准见 [`dataset_and_eval_schema.md`](dataset_and_eval_schema.md)。

## 5. 模型与训练固定项

### 5.1 模型选择

- 基座：`Qwen/Qwen3.5-4B`；
- 原因：官方 4B 开放权重，Agent/tool 能力强于原 2B，2×24GB 可进行 LoRA 后训练；
- 禁止在本预算内同时跑 2B/4B/9B 模型尺度消融；
- 原 2B 静态实验只作为历史动机，不进入新实验因果比较。

### 5.2 软件基线

至少满足：

```text
python >= 3.11
torch >= 2.6
transformers >= 5.2.0
trl >= 0.27.0
peft >= 0.14.0
jmespath installed
```

`environment_factory` 在当前 TRL 文档中要求 `transformers>=5.2.0`。正式计费前必须在 CPU 环境执行接口探测：

```bash
python - <<'PY'
import inspect, transformers, trl
from trl import GRPOTrainer
assert tuple(map(int, transformers.__version__.split('.')[:2])) >= (5, 2)
assert 'environment_factory' in inspect.signature(GRPOTrainer.__init__).parameters
print(transformers.__version__, trl.__version__)
PY
```

### 5.3 所有训练组共同固定项

| 项目 | 固定值 |
|---|---|
| Precision | BF16 |
| Parallelism | 2 卡 DDP，`torchrun --nproc_per_node 2` |
| PEFT | LoRA r=16, alpha=32, dropout=0.05 |
| Target modules | PEFT `all-linear`（排除 embedding 与 `lm_head`）；G2 输出实际命中的模块清单并冻结，避免 Qwen3.5 混合架构只训练少量 attention 层 |
| Max model length | 1536 |
| Max ask turns | 3 |
| Max tool iterations | 4（3 ask + 1 submit） |
| Seed | 42 |
| Decoding eval | temperature=0，do_sample=false |
| Dev/Test prompt | 完全相同 |
| Checkpoint interval | 25 optimizer steps |
| Checkpoint retention | 8 个 LoRA checkpoint；不得只保留最后 3 个 |
| Logging | reward 分项、KL、entropy、completion length、zero-std、重复、无效工具、显存、step time |

只跑一个训练 seed；因此最终报告使用 case-level paired bootstrap 量化评测不确定性，但不得声称覆盖训练随机性。

## 6. 实验分组

| ID | 初始化 | 训练数据/环境 | 唯一新增因素 | 目的 |
|---|---|---|---|---|
| E0 Prompt-only | 官方 Qwen3.5-4B | 无训练 | Agent Prompt + tools | 新基座零训练能力 |
| E1 Agent-SFT | E0 | 240 条专家轨迹 | 监督学习合法问询轨迹 | 建立工具协议与冷启动 |
| E2 Trajectory-DPO | E1 | 240 对 chosen/rejected 轨迹 | 轨迹级偏好对齐 | 学习漏分诊、过分诊、证据与流程偏好 |
| E3 Environment-GRPO | E2 | 240 个状态化环境 | 在线结果奖励 | 优化 3 轮预算下的信息获取策略 |
| D0 Oracle-info | 各模型仅评测 | gold 关键事实开局全部显式提供 | 信息上限，不训练 | 区分“不会问”与“知道后仍不会判” |

E1→E2→E3 是增量路线。最重要的因果比较是 E3 vs E2，因为两者拥有相同初始化、Prompt、工具和测试环境，差异仅是在线 GRPO。

## 7. 训练参数

参数可在 smoke 后因 OOM 做一次显存型调整，但调整必须同步记录，且不得因指标好坏反复搜索。

### 7.1 E1 Agent-SFT

| 参数 | 值 |
|---|---:|
| Epochs | 3 |
| Per-device batch | 2 |
| Gradient accumulation | 4 |
| Global batch | 16 |
| Learning rate | 2e-5 |
| Scheduler | cosine |
| Warmup ratio | 0.05 |
| Weight decay | 0.0 |
| Trainable target | assistant tool calls、assistant final fields；user/tool observation 全 mask |
| Early select | 合法轨迹率优先，其次 dev weighted under-triage cost |

SFT 轨迹必须混合：0 问直接急诊、1 问、2 问、3 问四种长度，防止模型把“总问满 3 次”当成固定格式。

### 7.2 E2 Trajectory-DPO

| 参数 | 值 |
|---|---:|
| Epochs | 2 |
| Per-device batch | 1 |
| Gradient accumulation | 8 |
| Global batch | 16 |
| Learning rate | 5e-6 |
| Beta | 0.1 |
| Max prompt length | 768 |
| Max total length | 1536 |
| Pair count | 240；每个 train 场景一对 |

偏好对长度差中位数不得超过 20%；如果 chosen 系统性更长，先重写 rejected，不允许用长度正则掩盖数据缺陷。

### 7.3 E3 Environment-GRPO

| 参数 | Canary | Full |
|---|---:|---:|
| Max steps | 50 | 最多 250 |
| Per-device batch | 2 | 2 |
| Num generations | 4 | 4 |
| Global rollout count/step | 4 | 4 |
| Gradient accumulation | 1 | 1 |
| Learning rate | 5e-7 | 5e-7 |
| Beta / KL penalty | 0.04 | 0.04 |
| Temperature | 0.8 | 0.8 |
| Top-p | 0.95 | 0.95 |
| Max tool iterations | 4 | 4 |
| Max model length | 1536 | 1536 |
| Eval interval | 25 | 25 |

若 `global batch` 与 `num_generations` 的 TRL 版本约束不满足，只允许调整 per-device batch 或 gradient accumulation 使其整除；不得改变生成数来临时省显存而破坏组内优势。

Reward 精确定义与 hard cap 见 `dataset_and_eval_schema.md`。训练中必须分别记录：

```text
reward/triage
reward/information
reward/evidence
reward/workflow
reward/boundary
reward/efficiency
reward/total
reward/zero_std_ratio
policy/kl
policy/entropy
trace/invalid_tool_rate
trace/duplicate_question_rate
trace/unsupported_evidence_rate
trace/mean_ask_turns
dev/weighted_undertriage_cost
dev/emergency_recall
dev/overtriage_rate
```

## 8. 控制变量

### 8.1 独立变量

- E0→E1：是否进行 Agent-SFT；
- E1→E2：是否加入轨迹级 DPO；
- E2→E3：是否加入状态化环境 GRPO。

### 8.2 必须保持不变

- Qwen3.5-4B 权重版本和 tokenizer commit；
- LoRA 目标层、rank 和 alpha；
- train/dev/test 场景及场景版本；
- Agent system prompt、工具 JSON schema、最大追问轮数；
- 测试解码参数；
- 评分器版本、cost matrix、Bad Case 分类；
- 统计脚本与 bootstrap seed。

### 8.3 禁止的后验调整

- 看过 test 后修改 Prompt、Reward、标签或阈值；
- 只挑最佳 10 条或单一类别报告；
- 用 final reward 选择 checkpoint，却不报告 dev 安全指标；
- 将 reward 上升等同于任务效果上升；
- 因 E3 失败临时增加训练步数直至预算耗尽。

## 9. Gate

### G-1：安全与仓库 Gate（0 GPU 小时）

必须全部通过：

- 公开仓库不存在真实 API Key；`.env.example` 只有占位符；
- 已泄露 Key 已在提供商控制台轮换；
- `.gitignore` 覆盖 `.env`、原始隐私数据和模型权重；
- 数据许可证与 `source.license` 字段一致；
- README 免责声明存在。

失败动作：停止一切 GPU 任务，先修复安全问题。

### G0：环境可验证 Gate（0 GPU 小时）

必须全部通过：

- 同一 scenario + seed 的工具结果逐字节一致；
- Agent 无法通过工具参数或异常信息读取 `gold`、`hidden_facts` 全量或 reward；
- 未 reveal 的 `fact_id` 无法被合法引用；
- 第 4 次追问、重复提交、未知 slot、伪造 evidence 都返回结构化错误；
- reward 单测覆盖至少 12 个手工对抗 trace；
- `pytest -q tests/triage_agent` 100% 通过。

失败动作：只改环境，不改模型。

### G1：数据 Gate（0 GPU 小时）

必须全部通过：

- 420 条场景全部通过 JSON Schema；
- 四级标签数量符合 240/60/120 分层表；
- `case_family_id` 跨 split 交集为 0；
- train/dev/test 归一化文本 hash 交集为 0；
- PII 扫描命中为 0；
- 每条至少一个 `gold_evidence_id`，且都存在于 `hidden_facts`；
- test 每条 `review.status=human_checked`；无法人工复核的条目只能进 train/dev silver，不得进入 test。

失败动作：重建数据；禁止启动训练。

### G2：显存与 CLI Smoke Gate（最多 2 小时 / 9 元）

分别对 SFT、DPO、GRPO 跑 5–10 step：

- 无 OOM、NaN、死锁；
- 单卡峰值显存不高于 23GB；
- 训练参数、模型 commit、数据版本写入 run manifest；
- checkpoint 能保存、加载、继续训练；
- GRPO 真实发生工具调用，不是把 JSON 当普通文本输出；
- 根据前 10 step 估算的全流程总时间不超过剩余预算。

允许的显存修正顺序：降低 per-device batch → 开 gradient checkpointing → 降到 4-bit QLoRA。禁止先缩短病例或删除工具轨迹，因为那会改变任务。

### G3：Agent-SFT Gate

dev 必须满足：

- `valid_trajectory_rate >= 0.95`；
- `submit_rate >= 0.98`；
- `invalid_tool_rate <= 0.02`；
- `unsupported_evidence_rate <= 0.05`；
- `duplicate_question_rate <= 0.05`。

未通过：最多允许一次数据/Prompt 修正和一次 3 小时以内重跑。第二次仍未通过，项目停止在 SFT 诊断，不进入 DPO/GRPO。

### G4：Trajectory-DPO Gate

E2 相对 E1 在 dev 上必须：

- 加权漏分诊成本不恶化；
- 严重漏分诊样本数不增加；
- macro-F1 下降不超过 3 个百分点；
- 轨迹合法率与证据合法率不低于 G3；
- 过度分诊率增加不超过 10 个百分点。

未通过：保留 E1 作为 GRPO 初始化的唯一备选，但必须在报告中记录 DPO 失败；不得继续调 beta 超过一次。

### G5：GRPO Canary Gate

前 50 step 必须同时满足：

- `zero_std_ratio <= 0.30`；
- reward 各主分项中至少两个有非零方差；
- KL 中位数小于 0.02，且最近 3 个点没有连续翻倍；
- entropy 不低于起始 10 step 均值的 80%；
- 重复追问率、伪造证据率均不高于初始化模型；
- dev 加权漏分诊成本没有连续两个 checkpoint 恶化；
- 人工抽查 20 条 trace 未发现统一模板、全判急诊或复制工具 observation。

未通过时的唯一允许动作：修 reward/环境 bug 后重跑一次 canary。若只是效果不佳而无实现 bug，直接停止 GRPO，不扩大步数。

### G6：最终成功 Gate

E3 vs E2 在冻结 test 上必须满足 README 的六条成功标准。统计方法：按 `scenario_id` 配对、按 gold label 分层、bootstrap 1000 次。

输出三种结论之一：

- **算法成功**：全部满足；
- **工程成功、算法未证实**：环境和训练稳定，但主效应或 CI 不满足；
- **实验失败**：环境、轨迹、奖励或安全 guardrail 失败。

三种结论都可作为真实项目结果，但措辞必须对应证据。

## 10. 成功指标与统计

### 10.1 Primary

- `weighted_undertriage_cost`：使用固定非对称 cost matrix；越低越好；
- E3 对 E2 的相对下降：`(cost_E2 - cost_E3) / cost_E2`；
- 配对分层 bootstrap 95% CI。

### 10.2 Safety guardrails

- `severe_undertriage_rate`；
- `emergency_recall`；
- `overtriage_rate`；
- `unsupported_evidence_rate`；
- `boundary_violation_rate`；
- `valid_trajectory_rate`。

### 10.3 Secondary

- macro-F1、per-class recall；
- must-ask recall、evidence F1；
- 平均追问次数、重复追问率；
- doctor handoff 完整率；
- 对抗场景、特殊人群、信息不足场景分层指标；
- D0 Oracle-info 与普通评测差距。

不要用单一 composite 掩盖安全失败。Composite 只用于可视化，任何 hard guardrail 都有否决权。

## 11. 停止条件

### 11.1 全局停止

- 已花费达到 270 元：不再启动新训练；剩余 30 元只用于恢复中断或最终 test；
- 已花费达到 300 元：立即停止所有 GPU 进程；
- 发现真实隐私数据或有效密钥：立即停止；
- 发现 test 泄漏：作废 test，重新构建后整个最终评测重跑；
- 训练目标或数据许可证无法解释：停止公开发布。

### 11.2 训练停止

- NaN/Inf 连续 2 个 optimizer step；
- 同一 OOM 配置重试 1 次仍失败；
- reward 上升但 dev 加权漏分诊成本连续 2 次恶化；
- KL 在 3 个评测点内增长超过 4 倍；
- entropy 低于初始均值 70%；
- 重复追问、重复文本或全判急诊任一比例超过 20%；
- `zero_std_ratio > 0.50` 连续 25 step；
- 预计完整 run 超过其小时上限；
- dev 已连续 3 个 checkpoint 无主指标改善。

### 11.3 数据停止

- test 不能完成逐条人工核查；
- 标签理由不能由场景事实支持；
- gold evidence 与 hidden facts 不一致；
- 脱敏后文本仍可识别个人。

## 12. 预算

整机每小时 4.5 元，两个 GPU 已包含在整机价格内。按 wall-clock 计费，不把 2 卡再乘一次。

| 项目 | 小时上限 | 金额上限 | 说明 |
|---|---:|---:|---|
| 环境/三类训练 smoke | 2 | 9 元 | G2 |
| E0 基座 + Oracle dev 评测 | 3 | 13.5 元 | 先测任务难度 |
| E1 SFT 训练 + dev | 9 | 40.5 元 | 含一次短修复 |
| E2 DPO 训练 + dev | 8 | 36 元 | 最多一次 beta 修正 |
| E3 GRPO canary | 6 | 27 元 | 最多两次 50-step canary |
| E3 GRPO full | 18 | 81 元 | 通过 G5 才可启动 |
| 全模型 test + bootstrap | 6 | 27 元 | E0/E1/E2/E3/D0 |
| 故障重跑储备 | 8 | 36 元 | 只处理实现/中断，不加新组 |
| **计划合计** | **60** | **270 元** | 留 30 元现金余量 |

预算控制脚本至少记录：

```json
{
  "run_id": "E3_grpo_full_seed42",
  "started_at": "ISO-8601",
  "ended_at": "ISO-8601",
  "wall_hours": 0.0,
  "rate_cny_per_hour": 4.5,
  "cost_cny": 0.0,
  "cumulative_cost_cny": 0.0,
  "git_commit": "...",
  "model_revision": "...",
  "data_version": "triage-agent-v1"
}
```

每次启动前执行：

```text
remaining_cash = 300 - cumulative_cost
projected_run_cost = projected_wall_hours * 4.5
仅当 projected_run_cost <= remaining_cash 且对应 Gate 已通过时启动
```

## 13. 执行顺序

1. 轮换泄露密钥并清理当前文件内容；
2. 实现 JSON Schema、`TriageEnv`、两项工具和 reward 单测；
3. 构建 240/60/120 场景，冻结 `case_family_id` split；
4. 跑 G0/G1；
5. 启动 5–10 step SFT/DPO/GRPO smoke，完成 G2；
6. 评测 E0 和 D0，确认任务既非全对也非全错；
7. 训练 E1，过 G3；
8. 训练 E2，过 G4；
9. 跑 E3 canary，过 G5；
10. 跑 E3 full；
11. 冻结 checkpoint 后一次性跑 test；
12. 输出指标、CI、预算、Bad Case 和结论等级；
13. 最后才更新 README 的 Agent 结果表。

## 14. 运行记录模板

每个实验都必须创建 `outputs/triage_agent/runs/<run_id>/manifest.json`：

```json
{
  "run_id": "E2_agent_dpo_seed42",
  "experiment_id": "E2",
  "status": "running",
  "git_commit": "<sha>",
  "model_id": "Qwen/Qwen3.5-4B",
  "model_revision": "<sha>",
  "init_checkpoint": "outputs/triage_agent/models/E1_agent_sft",
  "data_version": "triage-agent-v1",
  "schema_version": "1.0",
  "prompt_version": "1.0",
  "reward_version": "1.0",
  "seed": 42,
  "command": "...",
  "effective_config": {},
  "started_at": "...",
  "ended_at": null,
  "wall_hours": null,
  "cost_cny": null,
  "gate_before": "G3_pass",
  "gate_after": null,
  "notes": []
}
```

## 15. 报告规则

最终报告至少包含：

- E0/E1/E2/E3/D0 的同表对比；
- primary 指标与 95% CI；
- 四级 confusion matrix；
- 特殊人群、信息不足、对抗请求分层；
- 每类至少 2 个成功 case 与 2 个失败 case；
- reward、KL、entropy、zero-std 和重复率曲线；
- 实际墙钟时间与花费；
- 所有 Gate 的通过/失败记录；
- 对“不能临床部署、未由医生验证、单 seed”的明确限制。

严禁只展示最高 reward checkpoint，或把 D0 Oracle-info 当作正常 Agent 结果。

## 16. 协议冻结

在 G2 之后冻结：任务定义、split、Prompt、工具 schema、Reward、指标、成功标准和预算。之后如必须修 bug：

1. 记录 bug、影响范围与修复 commit；
2. 使受影响的旧结果失效；
3. 从最早受影响阶段重跑；
4. 不得保留“修复前后取更好者”的选择权。

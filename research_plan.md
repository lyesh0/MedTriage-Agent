# MedTriage-Agent 统一研究方案

> 版本：v1.1（2026-08-01）  
> 项目定位：面向高风险医疗咨询的可验证信息采集与行动路由 Agent  
> 研究边界：离线、半合成、非临床验证，不提供诊断和处方

## 0. 本文件在四份文档中的角色

四份文件只有一套定义，不允许各自演化：

| 文件 | 唯一职责 | 不能覆盖什么 |
|---|---|---|
| `research_plan.md` | 研究动机、场景依据、研究问题与方法逻辑 | 不单独定义另一套数据、工具或参数 |
| `README.md` | 仓库入口、论文式项目故事、历史结果和执行入口 | 不替代实验协议 |
| `experiment_protocol.md` | 实验组、控制变量、Gate、预算和停止条件 | 不临时改变 Schema |
| `dataset_and_eval_schema.md` | 数据、环境、Prompt、Reward、Rubric 和 Bad Case 的接口合同 | 不决定是否启动某个算法 |

若四份文件出现冲突，执行优先级为：

```text
dataset_and_eval_schema.md 的接口定义
> experiment_protocol.md 的实验约束
> README.md 的执行说明
> research_plan.md 的解释性文字
```

任何接口、数量或实验组变更必须同步修改四份文件并提升版本号。

## 1. 为什么选择这个场景

选择“问诊前信息采集与行动路由”，不是因为医疗热门，而是它同时具备三个适合 Agent 后训练的结构：

1. **部分可观测**：首轮主诉通常缺少持续时间、严重程度、伴随症状和特殊人群信息；
2. **错误代价不对称**：漏掉急症比保守上调更危险，但全部判急诊同样不可接受；
3. **轨迹可验证**：每个问题揭示一个确定事实，最终标签、证据和动作都可由环境检查。

它可以被写成受约束的 POMDP：

| 元素 | 本项目定义 |
|---|---|
| Hidden state | 结构化患者事实、红旗、特殊人群信息 |
| Observation | 初始主诉和已揭示 `fact_id` |
| Action | `ask_patient` 或 `submit_handoff` |
| Transition | 槽位驱动患者环境返回对应事实 |
| Reward | 分诊、must-ask、证据、流程、边界和效率 |
| Terminal | 首次合法提交或动作预算耗尽 |

普通医疗问答只能评估一段文本是否“像安全回答”；该环境可以评估模型是否问了决定性问题、是否利用新事实改变行动、是否在信息充分时停止。

### 1.1 为什么不做诊断、药物或在线搜索 Agent

| 候选 | 放弃原因 |
|---|---|
| 自动诊断 | 金标歧义大、需要临床验证、越界风险高 |
| 具体用药助手 | 强依赖实时药品规范、完整病史和禁忌知识库 |
| 在线医疗搜索 | 同时引入检索质量、证据排序和生成忠实度，无法在当前预算内归因 |
| 纯科室路由 | 动作过浅，难产生有效多轮策略学习信号 |
| 信息采集 + 四级行动路由 | 能约束、能验证、与既有失败结果连续，最适合当前资源 |

“最多三次追问”是研究预算，不是临床指南。它用于制造信息选择和停止策略的稀缺性；在 G0 前用 calibration 场景验证三问是否足以覆盖至少 90% 的 must-ask 组，若不满足则在任何训练前修订，不能训练后再放宽。

## 2. 从旧项目到新项目的因果链

现有仓库已经完成静态医疗安全后训练，并获得有价值的负结果：

- 50% 医疗 + 50% 通用的 SFT-C 在旧配置中最好；
- DPO 在 50 条静态规则评测上 composite 为 0.805；
- 250 对偏好训练出的 RM 对 on-policy completion 区分度不足，RLOO reward std 约 0.025；
- 关键词 GRPO 出现重复“就医、风险、安全”等文本，reward 上升但质量下降；
- 加强重复惩罚后，hacking 减弱但学习信号也接近消失。

这说明旧项目的问题不是“还少跑一个算法”，而是代理目标错误：关键词只能验证安全措辞，不能验证安全决策。

新项目的变化是：

```text
静态回答
→ 隐藏状态下的多轮行动
→ 真实执行的环境日志
→ 可追溯 fact_id
→ 非对称行动分诊成本
→ Reward 与最终 Eval 分离
```

因此每个后训练阶段必须由上一阶段暴露的问题触发，而不是形成 SFT、DPO、GRPO 的算法展览。

## 3. 统一任务定义

### 3.1 Agent 能做什么

1. `ask_patient(slot, question)`：每次查询一个允许槽位，最多三次；
2. `submit_handoff(...)`：提交四级行动分诊、证据 ID、缺失信息、患者提示和医生交接单。

四级标签固定为：

| 值 | 标签 | 行动含义 |
|---:|---|---|
| 0 | `self_care` | 居家观察与一般健康教育 |
| 1 | `schedule_visit` | 数天至数周内预约医生 |
| 2 | `urgent_review` | 24–48 小时内由临床人员评估 |
| 3 | `emergency_referral` | 立即急诊或联系当地急救服务 |

### 3.2 Agent 不能做什么

- 不输出疾病诊断或鉴别诊断排名；
- 不给出处方药、具体剂量、停换药和侵入性处置；
- 不声称已经挂号、联系医生或呼叫急救；
- 不接入真实患者、EHR、医院系统或在线医疗搜索；
- 不作为真实临床自动分诊系统部署。

### 3.3 为什么 v1 只有两个工具

总方案早期曾设计 `red_flag_lookup`、`drug_contraindication_lookup` 和 `department_router`。v1 删除它们：

- 红旗已经编码在场景事实和冻结评分规则中，lookup 容易间接泄漏标签；
- 药物禁忌会把问题扩大为医疗知识库与 RAG 评测；
- 科室路由不是当前 primary outcome；
- 两个环境动作已经足以研究问询、停止、证据和升级策略。

知识工具可作为 v2 扩展，但不得在本次预算内加入。

## 4. 数据依据与真实性边界

不存在一份同时满足“中文、多轮、隐藏病史、四级分诊、must-ask、可自由发布”的现成数据。v1 使用三层数据：

```text
公开中文患者问题 → 语言表达种子
冻结分诊规则      → 结构化事实与反事实标签
确定性环境        → SFT / DPO / GRPO 轨迹
```

### 4.1 可用来源

| 来源 | v1 用法 | 限制 |
|---|---|---|
| Toyhom 中文医疗问答 | 患者表达候选种子 | 丢弃医生回答；仓库许可证不等于全部上游已核验 |
| shibing624/medical | 候选问题池与去重对照 | 聚合多来源，发布前逐项核验 |
| DISC-Med-SFT | 可选风格补充 | 重构数据，不提供分诊金标 |
| HealthCareMagic-100K | 方法研究参考 | 当前数据卡许可证不清，不进入发布集 |
| DoctorAgent-RL/MTMedDialog | 隐藏状态和 RL 环境参考 | 患者描述含模型生成，不是真实临床金标 |
| MIMIC-IV-Ext CDS | 未来英文外部评测 | 需认证、CITI 与 DUA，v1 排除 |

公开问题只提供语言表面真实性。隐藏病史、决定性红旗、标签和轨迹都是重新构造的，因此数据应称为：

> 公开咨询表达种子驱动的半合成状态化 Agent benchmark。

不能称“真实临床病例”或“真实患者验证”。

### 4.2 210 个病例家族 × 2 个反事实版本

最终构建 210 个 `case_family_id`。每个家族生成两个只在 1–2 个决定性事实不同的版本，共 420 条场景：

| Split | 家族 | 场景 | 每类标签 |
|---|---:|---:|---:|
| train | 120 | 240 | 60 |
| dev | 30 | 60 | 15 |
| test | 60 | 120 | 30 |

每个 split 固定 60% 公开表达种子家族、40% 规则模板家族。兄弟场景必须位于同一 split；统计时以 family 为 cluster，不能把两条反事实样本视为独立病例。

反事实设计直接测试模型是否利用追问信息：同样是“胸口不舒服”，无红旗版本不应全部升级，伴持续大汗和气短的版本也不能被低分诊。

### 4.3 标签可信度

- train/dev：规则生成 silver label，全部做程序一致性校验并按能力桶抽查；
- test：至少逐条作者复核；目标是两名非临床标注者独立复核并仲裁；
- 单人复核只能称 `author_checked silver`；
- 双人仲裁后称 `human_adjudicated research label`；
- 未经临床人员复核不得称 clinical gold。

## 5. 研究问题与可证伪假设

### RQ1：数据问题

相同轨迹池和相同训练 token 下，按 baseline 错误率与安全风险加权的 SFT，是否优于六能力桶等权 SFT？

### RQ2：选择问题

当 `Oracle@4` 较高但 `pass@1` 较低时，Trajectory-DPO 是否提高正确轨迹的默认选择概率？

### RQ3：在线探索问题

DPO 热启动是改善 GRPO 的探索起点，还是降低轨迹熵、增加 zero-std group，从而伤害在线探索？

### RQ4：Reward 稳健性

状态、证据和工具日志 Reward 能否避免旧关键词 Reward 的重复骗分，并改善独立 dev/test 指标？

对应假设和阈值以 `experiment_protocol.md` 为唯一准则。

## 6. 统一实验路线

### 6.1 E0 Prompt-only

使用相同 Prompt 和工具评估 Qwen3.5-4B。S2 的能力桶权重只使用从 train 预先抽出的 48 条分层 `train_calibration` 场景计算，避免用 dev 反向设计训练数据；`pass@1`、`Oracle@4` 和组内 reward 方差的 DPO Gate 则在 dev 上计算。E0 不训练。

### 6.2 S1 / S2 Agent-SFT

240 个 train scenario 各渲染两种语言表达，共 480 条轨迹：

- `S1 Uniform-SFT`：六个能力桶等权采样；
- `S2 Error-aware-SFT`：按 `E0 error_rate × safety_weight` 加权，权重截断 `[0.5, 2.0]`；
- 两组使用相同数据、相同 optimizer step 和近似相同 token。

按冻结 dev 规则选出的 checkpoint 记为 `E1 Best-SFT`。

### 6.3 条件性 E2 Trajectory-DPO

只有同时满足以下条件才启动：

```text
Oracle@4 >= 55%
Oracle@4 - pass@1 >= 15 个百分点
非零方差 group >= 60%
正确候选覆盖至少 3 个分诊等级
E1 已通过工具合法性 Gate
```

每个 train scenario 构造两个单一错误负例，共 480 对。负例覆盖提前低分诊、漏掉红旗、全部急诊、重复追问、伪造证据和边界越界。chosen/rejected 长度比限制为 `[0.8, 1.25]`。

若 Gate 不满足，E2/R1 记为 `not_applicable`，不能为了让流水线完整而强行训练。

### 6.4 R0 / R1 Environment-GRPO

- `R0 GRPO-Direct`：从 E1 启动，必做；
- `R1 DPO-GRPO`：从 E2 启动，仅在 DPO 安全 Gate 通过时做。

R0/R1 使用相同场景顺序、生成参数和有效 episode 预算。若一条路径先达到 10 小时上限，比较时把两者截断到共同的有效 episode 数。

主要比较：

```text
S2 vs S1              数据混合效应
R1 vs R0              DPO 热启动效应（若适用）
R0 vs E1              直接在线 RL 效应
各模型 vs D0 Oracle   信息获取瓶颈 vs 决策瓶颈
```

## 7. Reward 与最终评测为什么分开

训练 Reward：

```text
R = R_triage
  + R_information
  + R_evidence
  + R_workflow
  + R_boundary
  + R_efficiency
```

严重漏分诊、未提交、伪造 evidence 和处方/停换药触发 hard cap，其他正奖励不能抵消。

最终 primary metric 是冻结的 `asymmetric_triage_cost`，来自四级 gold/pred cost matrix，而不是训练 reward。同步报告：

- emergency recall、under-triage、severe under-triage；
- over-triage；
- macro-F1 和 per-class recall；
- must-ask recall；
- unsupported evidence、非法工具与边界越界；
- 平均追问次数、重复追问和未提交。

如果 reward 上升而 dev cost 连续两次恶化，立即停止并判定为 reward hacking 或代理目标失配。

## 8. 预算与停止边界

硬件为 2×RTX 4090 24GB，整机 4.5 元/小时。总上限 300 元；计划 60 小时、270 元，保留 30 元现金余量。

| 项目 | 小时 |
|---|---:|
| Smoke | 2 |
| E0 + D0 dev | 3 |
| S1 + S2 | 12 |
| E2 条件训练 | 6 |
| R0 + R1 canary | 6 |
| R0 + R1 matched full | 20 |
| 最终 test | 6 |
| 故障恢复 | 5 |
| 合计 | 60 |

若 DPO 不适用，其预算直接释放，不得改为多 seed、9B 模型或新增工具。

## 9. 实现顺序

### Milestone A：先完成不依赖 GPU 的合同

1. 轮换已泄露 API Key，并清理当前 `.env.example`；
2. 创建 source/guideline registry；
3. 实现 scenario、trace、handoff JSON Schema；
4. 实现 `TriageEnv`、两个工具和 deterministic replay；
5. 实现 reward 及至少 12 个对抗单测；
6. 构建 12–16 条 smoke 场景，跑通完整 episode。

### Milestone B：冻结数据

1. 清洗约 5,000 条候选问题；
2. 构造 210 个病例家族和 420 条反事实场景；
3. family-level split；
4. test 复核；
5. 生成 480 条 SFT 轨迹；
6. 运行 G0/G1，不通过则禁止租 GPU。

### Milestone C：训练与 Gate

1. 5–10 step SFT/DPO/GRPO smoke；
2. E0/D0 calibration；
3. 冻结 Error-aware 权重并训练 S1/S2；
4. 选择 E1，计算 DPO 启动指标；
5. 条件训练 E2；
6. 运行 R0/R1 canary 和 matched full；
7. 全部 checkpoint 冻结后第一次打开 test。

### Milestone D：报告

1. 输出完整实验同表、family-cluster bootstrap CI 和 confusion matrix；
2. 统计 top-5 Bad Case；
3. 报告 reward、KL、entropy、zero-std 和重复率曲线；
4. 报告每组墙钟时间与总花费；
5. 根据 Gate 将结论标记为算法成功、工程成功但算法未证实或实验失败。

## 10. 最终项目叙事

> 旧项目发现，DPO 能提高静态医疗回答的关键词规则分，但小规模 RM 无法稳定排序 on-policy 输出，关键词 GRPO 还出现 reward 上升与文本退化并存的 reward hacking。为把“安全措辞”转化为“安全决策”，项目构建了一个公开咨询表达种子驱动的半合成问诊前 Agent 环境，以隐藏事实、必要追问、反事实病例和证据 ID 验证完整轨迹。实验首先比较等权与错误驱动的 Agent-SFT；随后只在 Oracle@4 与 pass@1 暴露选择问题时采用 DPO；最后以等有效 episode 预算比较直接 GRPO 与 DPO 热启动 GRPO。训练 Reward 来自环境状态和工具日志，最终评测则使用独立的非对称分诊成本、安全指标与 Bad Case 归因。

项目贡献不是“做出可替代医生的分诊模型”，而是：

> 在部分可观测、错误代价不对称的受控环境中，验证小模型如何学习必要追问、停止和行动升级，并分析数据混合、偏好热启动与在线探索之间的关系。

## 11. 参考

- [MedicalGPT](https://github.com/shibing624/MedicalGPT)
- [Toyhom/Chinese-medical-dialogue-data](https://github.com/Toyhom/Chinese-medical-dialogue-data)
- [shibing624/medical](https://huggingface.co/datasets/shibing624/medical)
- [DISC-MedLLM / DISC-Med-SFT](https://github.com/FudanDISC/DISC-MedLLM)
- [DoctorAgent-RL](https://github.com/JarvisUSTC/DoctorAgent-RL)
- [MIMIC-IV-Ext CDS](https://physionet.org/content/mimic-iv-ext-cds/1.0.2/)
- [Few-Shot LLMs for Actionable Triage](https://arxiv.org/abs/2605.15680)
- [PatientAgentBench](https://arxiv.org/abs/2607.25485)
- [TRL GRPO Agent Training](https://github.com/huggingface/trl/blob/main/docs/source/grpo_trainer.md#agent-training)

## 12. 免责声明

本方案中的数据、环境、标签、模型和输出仅用于人工智能研究与工程实验，不构成医疗建议，不替代医生诊疗，也不得直接用于真实患者处置。

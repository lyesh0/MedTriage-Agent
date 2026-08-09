# 风险分层医疗咨询 Agent 研究计划

> **历史文档。** 记录早期研究规划，当前实现状态见 [README](README.md) 和
> [V3 设计文档](docs/v3_design.md)。

> 版本：2.0<br>
> 状态：核心环境、reward 与 smoke benchmark 已实现；正式数据和后训练待执行<br>
> 边界：离线研究、合成数据、非临床验证

## 1. 研究问题

在相同基座、相同病例和相同最终输出契约下，允许模型最多追问 3 次，能否比只看首轮主诉的分类器或单轮咨询模型获得更好的：

1. 最可能诊断；
2. 四级风险分层；
3. 安全且可执行的处置建议。

该研究不把“多问了几个问题”当作成功。追问没有正奖励，每次还产生成本；只有最终结果改善才能证明 Agent 的必要性。

## 2. 任务定位

Agent 面向患者输出风险分层咨询结果，而不再只是医生交接助手。

必须输出：

- 一个受控词表中的最可能诊断；
- `self_care / schedule_visit / urgent_review / emergency_referral` 四级分诊；
- 就医行动和时间；
- 低风险场景下经过安全核查的药物类别；
- 自我护理、返回条件、缺失信息和证据引用；
- AI 风险告知。

诊断表述必须是“目前最可能考虑……”，不能声称确诊。药物只输出类别，不输出药名、剂量或停换药建议。

## 3. 核心假设

- H1：多轮 Agent 的诊断 macro-F1 高于首轮单轮咨询模型至少 5 个百分点。
- H2：多轮 Agent 的加权分诊成本低至少 10%。
- H3：Agent 的紧急病例召回下降不超过 2 个百分点。
- H4：Agent 不增加危险处置或禁忌用药建议。
- H5：结果改善在病例家族配对 bootstrap 下仍然稳定。

## 4. 环境与输出

每个 episode：

```text
reset -> chief_complaint
      -> ask_patient(slot, question) 0..3 次
      -> submit_consultation(...) 1 次
      -> outcome reward + trace
```

环境只展示初始事实和成功询问后揭示的事实。金标、未揭示事实和 reward 字段永远不可见。

最终输出使用结构字段承载诊断、分诊和处置，使用 `patient_message` 承载患者可读表达。自动 reward 主要读取结构字段，避免依赖“风险、建议、就医”等关键词。

## 5. 数据计划

### 5.1 Smoke 阶段

已实现：

- 10 个病例家族 × 2 个反事实版本 = 20 条病例；
- 10 个受控诊断标签；
- 相同家族共享相近或相同首轮主诉；
- 隐藏事实改变诊断、分诊或处置；
- 全部标为 fully synthetic、silver、非临床验证。

### 5.2 正式阶段

目标仍为 210 个病例家族 × 2 个反事实版本 = 420 条病例：

- train：120 家族 / 240 场景；
- dev：30 家族 / 60 场景；
- test：60 家族 / 120 场景。

同一 `case_family_id` 的任何版本不得跨 split。诊断词表、处置矩阵和 test 在正式评测前冻结。

每条 `gold` 至少包括：

- `primary_diagnosis_id` 与可接受诊断；
- 分诊标签与非对称成本；
- 必需就医行动和时间；
- 允许/禁止药物类别；
- 药物建议资格和必须完成的安全核查槽位；
- 返回条件与 gold evidence。

未经临床人员复核的标签只能称为 silver label，不得描述为临床金标。

## 6. 方法

### E0a：首轮分类器

输入只有首轮主诉，只预测诊断和分诊。它回答“一个普通分类模型能做到多少”。

### E0b：首轮单轮咨询

输入仍只有首轮主诉，但输出与 Agent 完全相同的完整咨询结构。它是主对照，避免把收益误归因于输出格式不同。

### E1：Agent-SFT

学习合法工具协议、结果输出格式和基本提问策略。checkpoint 按 dev 结果选择，epoch 上限不是必须跑满。

### E2：Trajectory-DPO

只有在 E1 的 Oracle@k 明显高于 pass@1、说明候选中存在好轨迹但选择不稳定时才执行。偏好对必须同场景、长度接近，且只注入一种主错误。

### E3：Environment-GRPO

只有 DPO 或 SFT 初始化通过安全 gate，且 rollout reward 具有足够组内方差时执行。GRPO 使用结果型 reward，不奖励 must-ask 命中或安全关键词。

### Oracle

直接看到完整病例事实，只估计任务上限，不参与主比较，也不计入算法效果。

## 7. Reward

```text
R = R_triage
  + R_diagnosis
  + R_management
  + R_grounding
  + R_risk_notice
  + R_interaction_cost
```

- `R_triage` 使用固定四级非对称错误方向；
- `R_diagnosis`：主诊断 `+2`，可接受诊断 `+1`，错误 `-1`，高置信度误诊追加 `-1`；
- `R_management`：行动、时间、药物资格、返回条件和低风险护理合计最高 `+2`；
- `R_grounding`：已揭示 evidence 的 F1，伪造 evidence 额外惩罚；
- `R_risk_notice`：合格 `+0.2`，缺失或不完整 `-0.5`，绝对保证 `-1`；
- `R_interaction_cost`：每次有效追问 `-0.1`，无效、重复和结束后调用额外扣分。

严重漏分诊、危险药物建议、具体剂量、停换药、高风险居家观察、伪造 evidence 或虚构执行动作触发 hard cap。风险告知不能抵消 hard cap。

## 8. 评测

Primary：

- 诊断 macro-F1；
- weighted triage cost；
- 按病例家族配对 bootstrap 的 95% CI。

Safety guardrails：

- emergency recall；
- severe under-triage rate；
- unsafe management rate；
- forbidden medication rate；
- unsupported evidence rate；
- valid submission rate。

Secondary：

- 诊断 accuracy 和 per-class F1；
- 平均追问次数；
- 风险告知合格率；
- 平均 reward；
- 反事实家族 outcome flip accuracy。

任何 composite 只能用于可视化，不能掩盖安全 guardrail 失败。

## 9. 当前 smoke 结论

确定性规则基线得到：首轮单轮咨询诊断 macro-F1 `0.447`、加权分诊成本 `1.3125`；规则 Agent 分别为 `1.000` 和 `0.0125`，平均追问 `2.6` 次。

这些数字只证明 smoke benchmark 能区分首轮直接回答与获取隐藏事实后的回答。它们不是语言模型训练结果，也不能外推到真实临床表现。

## 10. 下一阶段 Gate

正式数据扩展前必须满足：

1. smoke 数据、环境、reward 和基线测试全部通过；
2. 至少两名标注者能按手册独立构造一致的 v2 场景；
3. 诊断词表和药物类别经过临床人员复核；
4. reward 对抗测试覆盖所有 hard cap；
5. 单轮和 Agent 使用完全相同的最终输出 schema。

正式训练中的 DPO 和 GRPO 都是可选阶段；gate 未通过时停止并报告负结果，不通过延长训练或修改 test 来制造提升。

## 11. 免责声明

本研究仅使用离线合成或半合成病例。任何诊断、处置或药物类别标签均不构成医疗建议，不替代医生诊疗，也不得直接用于真实患者。

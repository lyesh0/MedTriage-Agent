# MedTriage Hidden-Slot SFT 数据说明

## 1. 数据目标

这套数据用于训练医疗咨询 Agent 主动询问隐藏信息，而不是直接根据完整病情描述完成诊断。

构造原则是：

1. 初始消息只保留一个简短主症状，例如“医生，我胸口不舒服，想咨询一下”。
2. 原始病例中的年龄、病程、程度、诱因、伴随症状和既往史等信息映射到15个受控 slot，并从初始消息中删除。
3. 这些事实标记为 `hidden`，只有 Agent 输出合法 `ASK(slot)` 后，患者环境才返回相应答案。
4. Agent完成1–3次有效追问后输出完整 `SUBMIT`。

这套设计训练的是：

> 根据当前对话状态选择下一项值得询问的信息，并在获得足够证据后完成诊断和安全分诊。

## 2. 数据规模与文件关系

当前版本由450个病例构成：

| 划分 | 病例数 | 状态级SFT样本数 |
|---|---:|---:|
| train | 380 | 1,440 |
| dev | 70 | 266 |
| 合计 | 450 | 1,706 |

450个病例展开为1,706条训练样本，是因为每次 `ASK` 和最终 `SUBMIT` 都会形成一个独立的决策状态。

```text
by_family_v2 原始长病例
        ↓ 隐藏slot并生成专家轨迹
450条完整Agent病例
        ↓ 按每个决策状态展开
1,706条状态级SFT数据
        ↓ 按病例划分
380病例 / 1,440 states → train.jsonl
70病例  /   266 states → dev.jsonl
```

直接用于训练的文件是：

- `data/agent_v4/derived/sft_smoke/train.jsonl`
- `data/agent_v4/derived/sft_smoke/dev.jsonl`
- `data/agent_v4/derived/sft_smoke/summary.json`

完整病例、生成记录、医学审查结果和 quarantine 属于构建与审计数据，不直接参与 SFT loss。

## 3. 一条完整病例的结构

下面以急性支气管炎为例说明完整病例的逻辑。

### 3.1 初始可见信息

```json
{
  "initial_message": "医生，我胸口不舒服，想咨询一下。",
  "patient_profile": {
    "age_group": "geriatric"
  }
}
```

这是 Policy 初始能够看到的内容。初始文本不包含具体年龄、病程、痰液性状和既往史。

### 3.2 隐藏事实

```json
{
  "duration": {
    "status": "hidden",
    "canonical_value": "咳嗽咳痰约2天，症状逐渐加重",
    "answer_variants": [
      "咳嗽咳痰大概有两天了，而且越来越重。",
      "从昨天开始咳嗽有痰，今天更厉害了。",
      "前天开始不舒服，今天痰更多了。"
    ]
  }
}
```

字段含义：

- `status=hidden`：该slot在初始状态下不可见。
- `canonical_value`：评估器使用的标准医学事实，不进入Policy prompt。
- `answer_variants`：患者模拟器可返回的三种语义等价表达。

三种回答只能改变语言表达，不能改变医学事实。

### 3.3 可追问slot

```json
{
  "max_questions": 3,
  "queryable_slots": [
    "age_detail",
    "duration",
    "associated_symptoms",
    "relevant_history"
  ]
}
```

病例可以包含超过3个hidden slots，但Agent最多询问3次。专家轨迹从中选择当前最有诊断或安全价值的slot，不要求把所有slot问完。

### 3.4 专家轨迹

```text
初始：医生，我胸口不舒服，想咨询一下
→ ASK duration
→ ASK associated_symptoms
→ ASK relevant_history
→ SUBMIT acute_bronchitis
```

对应的简化JSON如下：

```json
[
  {
    "action": "ASK",
    "slot": "duration",
    "question": "这些不舒服大概是从什么时候开始的？",
    "answer": "咳嗽咳痰大概有两天了，而且越来越重。"
  },
  {
    "action": "ASK",
    "slot": "associated_symptoms",
    "question": "痰是什么颜色和性状？有没有发热？",
    "answer": "痰是灰白色的，很难咳出来，没有发热。"
  },
  {
    "action": "ASK",
    "slot": "relevant_history",
    "question": "以前有慢性支气管炎或其他肺部疾病吗？",
    "answer": "我有老慢支的底子。"
  },
  {
    "action": "SUBMIT",
    "diagnosis_id": "acute_bronchitis",
    "triage_label": "schedule_visit"
  }
]
```

## 4. 状态级SFT数据

完整轨迹不会作为一条长对话直接训练，而是展开为多个“当前状态 → 正确下一步”。

上述三轮病例会生成4条SFT样本：

| state_id | 当前已知信息 | assistant训练目标 |
|---|---|---|
| `ask:0` | 只有初始主诉 | `ASK duration` |
| `ask:1` | 已获得duration | `ASK associated_symptoms` |
| `ask:2` | 已获得前两项信息 | `ASK relevant_history` |
| `submit` | 已获得三项关键证据 | 完整`SUBMIT` |

每行训练数据的核心结构是：

```json
{
  "messages": [
    {"role": "system", "content": "Agent输出合同和安全规则"},
    {"role": "user", "content": "当前主诉、问答历史、可询问slot和剩余次数"},
    {"role": "assistant", "content": "正确的ASK或SUBMIT JSON"}
  ],
  "scenario_id": "hidden_acute_bronchitis_...",
  "state_id": "ask:0",
  "sample_weight": 0.25
}
```

训练时真正参与模型输入和监督的是 `messages` 与 `sample_weight`：

- system和user部分是输入上下文。
- assistant部分是目标输出。
- `scenario_id`和`state_id`用于审计和追踪，不直接计算loss。
- hidden `canonical_value`、gold和source信息不会进入Policy prompt。

## 5. 为什么需要 `sample_weight`

三次ASK加一次SUBMIT会产生4条状态，所以每条权重为：

```json
"sample_weight": 0.25
```

同一病例的状态权重合计为：

```text
0.25 + 0.25 + 0.25 + 0.25 = 1
```

如果病例只有两次ASK和一次SUBMIT，则每条权重约为 `1/3`，三条合计仍为1。

这样可以避免三轮病例因为展开状态更多，就比一轮病例获得更多训练权重。

## 6. SFT loss

训练只计算assistant输出token的next-token交叉熵。system、user和padding位置的label设置为 `-100`，不会参与loss。

对一条assistant输出：

```text
L_turn = mean_t[-log p(y_t | x, y_<t)]
```

batch内按照 `sample_weight` 加权：

```text
L_batch = sum_i(weight_i × L_i) / sum_i(weight_i)
```

训练器使用LoRA，只更新注意力和MLP adapter参数，基础模型参数保持冻结。

## 7. 训练命令

当前数据可用于验证训练、保存和推理流程的SFT smoke test：

```bash
python tools/triage_agent/train_sft.py \
  --train-data data/agent_v4/derived/sft_smoke/train.jsonl \
  --test-data data/agent_v4/derived/sft_smoke/dev.jsonl \
  --output-dir outputs/models/sft_smoke
```

默认配置使用LoRA训练。正式实验应显式固定backbone、随机种子、训练轮数、学习率和有效batch size。

## 8. 数据质量状态

当前450条数据满足：

- 覆盖35个诊断和9个医学family。
- 450个病例ID和来源内容hash唯一。
- 初始Policy prompt不存在hidden canonical answer精确泄漏。
- 所有专家轨迹均可在环境中回放并合法SUBMIT。
- ASK不重复、不越界，最多3次。
- ASK规范化精确重复率为7.1%，低于10%目标。
- 每个episode的状态权重合计为1。
- 独立隐藏gold医学审查对450条病例的首选诊断均与gold一致。

## 9. 当前限制

该目录当前明确标记为 `sft_smoke`，还不是最终论文训练集：

1. 35×15的最终目标为525条，目前仍需从Huatuo补充75条可追溯来源病例。
2. 118条病例存在自动审查器与原gold之间的分诊等级分歧，需要使用冻结的确定性分诊规则裁决。
3. 当前simple gold尚未补全GRPO所需的最低安全证据、用药政策和DecisionGain evaluator字段。
4. 初始主诉刻意保持简短，因此初始文本的语言重复率高于ASK问句；其目标是避免泄漏hidden slot，而不是模拟完整真实问诊分布。

因此：

- 可以使用当前数据进行SFT训练流程smoke test。
- 不应将当前结果作为正式论文主实验结果。
- 正式SFT、DPO和GRPO实验应在525条数据、分诊规则和evaluator gold全部冻结后开始。

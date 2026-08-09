# 一条数据从产生到训练的全流程

这份文档用最简单的话说明：在这个项目里，一条医疗咨询数据是怎么产生、怎么被检查、怎么被 Agent 使用，最后怎么进入训练流程的。

## 一句话版本

一条数据先来自人工 smoke 模板、规则生成，或开源数据种子；然后被清洗成安全的合成病例；再通过 schema 和安全校验；之后放进问诊环境里让 Agent 追问和提交答案；最后用 reward 打分，作为 GRPO dry-run 或未来真实训练的输入。

## 1. 数据最开始从哪里来

项目目前有三种数据来源。

第一种是手写 smoke 数据。

脚本是：

```bash
python tools/triage_agent/build_smoke_data.py
```

它会生成 `data/triage_agent/smoke.jsonl`。这些是人工写好的 20 条小测试病例，用来验证整个流程能不能跑通。

第二种是 v3 主动问诊数据。

代码在 `triage_agent/decision_families.py`。它从 `triage_agent/generation_rules.py` 里的 family rules 自动生成病例，不需要 LLM、不需要网络、不花钱。

第三种是 Huatuo26M-Lite 开源种子扩展数据。

流程是先把原始开源问答放在 `data/raw/`，再用本地脚本筛选。注意：`data/raw/` 被 `.gitignore` 排除了，里面的原始数据不能提交。

## 2. 原始数据先被清洗

如果用 Huatuo26M-Lite，先跑：

```bash
python tools/triage_agent/prepare_huatuo26m_lite.py \
  --input data/raw/huatuo26m_lite/format_data.jsonl \
  --output data/raw/huatuo26m_lite/filtered_seed_records.jsonl \
  --report data/raw/huatuo26m_lite/prepare_manifest.json \
  --verify-sha256
```

这一步做的事很简单：

- 去掉低质量问题；
- 去掉疑似个人信息；
- 去掉广告、医院推荐、美容、纯问药物剂量的问题；
- 去掉重复问题；
- 只留下能映射到当前诊断词表的种子。

清洗后的文件仍然包含原始问答，所以只能放在 `data/raw/`，不能上传。

## 3. 种子被变成合成病例

如果要用开源种子生成银标病例，跑：

```bash
python tools/triage_agent/construct_silver_data.py \
  --seed-input data/raw/huatuo26m_lite/filtered_seed_records.jsonl \
  --source-manifest data/raw/huatuo26m_lite/LICENSE_MANIFEST.yaml \
  --output-dir outputs/triage_agent/v3_silver \
  --max-families 30 \
  --save-seed-cards
```

这一步不是让 LLM 自由诊断。

项目的规则代码先决定：

- 诊断 ID；
- 分诊等级；
- 是否需要急诊；
- 允许或禁止的药物类别；
- evidence；
- return precautions；
- AI 风险告知。

DeepSeek 只负责把已经确定好的事实改写成更自然的中文患者表达。它不能决定诊断、分诊、用药或处置。

本地规则还会生成 v3 的 `decision.table`。表里的条件使用规则定义的 canonical 值，不使用 DeepSeek 改写文本，因此同一个事实换一种中文说法也不会改变 DecisionGain 的计算。

如果模型输出里出现诊断泄漏、具体药名、剂量、个人信息、英文、字段不对等问题，这条数据会进入 `quarantine.jsonl`，不会作为正常病例使用。

## 4. 一条病例长什么样

每条病例本质上是一行 JSON。

它至少包含这些东西：

- `chief_complaint`：患者一开始说的话；
- `hidden_facts`：隐藏事实，Agent 只有追问后才能看到；
- `allowed_slots`：允许追问哪些槽位；
- `gold`：正确答案，包括诊断、分诊、处置和证据；
- `review`：审核状态；
- v3 数据还会有 `decision`：只给评测器看的决策表。

重要点：`gold` 和 `decision` 不会给模型看。它们只用于离线评分。

## 5. 数据生成后必须校验

普通 smoke 数据校验：

```bash
python tools/triage_agent/validate_scenarios.py \
  --file data/triage_agent/smoke.jsonl --strict
```

生成数据校验：

```bash
python tools/triage_agent/validate_scenarios.py \
  --data_dir outputs/triage_agent/v3_silver \
  --strict --profile generated
```

校验会检查：

- JSON 结构对不对；
- family 和反事实配对对不对；
- evidence 是否真的存在；
- 高风险病例有没有错误给药；
- 有没有疑似个人信息；
- 分诊、诊断、处置是否符合项目规则。

不通过校验的数据不能进入训练或评测。

生成目录中的文件用途是：

- `train.jsonl`：待审核银标，可用于研究训练；
- `dev.jsonl`：待审核银标，可用于调试和 reward gate；
- `test_candidates.jsonl`：等待临床人员审核的测试候选；
- `test.jsonl`：只放 A/B 两条都审核通过的完整 family；
- `quarantine.jsonl`：生成或安全校验失败的记录。

程序不能自动完成临床审核。临床人员检查诊断、分诊、处置和用药边界后，需要把一对病例都标记为 `clinically_reviewed_approved`，并填写 reviewer role、日期和审核备注。然后运行：

```bash
python tools/triage_agent/promote_reviewed_test.py \
  --data-dir outputs/triage_agent/v3_silver
```

脚本只整理已经审核通过的数据，不会自动批准任何病例。

## 6. 数据进入问诊环境

问诊环境是 `triage_agent/environment.py` 里的 `ConsultationEnv`。

它会做三件事：

1. 只把初始主诉和初始事实给 Agent；
2. Agent 最多可以调用 3 次 `ask_patient`；
3. Agent 最后必须调用 `submit_consultation` 提交答案。

Agent 看不到隐藏事实，除非它问到了对应 slot。

例如，胸痛病例里真正危险的事实可能藏在 `associated_symptoms` 里。Agent 如果问了，环境才会回答“伴大汗和气短”。如果不问，它就不知道。

## 7. Agent 产生一条训练轨迹

轨迹生成代码在 `triage_agent/rollout.py`。

每一步 Agent 只能输出两种 JSON 动作之一：

```json
{"action": "ASK", "slot": "associated_symptoms", "question": "还伴有哪些症状？"}
```

或：

```json
{"action": "SUBMIT", "report": {"triage_label": "self_care"}}
```

完整轨迹就是：

1. 看到主诉；
2. 选择是否追问；
3. 得到环境回答；
4. 再追问或提交；
5. 环境记录所有动作、问题、回答和最终提交。

## 8. Reward 给这条轨迹打分

基础评分在 `triage_agent/reward.py`。

v3 主动问诊的 shaped reward 在 `triage_agent/active_reward.py`。

评分大概看这些事：

- 诊断是否正确；
- 分诊是否安全；
- 处置是否合理；
- evidence 是否真实；
- 有没有 AI 风险告知；
- 有没有乱问、重复问、超预算问；
- 追问是否真的带来了决策信息。

追问本身没有正奖励。只有追问让最终诊断、分诊或处置变好，才算有价值。

安全错误会触发 hard cap。也就是说，不能靠写免责声明来抵消危险处置。

## 9. 训练前先跑 gate

正式训练前，要先检查 reward 会不会鼓励错误行为。

命令是：

```bash
python tools/triage_agent/run_reward_hacking_audit.py \
  --output outputs/triage_agent/metrics/reward_hacking_audit.json
```

这个 gate 的核心要求是：OracleMinimal 应该用最少必要追问拿到最高分。如果乱问、不问、瞎交答案反而更高，说明 reward 或数据有问题，不能开训练。

## 10. 数据进入 GRPO 流程

训练入口是：

```bash
python tools/triage_agent/train_grpo.py --dry-run
```

dry-run 会用 stub policy 跑完整链路：

1. 默认读取 `outputs/triage_agent/v3_silver/dev.jsonl`，不存在时回退到内置 v3 scenarios；
2. 对每个病例采样多条轨迹；
3. 每条轨迹进环境交互；
4. reward 打分；
5. 计算 group-relative advantage；
6. 检查 reward 方差是否足够训练。

真实 GPU 训练入口也是 `tools/triage_agent/train_grpo.py`，默认模型是 `Qwen/Qwen3-4B-Instruct`。

但当前代码里，真实反向更新部分还没有完成。`train()` 里到策略梯度更新处会抛出 `NotImplementedError`。所以现在能可靠运行的是数据、环境、reward、评测和 GRPO dry-run 骨架，不是完整训练完成的模型。

## 11. 全流程图

```text
原始来源
  |
  |-- 手写 smoke 模板
  |-- v3 family rules
  |-- Huatuo26M-Lite 开源种子
  |
清洗和过滤
  |
规则生成合成病例
  |
LLM 只做中文表达改写（可选）
  |
schema / safety / family 校验
  |
ConsultationEnv 问诊环境
  |
Agent 追问或提交
  |
rollout 记录完整轨迹
  |
reward / active_reward 打分
  |
reward-hacking gate
  |
GRPO dry-run
  |
未来补齐 GPU 反向更新后进入真实训练
```

## 12. 最短理解

这个项目不是直接拿真实病历训练模型。

它先做安全的合成病例，再让 Agent 在隐藏事实环境里练习“该问什么、什么时候停、最后怎么安全提交”。每条数据的价值不只是一个标签，而是能测试 Agent 是否通过少量追问发现关键事实，并给出安全的诊断、分诊和处置建议。

## 13. 关于 GitHub

这份文档只是本地新增文件，路径是 `tutorial/data_lifecycle.md`。

我没有运行 `git add`、`git commit` 或 `git push`，也没有把它上传到 GitHub。

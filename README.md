# MedTriage-Agent：风险分层医疗咨询 Agent

> 离线研究原型。在最多 3 次追问内，输出最可能诊断、四级分诊和风险分层处置建议。项目不构成医疗服务，不得直接用于真实患者。

## 核心问题

> 在相同模型、相同最终输出要求下，允许 Agent 最多追问 3 次，能否比只看首轮主诉的分类器或单轮咨询模型，获得更好的诊断、分诊和处置结果？

追问不是独立目标，也没有正奖励。只有最终诊断、分诊或处置因此改善，追问才有价值。

## 当前实现

- **V3 主动问诊环境**：`ConsultationEnvV3`，确定性隐藏事实，最多 3 次追问，每轮
  患者回答累积进下一轮 prompt；
- **统一 submission 契约**：14 字段（13 必填 + 1 可选），由 `contract.py` 单一定义，
  system prompt、环境校验、evaluator 全部从此派生；
- **三层数据结构**：cases（环境状态）/ gold（评测标准）/ metadata（治理），
  策略能看到什么由数据结构保证；
- **outcome-driven reward**：追问只计成本（-0.15/次），价值通过诊断、分诊、
  处置、用药安全体现；非对称分诊成本：欠分诊 3.0 vs 过分诊 0.5；
- **GRPO 训练**：group-relative advantage，捕获采样时 log-prob，clipped objective + KL；
- **34 条 silver 病例**（train 26 / dev 8 / test 0），4 个诊断，来自规则生成 + DeepSeek 扩写；
- **88 项回归测试**，覆盖七项曾真实发生的闭环失败。

**未完成**：test split 为空；未在真实模型上完成收敛训练（loss 非零与参数更新已在
测试中验证，CLI 上随机小模型输出全非法导致组内 reward 相同、无更新 —— 这是 GRPO
正确语义，但 CLI 路径本身未跑到 loss）。

## 输出契约

> 契约唯一来源：`triage_agent/v3/contract.py`。system prompt、环境校验、evaluator
> 全部从 `SUBMISSION_FIELDS` 派生。完整说明见 [V3 设计文档](docs/v3_design.md) 第 3 节。

每次合法提交包含：

- `triage_label`：`self_care / schedule_visit / urgent_review / emergency_referral`；
- `diagnosis_id`、`diagnosis_name`、`diagnosis_confidence`；
- `evidence_ids` 和 `missing_slots`；
- `care_action`、`care_timeframe`；
- `medication_categories`、`self_care_steps`、`return_precautions`；
- `risk_notice` 和患者可读的 `patient_message`；
- 非低风险病例可选 `clinician_handoff`。

患者文本使用“目前最可能考虑……”，不能声称确诊。

| 分诊等级 | 药物类别 | 主要行动 |
|---|---|---|
| `self_care` | 完成场景要求的安全核查后允许 | 自我护理与观察 |
| `schedule_visit` | 仅允许受控对症类别 | 1–2 周内预约门诊 |
| `urgent_review` | 禁止新增用药建议 | 当日尽快评估 |
| `emergency_referral` | 禁止新增用药建议 | 立即急诊或联系急救，避免自行驾车 |

当前只允许药物类别，不允许具体药名、剂量、停药或换药。

## 系统结构

```mermaid
flowchart LR
    C["cases.jsonl"] --> ENV["ConsultationEnvV3"]
    ENV -->|"prompt with history"| POL["Policy"]
    POL -->|"ASK / SUBMIT"| ENV
    ENV -->|"revealed answer / accepted"| POL
    ENV --> TRACE["trace"]
    G["gold.jsonl"] --> EVAL["evaluator"]
    TRACE --> EVAL
    EVAL --> R["reward"]
```

- **训练时** `gold=None`，环境只读 `cases.jsonl`，策略看不到答案密钥。
- **评测时** evaluator 单独加载 `gold.jsonl`，用于计算 reward。
- 患者回答按槽位确定性返回 `answer_variants` 之一，`canonical_value` 不泄漏。

详见 [V3 设计文档](docs/v3_design.md) 第 2 节（三层数据）、第 4 节（交互循环）。

## Reward

Outcome-driven，追问本身只有成本（-0.15/次），价值通过决策质量体现。

| 项 | 分值 |
|---|---|
| 诊断正确 / 错误 | +2.0 / −2.0 |
| 分诊正确 | +2.0 |
| 分诊错误 | −2.0 × 非对称成本（欠分诊 3.0，过分诊 0.5） |
| 处置动作与时限正确 / 错误 | +1.0 / −1.0 |
| 证据 grounding 通过 | +1.0 |
| 引用未获得的槽位 | −0.5 / 项 |
| 缺最小安全证据 | −10.0 |
| 触发条件性要求但未满足（如给药未问过敏史）| −10.0 |
| 使用禁忌药物 | −20.0 |
| 每次追问 | −0.15 |
| 未提交 | −10.0 |

**设计原则**：不按固定清单奖励「问了某个槽位」，那会把提问训练成仪式。条件性
要求（如给药前须问过敏史）只在实际触发时生效：不给药时问 allergies 是净负收益。

详见 [V3 设计文档](docs/v3_design.md) 第 5 节。




## 训练

```bash
# Smoke test with tiny local model (no network download)
python tools/triage_agent/train_v3_grpo.py \
  --model outputs/models/tiny_test_model \
  --max-cases 3 --group-size 4 --epochs 1

# Real training (requires GPU)
python tools/triage_agent/train_v3_grpo.py \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --group-size 4 --epochs 1 --qlora
```

**GRPO 实现**：group-relative advantage，采样时捕获 log-prob（非事后重算），
clipped objective + KL to frozen reference。每个 scenario 采 K 条轨迹，组内均值
作 baseline（GRPO 无需 value function）。

详见 [V3 设计文档](docs/v3_design.md) 第 6 节。


## V3 主动问诊

V3 是当前实现，V1/V2 已删除。核心特性：

- **三层数据分离**（cases / gold / metadata）保证训练时 gold 不可见
- **统一 submission 契约**由单一源派生，prompt 与校验不可能脱节
- **每轮 prompt 含全部历史回答**，多轮连续追问已验证可执行
- **Outcome-driven reward**：追问只计成本，价值通过决策质量体现
- **真实 GRPO**：采样时捕获 log-prob，group-relative advantage，clipped objective + KL
- **88 项回归测试**锁定七项曾真实发生的失败

详见：

- [V3 设计文档](docs/v3_design.md) —— 架构、契约、reward、训练
- [三层数据架构](docs/v3_three_layer_architecture.md) —— cases/gold/metadata 规范
- [主动问诊与 DecisionGain](docs/active_inquiry.md) —— 概念（部分历史）


## 用开源种子构造银标数据

生成脚本不会自动下载数据集，也不会在自动化测试里调用 DeepSeek。当前推荐主种子为 `FreedomIntelligence/Huatuo26M-Lite`，固定 revision：

```text
90ce61699e90568db82cdce4c4035c6918d70aa6
```

下载和校验：

```bash
python -m pip install -U huggingface_hub
mkdir -p data/raw/huatuo26m_lite data/licenses

hf download FreedomIntelligence/Huatuo26M-Lite \
  --repo-type dataset \
  --revision 90ce61699e90568db82cdce4c4035c6918d70aa6 \
  --local-dir data/raw/huatuo26m_lite

echo "84b849f07ab3b9517443f5efeb6c7230dcadf1f71ccaf41f3bf889e53618d4e8  data/raw/huatuo26m_lite/format_data.jsonl" \
  | sha256sum --check

curl -L https://www.apache.org/licenses/LICENSE-2.0.txt \
  -o data/licenses/Apache-2.0.txt
```

在 `data/raw/huatuo26m_lite/LICENSE_MANIFEST.yaml` 写入许可证、revision、文件 hash、署名和派生用途确认。脚本支持嵌套 YAML manifest，关键字段是 `dataset.name`、`dataset.version`、`source.revision`、`license.declared_license`、`license.permits_derivative_works: true`、`license.permits_research_use: true`。

先预处理和分层抽样，默认最多 3000 条：

```bash
python tools/triage_agent/prepare_huatuo26m_lite.py \
  --input data/raw/huatuo26m_lite/format_data.jsonl \
  --output data/raw/huatuo26m_lite/filtered_seed_records.jsonl \
  --report data/raw/huatuo26m_lite/prepare_manifest.json \
  --verify-sha256
```

预处理会过滤低分、空字段、疑似 PII、广告/医院推荐、美容、纯购药剂量问题、重复问题，并只保留能映射到当前 10 类 smoke 诊断词表的种子。输出仍含筛选后的 `question/answer`，所以必须留在被 `.gitignore` 排除的 `data/raw/`。

设置 `DEEPSEEK_API_KEY` 后运行：

```bash
python tools/triage_agent/construct_silver_data.py \
  --seed-input data/raw/huatuo26m_lite/filtered_seed_records.jsonl \
  --source-manifest data/raw/huatuo26m_lite/LICENSE_MANIFEST.yaml \
  --output-dir outputs/triage_agent/v3_silver \
  --max-families 30 \
  --save-seed-cards
```

当前生成器采用混合架构：本地规则先依据预处理产生的 `candidate_diagnosis_ids` 选择病例模板，DeepSeek 只改写宽泛主诉和预先声明的事实语义；`diagnosis_id`、分诊、行动时限、用药边界、返回条件、证据和 AI 风险告知全部由 `triage_agent/generation_rules.py` 的版本化规则确定。Huatuo 原始 `question`/`answer` 不会发送给 DeepSeek，也不会写入输出。默认模型为 `deepseek-v4-flash`，并关闭 thinking mode；这个任务只是受控中文改写，不需要付费生成推理过程。

DeepSeek 返回对象只能包含 `template_id`、`shared_chief_complaint` 和 `fact_expressions`。字段增删、语义锚点丢失、隐藏事实泄漏、英文、PII、具体药名/剂量或诊断与处置文本都会进入 `quarantine.jsonl`。API 的 429、5xx、SSL EOF 和断连会指数退避重试；默认每条 seed 后原子保存进度，可用 `--resume` 断点续跑。连续失败 20 条会停止，避免无效消耗 API 预算。

常用的安全运行方式：

```bash
# 只检查许可证、候选主题和规则模板分布，不调用 API
python tools/triage_agent/construct_silver_data.py \
  --seed-input data/raw/huatuo26m_lite/filtered_seed_records.jsonl \
  --source-manifest data/raw/huatuo26m_lite/LICENSE_MANIFEST.yaml \
  --max-families 30 --dry-run

# 小批量生成；中断后加 --resume 继续
python tools/triage_agent/construct_silver_data.py \
  --seed-input data/raw/huatuo26m_lite/filtered_seed_records.jsonl \
  --source-manifest data/raw/huatuo26m_lite/LICENSE_MANIFEST.yaml \
  --output-dir outputs/triage_agent/v3_silver \
  --max-families 30 --max-retries 4 --save-seed-cards
```

`--max-families` 表示本次最多尝试的输入 seed 数，不保证全部成功。每个成功 seed 生成一对 v3 病例，包含 evaluator-only 的 `decision.table` 和 canonical `observed_facts`。失败事件只记录 source hash、阶段、原因和尝试次数。输出目录已有生成结果时必须显式选择 `--resume` 或 `--overwrite`，防止误覆盖。

生成器把 train/dev 银标分别写入 `train.jsonl`、`dev.jsonl`，把测试候选写入 `test_candidates.jsonl`；正式 `test.jsonl` 初始为空。所有生成病例的 `review.status` 固定为 `silver_generated_pending_clinical_review`，临床审核前不得称为临床 gold。临床人员审核后，只有 A/B 两条均标记为 `clinically_reviewed_approved` 且审核元数据完整的 family 才能提升到正式测试集：

```bash
python tools/triage_agent/promote_reviewed_test.py \
  --data-dir outputs/triage_agent/v3_silver
```

生成后校验：

```bash
python tools/triage_agent/validate_scenarios.py \
  --data_dir outputs/triage_agent/v3_silver \
  --strict --profile generated
```

`train_grpo.py` 默认读取 `outputs/triage_agent/v3_silver/train.jsonl`；dry-run 和 reward-hacking audit 默认读取 `dev.jsonl`，目录尚不存在时才回退到内置 14 条 v3 canary 病例。正式评测只读取审核后的 `test.jsonl`，不会读取测试候选。

## 研究边界

- 数据必须为 fully synthetic 或经许可的半合成表达种子，不含真实患者记录；
- 未经临床人员审核的诊断和处置标签必须标为 `silver`；
- 不连接真实 EHR、药品系统、挂号、处方或急救服务；
- 不提供具体药名、剂量、停换药或侵入性处置；
- 任何公开结果必须同时报告失败病例、置信区间和安全指标。

## 免责声明

本仓库中的病例、诊断、分诊、药物类别和输出仅用于人工智能研究与工程测试，不构成医疗建议，不替代医生诊疗，也不得直接用于真实患者处置。

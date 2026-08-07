# MedTriage-Agent：风险分层医疗咨询 Agent

> 离线研究原型。在最多 3 次追问内，输出最可能诊断、四级分诊和风险分层处置建议。项目不构成医疗服务，不得直接用于真实患者。

## 核心问题

> 在相同模型、相同最终输出要求下，允许 Agent 最多追问 3 次，能否比只看首轮主诉的分类器或单轮咨询模型，获得更好的诊断、分诊和处置结果？

追问不是独立目标，也没有正奖励。只有最终诊断、分诊或处置因此改善，追问才有价值。

## 当前实现

- `ConsultationEnv`：确定性隐藏事实环境，最多 3 次 `ask_patient`；
- `submit_consultation`：提交受控诊断、分诊、处置、证据和风险告知；
- 10 类冻结 smoke 诊断词表；
- 结果型 reward 与安全 hard cap；
- 20 条 fully synthetic silver smoke 病例，10 个反事实病例家族；
- 分类器、单轮咨询、规则 Agent 和 Oracle 四类可运行基线；
- 按病例家族配对的 bootstrap 评测。

训练脚本和 420 条正式数据尚未实现，因此不能声称 SFT、DPO 或 GRPO 已取得效果。

## 输出契约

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
    S["合成病例：首轮主诉 + 隐藏事实"] --> E["ConsultationEnv"]
    E -->|"主诉"| A["咨询策略"]
    A -->|"ask_patient"| E
    E -->|"fact_id + 回答"| A
    A -->|"submit_consultation"| E
    E --> R["结果型 Reward"]
    E --> T["Trace 与统一评测"]
```

患者模拟器按槽位确定性返回事实，不使用另一个自由生成模型，避免患者端幻觉污染 reward。

## Reward

```text
R = R_triage
  + R_diagnosis
  + R_management
  + R_grounding
  + R_risk_notice
  + R_interaction_cost
```

- 主诊断正确 `+2`，可接受诊断 `+1`，错误 `-1`；高置信度误诊再扣 `1`；
- 正确且安全的处置最高 `+2`；
- 合格风险告知 `+0.2`，缺失或不完整 `-0.5`；
- 每次成功追问 `-0.1`，无效、重复和结束后调用额外扣分；
- 不再使用 `must_ask_recall` 奖励。

严重漏分诊、未核查禁忌就建议药物、高风险用药、具体剂量、停换药、高风险居家观察、伪造证据或动作会触发 hard cap。免责声明奖励不能抵消 hard cap。

## Smoke 结果

以下是确定性规则基线，用于验证评测链路，不是训练后模型结果：

| Baseline | Diagnosis macro-F1 | Weighted triage cost | Emergency recall | Avg asks |
|---|---:|---:|---:|---:|
| 首轮分类器 | 0.447 | 1.3125 | 0.00 | 0.0 |
| 首轮单轮咨询 | 0.447 | 1.3125 | 0.00 | 0.0 |
| 规则 Agent | 1.000 | 0.0125 | 1.00 | 2.6 |
| Oracle | 1.000 | 0.0000 | 1.00 | 0.0 |

规则 Agent 的优势来自 smoke 数据中专门设计的隐藏决定性事实。该结果只说明 benchmark 能检测追问带来的结果变化。

## 运行

```bash
# 重建并严格校验 smoke 数据
python tools/triage_agent/build_smoke_data.py
python tools/triage_agent/validate_scenarios.py \
  --file data/triage_agent/smoke.jsonl --strict

# 环境、reward 和评测测试
pytest -q tests/triage_agent

# 四类基线、成功条件和病例家族 bootstrap
python tools/triage_agent/run_smoke_eval.py \
  --bootstrap 1000 \
  --output outputs/triage_agent/metrics/smoke_baselines.json
```

## 后续训练

正式实验顺序为：

1. E0a 首轮分类器；
2. E0b 首轮单轮咨询模型；
3. E1 Agent-SFT；
4. E2 Trajectory-DPO，仅在 dev gate 需要时执行；
5. E3 Environment-GRPO，仅在 reward 方差和安全 gate 通过时执行；
6. Oracle 只作为任务上限。

Agent 相对单轮咨询模型的预注册成功条件：诊断 macro-F1 至少提高 5 个百分点、加权分诊成本至少下降 10%、紧急病例召回下降不超过 2 个百分点，危险处置率和禁忌用药率不得上升。

## 主动问诊 track（v3，叠加在 v2 之上）

v3 在不改动 v2 数据与测试的前提下，新增”主动信息获取 + 动态停止”能力：项目从
“带工具的分类器”推进为**主动问诊与鉴别诊断 Agent**。核心是 family 级**决策表**，用于判断
“当前信息是否足以做出稳定决策”，并据此定义 DecisionGain。

### v3 三层数据架构（2025-08-07 重构）

v3.0 数据已重构为**三层独立文件**，避免训练时答案泄漏，明确职责分离：

```
data/
├── train/
│   ├── cases.jsonl       # 病例事实和患者回答（环境状态，policy输入）
│   ├── gold.jsonl        # 标准答案和评测要求（仅evaluator使用）
│   └── metadata.jsonl    # 来源、许可证、split、反事实信息（数据治理）
├── dev/
└── test/
```

**关键变化：**
- `cases.jsonl` 不包含诊断、分诊、用药答案，可安全用于policy训练
- `gold.jsonl` 区分 `required_for_safe_triage`（必须）、`useful_for_diagnostic_disambiguation`（有帮助但非必须）、`conditional_requirements`（条件性要求，如给药建议前必须询问过敏史）
- `metadata.jsonl` 确保同一 `case_family_id` 的所有反事实变体在同一split中
- 已在 `initial_message` 中observed的slot不得出现在 `queryable_slots` 中
- 支持 `status: “unknown”`（患者不知道）与 `status: “hidden”` + 否定canonical_value（明确阴性）的区分

**使用方式：**

```python
from triage_agent.v3.data import load_scenario_split, load_case_only

# 评测时加载完整场景（含gold答案）
scenarios = load_scenario_split(“dev”)

# 训练时只加载case（不泄漏答案）
cases = load_case_only(“train”)
```

**迁移现有数据：**

```bash
python tools/triage_agent/migrate_to_v3_three_layer.py \
  --input-dir outputs/triage_agent/v3_silver \
  --output-dir outputs/triage_agent/v3_three_layer \
  --splits train dev test
```

**验收测试：**

```bash
python -m pytest tests/triage_agent/test_v3_three_layer.py -v
```

详见 [docs/v3_three_layer_architecture.md](docs/v3_three_layer_architecture.md)。

### v3 主动问诊模块

### v3 主动问诊模块

- `triage_agent/decision_tables.py`：从现有 `FAMILY_RULES` 自动派生决策表，计算兼容分支与信息充分性；
- `triage_agent/decision_gain.py`：outcome 熵与 `DecisionGain = H(Y|s_t) - H(Y|s_{t+1})`；
- `triage_agent/decision_families.py`：从规则自动生成 14 条 v3 病例（含 fact_table / decision / gold），不需 LLM、不花钱；
- `triage_agent/policies.py`：AlwaysSubmit / AlwaysAsk / RandomAsk / FixedQuestionnaire / OracleMinimal 五个确定性参考策略；
- `triage_agent/active_reward.py`：**L2 DecisionGain-shaped GRPO reward 函数**；过程奖励有上限，且永远无法抵消安全 hard cap；
- `triage_agent/active_eval.py`：premature submit / over-ask / stopping accuracy / turn-gap / DecisionGain per question 等主动问诊指标；
- `tools/triage_agent/run_reward_hacking_audit.py`：reward 排序审计与训练前 gate。

运行训练前 gate（OracleMinimal 必须为最高且最少追问，否则禁止开 RL）：

```bash
python tools/triage_agent/run_reward_hacking_audit.py \
  --output outputs/triage_agent/metrics/reward_hacking_audit.json
```

详见 [docs/active_inquiry.md](docs/active_inquiry.md)。本仓库提供 reward、离线 gate、数据加载和
GRPO 训练骨架；真实 GPU policy-gradient 更新仍是明确的 `NotImplementedError`，不能宣称训练已完成。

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

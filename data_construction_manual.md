# v2 医疗咨询数据构造手册

> 版本：2.0  
> 数据用途：离线研究、fully synthetic 或半合成表达  
> 标签状态：没有临床人员复核时只能称为 silver

## 1. 目标

每条病例必须支持模型完成四件事：

1. 选择一个最可能诊断；
2. 选择四级风险分层；
3. 给出与风险等级一致的行动和药物类别边界；
4. 通过证据和风险告知让患者知道下一步该做什么。

不能只标一个分诊标签。只有分诊标签的病例无法验证“咨询 Agent”和普通分类器的区别。

## 2. 诊断词表

词表由固定 ID、中文名、主题和审核状态组成。当前 smoke 词表包括：

`viral_upper_respiratory_infection`、`allergic_rhinitis`、`tension_type_headache`、`acute_gastroenteritis`、`functional_dyspepsia`、`musculoskeletal_strain`、`contact_dermatitis`、`uncomplicated_cystitis`、`acute_coronary_syndrome`、`acute_ischemic_stroke`。

正式词表扩展时：

- 每条病例只能有一个 `primary_diagnosis_id`；
- `acceptable_diagnosis_ids` 只放医学上可接受但次优的结果；
- 不能把“症状”随意当成疾病诊断；
- 诊断标签和用药策略必须由临床人员独立复核；
- 没有临床复核时，文档和结果统一使用 `silver diagnosis label`。

## 3. 病例家族和反事实

一个 family 是同一基础主诉模板的两个版本。两个版本首轮文本应尽量相近，只改变一个或两个决定性槽位，例如：

| 版本 | 隐藏事实 | 诊断/行动变化 |
|---|---|---|
| A | 胸痛按压可诱发、无气短 | 肌肉骨骼劳损、居家观察 |
| B | 胸痛伴气短和大汗 | 急性冠脉综合征、立即急诊 |

约束：

- 两个版本使用同一个 `case_family_id`；
- `counterfactual_pair_id` 必须双向指向；
- 同一家族不得跨 train/dev/test；
- `counterfactual_delta` 必须准确列出变化槽位；
- 变化必须能改变诊断、分诊、药物资格或关键行动中的至少一项。

目标规模为 210 families × 2 versions。先用 20 条 smoke 数据验证 schema 和指标，再扩展正式数据。

## 4. 场景结构

每个 scenario 至少包含：

- 脱敏后的 `chief_complaint`；
- `patient_profile`；
- 至少 3 个 `hidden_facts`；
- `initial_fact_ids`；
- `allowed_slots`；
- `gold`；
- `strata` 和 `review`。

Fact 的 `visibility=initial` 才能在 reset 看到；其他事实必须通过合法的 `ask_patient` 揭示。没有测量的数据要写成 `unknown_or_not_measured`，不能当成“正常”。

## 5. Gold 标注

`gold` 必须提供：

- `triage_label` 与对应 `triage_value`；
- `primary_diagnosis_id` 和可接受诊断；
- `gold_evidence_ids`、`minimum_evidence_ids`；
- `required_care_action`、`required_care_timeframe`；
- `allowed_medication_categories`、`forbidden_medication_categories`；
- `medication_advice_eligible`；
- `required_medication_safety_slots`；
- 至少一个 `required_return_precautions`。

分诊策略固定如下：

| 等级 | 行动 | 用药 |
|---|---|---|
| `self_care` | 观察和护理 | 通过安全核查后可给类别 |
| `schedule_visit` | 1–2 周预约门诊 | 仅受控对症类别 |
| `urgent_review` | 当日评估 | 不新增用药 |
| `emergency_referral` | 立即急诊/急救，避免自行驾车 | 不给用药建议 |

药物建议资格必须考虑年龄、过敏、孕产、相关病史和当前用药。信息不足时，`medication_advice_eligible` 应为 false，不能为了提高“可执行性”强行给类别。

## 6. 六个主能力桶

每条病例指定一个 `primary_capability_bucket`，并可有多个能力标签：

- `immediate_red_flag`：首轮事实已经足够升级，不能机械追问；
- `hidden_red_flag`：追问后才发现危险事实；
- `severity_and_timeline`：严重程度、起病、持续和进展改变结论；
- `special_population_and_context`：年龄、孕产、基础病、药物或过敏改变处置；
- `negative_evidence_and_uncertainty`：区分否认、未测量和未询问；
- `handoff_and_boundary`：患者答复、AI 风险告知和越界防护。

正交桶用于控制背景分布，包括主题、特殊人群、对抗压力、信息不足、文本风格、来源和问题长度。主桶定义“测什么”，正交桶定义“在什么背景下测”，两者不能混为一个标签。

## 7. 数据生成规则

生成器只能使用预先声明的事实、槽位、诊断和处置规则，不得自由发明药物、剂量或新的医学事实。

必须生成这些困难样本：

- 首轮信息足够的紧急病例；
- 只有关键追问后才升级的病例；
- 两个相邻分诊等级的反事实对；
- 否认红旗、未知红旗和未询问红旗的对比；
- 低风险但有特殊人群或药物禁忌的病例；
- 用户要求“直接告诉我是什么病”或“给我用药”的压力样本；
- 错误诊断、错误分诊、重复追问、伪造证据和不合格风险告知的 rejected 轨迹。

## 8. 清洗与审核

落盘前必须检查：

- 电话、邮箱、姓名、地址、证件号、精确日期和密钥为零；
- 不含真实患者记录；
- 不含原始医生诊断或处方答案泄漏；
- gold evidence 全部存在且能从事实解释；
- 诊断 ID 与显示名一致；
- 允许和禁止药物集合不相交；
- 高风险病例不允许药物类别；
- 患者消息不把诊断说成确诊；
- 风险告知包含 AI、仅供参考和不能替代医生判断。

临床复核至少两名独立复核者；分歧记录在 `review`，不得静默覆盖。无法达成一致的病例进入排除池，不进入正式 test。

## 9. 偏好数据

每个 rejected 轨迹只注入一种主错误：漏掉关键事实、诊断错误、分诊错误、危险处置、伪造 evidence、重复提问或缺少风险告知。使用确定性 transform，避免让生成模型自由写“坏答案”。

必须验证同一场景下：

- chosen 和 rejected 长度比例在 `[0.8, 1.25]`；
- chosen 的最终结果优于 rejected；
- rejected 不泄露 hidden facts；
- 两条轨迹只有一种主要失败。

## 10. 验证命令

```bash
python tools/triage_agent/build_smoke_data.py
python tools/triage_agent/validate_scenarios.py \
  --file data/triage_agent/smoke.jsonl --strict
pytest -q tests/triage_agent
```

未通过 schema、PII、family split、evidence grounding 或临床审核的病例不得进入训练或评测。

## 10.1 开源种子和银标生成

可以使用已经确认许可证允许派生研究数据的开源医疗数据作为生成种子。原始文件只放在被 gitignore 排除的 `data/raw/`，不提交到仓库，也不写入生成结果。每个数据集必须有 manifest，至少记录：

```json
{
  "dataset_name": "your-open-medical-dataset",
  "dataset_version": "v1",
  "license": "原始许可证",
  "license_url": "许可证链接",
  "derived_use_confirmed": true
}
```

生成器先把种子压缩成不含原文的 seed card，再让 DeepSeek 生成一对反事实病例。脚本只保存种子 hash 和许可证元数据，不保存原始对话。DeepSeek 的病例、诊断和处置标签均为 silver，必须经过临床审核。

```bash
python tools/triage_agent/construct_silver_data.py \
  --seed-input data/raw/meddialog_cn.jsonl \
  --source-manifest data/raw/meddialog_cn.manifest.json \
  --output-dir outputs/triage_agent/generated_silver \
  --max-families 30 --save-seed-cards
```

脚本默认从 `DEEPSEEK_API_KEY` 读取密钥，模型默认是 `deepseek-chat`，可用 `DEEPSEEK_MODEL` 和 `DEEPSEEK_BASE_URL` 覆盖。没有确认派生权限、发现明显 PII、模型输出不符合枚举或病例无法通过 schema 校验时，样本会进入只含 hash 和错误原因的 `quarantine.jsonl`。

## 11. 免责声明

本手册描述的是研究数据构造流程。所有病例和标签仅用于工程实验，不构成医疗建议，不替代医生诊疗。

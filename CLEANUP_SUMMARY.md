# 数据与文档清理总结

## 数据归档

归档到 `outputs/_archive/`（不可恢复，因 `outputs/` 被 gitignore）：

- **v2_huatuo_snapshots/** — 5 个 v2 schema 快照（72 行 jsonl），已被 v3_silver 取代
- **v1_metrics/** — `reward_hacking_audit.json` 和 `smoke_baselines.json`，由已删的 V1 脚本产出

`outputs/triage_agent/` 现仅保留：

- `v3_silver/` — 上游 monolithic v3 数据（26 train / 8 dev / 0 test）
- `v3_three_layer/` — 三层格式（cases / gold / metadata）

## 文档合并与清理

### 新建

- **`docs/v3_design.md`** (251 行) — V3 架构、契约、reward、训练的唯一说明

### 删除（10 份过时完成报告）

- `v3_training_complete.md` — 声称训练已完成，实际仍引用已删的 trl 脚本
- `v3_implementation_complete.md`
- `v3_progress_summary.md`
- `v3_refactoring_summary.md`
- `v3_phase1.1_complete.md`
- `v3_package_isolation_complete.md`
- `v3_gold_enhancement_complete.md`
- `v3_rules_expansion_complete.md`
- `NEXT_STEPS.md`
- `v3_integration_roadmap.md`

### 删除（v2/v3 隔离文档，已无意义）

- `v3_package_structure.md` — V2 已删，隔离前提不存在

### 保留并标注

`docs/`：

- **`v3_three_layer_architecture.md`** — 数据结构规范，仍准确
- **`active_inquiry.md`** — DecisionGain 概念仍有效，但接入说明已失效（V1 模块已删），加历史标注
- **`data_expansion_workflow.md`** — 数据生成流程，仍可用
- **`v3_data_quality_report.md`** — 数据评测报告，描述 v3_silver

根目录（5 份 v2 文档，研究背景仍有价值）：

- **`README.md`** — 更新到 V3 现状
- **`data_construction_manual.md`** — 标注为 v2 历史
- **`dataset_and_eval_schema.md`** — 标注为 v2 历史
- **`experiment_protocol.md`** — 标注为历史，实验设计仍有效
- **`research_plan.md`** — 标注为历史
- **`重构与调研方案.md`** (2791 行) — 标注为历史

## 测试验证

```
python -m pytest tests/triage_agent -q
→ 88 passed in 2.43s

PYTHONPATH=. python examples/v3_end_to_end_demo.py
→ 8 场景，reward 分布 -10.0 / -10.3 / -0.3 / 0.7 / 6.2
```

## 文档结构（清理后）

```
docs/
├── v3_design.md                    ★ V3 唯一设计说明
├── v3_three_layer_architecture.md  ★ 数据结构规范
├── active_inquiry.md               DecisionGain 概念（部分历史）
├── data_expansion_workflow.md      数据生成流程
└── v3_data_quality_report.md       数据质量报告

根目录：
├── README.md                       ★ 项目入口，已更新到 V3
├── data_construction_manual.md     v2 历史
├── dataset_and_eval_schema.md      v2 历史
├── experiment_protocol.md          实验协议（历史）
├── research_plan.md                研究计划（历史）
└── 重构与调研方案.md                  重构记录（历史）
```

★ = 主动维护，反映当前代码。

## 关键改动

1. **统一入口**：架构/契约/reward/训练的说明从 10+ 份矛盾报告合并为单份 `v3_design.md`
2. **清晰状态**：历史文档加勘误标注，指向当前文档
3. **可恢复归档**：数据未直接删除，移到 `_archive/` 并附说明
4. **测试保护**：88 项回归测试验证清理未破坏功能

## 未完成项（按原计划不做）

- test split 仍为空（0 条）
- 26 条扩展规则（`generation_rules_extended.py`）仍无人引用
- 未在真实模型上完成收敛训练

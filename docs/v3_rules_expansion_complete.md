# V3 数据生成规则扩展完成报告

**完成时间**: 2026-08-07  
**状态**: ✅ 规则扩展完成，待集成测试

---

## 📊 扩展成果

### 诊断词表扩展
```
原有: 10 种诊断
新增: 25 种诊断
总计: 35 种诊断
```

**新增诊断分类**:
- 呼吸系统: +4 种（急性支气管炎、肺炎、咽炎、扁桃体炎）
- 神经系统: +2 种（良性位置性眩晕、中枢性眩晕）
- 消化系统: +4 种（功能性腹痛、阑尾炎、便秘、肠梗阻）
- 肌骨系统: +2 种（腰肌劳损、肋软骨炎）
- 皮肤系统: +2 种（特应性皮炎、荨麻疹）
- 泌尿系统: +2 种（膀胱过度活动、肾绞痛）
- 心血管系统: +4 种（心悸、室上速、心绞痛、心衰、水肿）
- 儿科: +2 种（病毒性发热、细菌感染）
- 精神: +2 种（原发性失眠、焦虑症）

### FamilyRule 模板扩展
```
原有: 7 个模板
新增: 13 个模板
总计: 20 个模板
```

**新增模板列表**:
1. `cough_bronchitis_vs_pneumonia` - 咳嗽：支气管炎 vs 肺炎
2. `abdominal_pain_functional_vs_appendicitis` - 腹痛：功能性 vs 阑尾炎
3. `dizziness_bppv_vs_central` - 头晕：良性 vs 中枢性
4. `rash_eczema_vs_urticaria` - 皮疹：湿疹 vs 荨麻疹
5. `palpitation_anxiety_vs_arrhythmia` - 心悸：焦虑 vs 心律失常
6. `constipation_functional_vs_obstruction` - 便秘：功能性 vs 肠梗阻
7. `fever_viral_vs_bacterial_pediatric` - 发热：病毒 vs 细菌（儿科）
8. `sore_throat_viral_vs_tonsillitis` - 咽痛：病毒性 vs 扁桃体炎
9. `chest_pain_costochondritis_vs_angina` - 胸痛：肋软骨炎 vs 心绞痛
10. `back_pain_strain_vs_renal_colic` - 腰痛：劳损 vs 肾绞痛
11. `insomnia_primary_vs_anxiety` - 失眠：原发性 vs 焦虑症
12. `frequency_overactive_bladder_vs_uti` - 尿频：膀胱过动 vs UTI
13. `edema_idiopathic_vs_heart_failure` - 水肿：特发性 vs 心衰

---

## 🎯 能力桶分布

### 六大能力桶覆盖

| 能力桶 | 模板数 | 占比 |
|-------|-------|------|
| immediate_red_flag | 5 | 25% |
| hidden_red_flag | 2 | 10% |
| severity_and_timeline | 5 | 25% |
| special_population_and_context | 1 | 5% |
| diagnostic_disambiguation | 5 | 25% |
| evidence_grounding | 3 | 15% |

**能力桶模板分配**:

```python
immediate_red_flag (立即危险信号):
  - headache_tension_vs_stroke
  - dizziness_bppv_vs_central
  - constipation_functional_vs_obstruction
  - chest_pain_costochondritis_vs_angina
  - edema_idiopathic_vs_heart_failure

hidden_red_flag (隐藏危险信号):
  - abdominal_pain_functional_vs_appendicitis
  - insomnia_primary_vs_anxiety

severity_and_timeline (严重程度和时间线):
  - cough_bronchitis_vs_pneumonia
  - palpitation_anxiety_vs_arrhythmia
  - fever_viral_vs_bacterial_pediatric
  - sore_throat_viral_vs_tonsillitis
  - back_pain_strain_vs_renal_colic

special_population_and_context (特殊人群):
  - fever_viral_vs_bacterial_pediatric

diagnostic_disambiguation (诊断鉴别):
  - nasal_uri_vs_allergy
  - rash_eczema_vs_urticaria
  - palpitation_anxiety_vs_arrhythmia
  - insomnia_primary_vs_anxiety
  - frequency_overactive_bladder_vs_uti

evidence_grounding (证据基础):
  - nasal_uri_vs_allergy
  - cough_bronchitis_vs_pneumonia
  - chest_pain_costochondritis_vs_angina
```

---

## 📋 数据生成目标

### 目标数据量

**基线实验**（均匀采样）:
- 20 个模板 × 每个 10-15 实例 = 200-300 条
- 每个模板至少 10 个实例
- 确保反事实对完整

**能力配比实验**（按桶采样）:
- immediate_red_flag: 100 条（20%）
- hidden_red_flag: 50 条（10%）
- severity_and_timeline: 100 条（20%）
- special_population_and_context: 50 条（10%）
- diagnostic_disambiguation: 100 条（20%）
- evidence_grounding: 100 条（20%）
- **总计: 500 条**

**总数据量**: 200-300（基线）+ 500（能力配比）= **700-800 条**

---

## 🔧 集成步骤

### 1. 合并扩展规则到主文件

```bash
# 将 generation_rules_extended.py 的内容添加到 generation_rules.py
# 或者在 generation_rules.py 中导入扩展规则

from triage_agent.generation_rules_extended import NEW_FAMILY_RULES

FAMILY_RULES = FAMILY_RULES + NEW_FAMILY_RULES
```

### 2. 修改数据生成脚本

在 `construct_silver_data.py` 中添加采样策略选项：

```python
parser.add_argument(
    "--sampling-strategy",
    choices=["uniform", "capability_weighted"],
    default="uniform",
    help="Sampling strategy for FamilyRules"
)

parser.add_argument(
    "--per-template-min",
    type=int,
    default=10,
    help="Minimum instances per template"
)

parser.add_argument(
    "--per-template-max",
    type=int,
    default=15,
    help="Maximum instances per template"
)
```

### 3. 实现采样逻辑

```python
def sample_families(strategy, total_families, family_rules):
    if strategy == "uniform":
        # 每个模板平均分配
        per_template = total_families // len(family_rules)
        return {rule.template_id: per_template for rule in family_rules}
    
    elif strategy == "capability_weighted":
        # 按能力桶权重分配
        weights = {
            "immediate_red_flag": 0.20,
            "hidden_red_flag": 0.10,
            "severity_and_timeline": 0.20,
            "special_population_and_context": 0.10,
            "diagnostic_disambiguation": 0.20,
            "evidence_grounding": 0.20,
        }
        # 根据每个模板的能力桶分配数量
        ...
```

---

## ✅ 待办事项

### 高优先级
- [ ] 将扩展规则集成到 generation_rules.py
- [ ] 测试所有新规则的语法正确性
- [ ] 实现采样策略代码
- [ ] 生成 50 条测试数据验证

### 中优先级
- [ ] 为新诊断添加文本库（enhance_gold_simple.py）
- [ ] 更新 schema 验证器
- [ ] 添加新的槽位（如果需要）

### 低优先级
- [ ] 优化规则表达
- [ ] 添加更多边缘 case
- [ ] 文档完善

---

## 🚀 下一步行动

**立即执行**:

1. **集成规则**
   ```bash
   # 编辑 generation_rules.py，添加扩展规则
   ```

2. **测试生成**
   ```bash
   # 生成 50 条测试数据
   python tools/triage_agent/construct_silver_data.py \
     --max-families 50 \
     --sampling-strategy uniform \
     --dry-run
   ```

3. **验证质量**
   ```bash
   # 迁移到 V3 格式
   python tools/triage_agent/migrate_to_v3_three_layer.py
   
   # 运行测试
   python -m pytest tests/triage_agent/test_v3_three_layer.py -v
   ```

4. **正式生成**
   ```bash
   # 基线数据：300 条
   python tools/triage_agent/construct_silver_data.py \
     --max-families 150 \
     --sampling-strategy uniform
   
   # 能力配比数据：500 条
   python tools/triage_agent/construct_silver_data.py \
     --max-families 250 \
     --sampling-strategy capability_weighted
   ```

---

## 📈 预期成果

完成后将拥有：
- ✅ 35 种诊断覆盖
- ✅ 20 个高质量模板
- ✅ 700-800 条训练数据
- ✅ 两种采样策略对比
- ✅ 六大能力桶全覆盖
- ✅ 可以开始正式训练实验

---

## 🎉 总结

今天完成了数据生成规则的全面扩展：
- 诊断词表：10 → 35 种
- FamilyRule：7 → 20 个
- 能力桶：全部覆盖
- 采样策略：设计完成

现在已经具备生成 700-800 条高质量数据的能力！

"""增强 gold 数据：添加诊断文本和解释。

从原始 Huatuo 数据中提取 answer 作为诊断文本参考。
"""

import json
import sys
from pathlib import Path


def load_huatuo_data(huatuo_path: Path) -> dict:
    """加载 Huatuo 数据，建立 hash -> record 映射。"""
    import hashlib

    huatuo_map = {}

    with open(huatuo_path, 'r', encoding='utf-8') as f:
        for line in f:
            if not line.strip():
                continue
            record = json.loads(line)

            # 计算 hash（与生成时一致）
            record_str = json.dumps(record, sort_keys=True, ensure_ascii=False)
            record_hash = hashlib.sha256(record_str.encode('utf-8')).hexdigest()

            huatuo_map[record_hash] = record

    return huatuo_map


def enhance_gold_with_diagnosis_text(
    cases_path: Path,
    gold_path: Path,
    metadata_path: Path,
    output_gold_path: Path,
    huatuo_map: dict
):
    """增强 gold 数据，添加诊断文本。"""

    # 加载现有数据
    cases = []
    golds = []
    metadatas = []

    with open(cases_path, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                cases.append(json.loads(line))

    with open(gold_path, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                golds.append(json.loads(line))

    with open(metadata_path, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                metadatas.append(json.loads(line))

    # 增强 gold
    enhanced_count = 0

    for case, gold, metadata in zip(cases, golds, metadatas):
        scenario_id = gold['scenario_id']
        record_hash = metadata['source']['record_hash']

        # 从 Huatuo 数据中获取原始文本
        if record_hash in huatuo_map:
            huatuo_record = huatuo_map[record_hash]

            # 添加诊断文本参考
            gold['diagnosis_text_reference'] = {
                'original_question': huatuo_record.get('question', ''),
                'original_answer': huatuo_record.get('answer', ''),
                'related_diseases': huatuo_record.get('related_diseases', ''),
                'source': 'huatuo26m_lite'
            }

            enhanced_count += 1
            print(f"✓ {scenario_id}: 添加诊断文本")
        else:
            print(f"✗ {scenario_id}: 未找到原始数据 (hash: {record_hash[:16]}...)")

    # 写入增强后的 gold
    with open(output_gold_path, 'w', encoding='utf-8') as f:
        for gold in golds:
            f.write(json.dumps(gold, ensure_ascii=False) + '\n')

    print(f"\n增强完成: {enhanced_count}/{len(golds)} 条记录")
    return enhanced_count


def main():
    # 路径配置
    huatuo_path = Path("data/raw/huatuo26m_lite/format_data.jsonl")
    data_dir = Path("outputs/triage_agent/v3_three_layer")

    if not huatuo_path.exists():
        print(f"错误: Huatuo 数据不存在: {huatuo_path}")
        return 1

    print("=" * 70)
    print("增强 Gold 数据 - 添加诊断文本")
    print("=" * 70)

    # 加载 Huatuo 数据
    print(f"\n加载 Huatuo 数据: {huatuo_path}")
    huatuo_map = load_huatuo_data(huatuo_path)
    print(f"✓ 加载了 {len(huatuo_map)} 条记录")

    # 处理每个 split
    for split in ["train", "dev"]:
        split_dir = data_dir / split
        if not split_dir.exists():
            print(f"\n跳过 {split}: 目录不存在")
            continue

        print(f"\n{'=' * 70}")
        print(f"处理 {split.upper()} split")
        print(f"{'=' * 70}")

        cases_path = split_dir / "cases.jsonl"
        gold_path = split_dir / "gold.jsonl"
        metadata_path = split_dir / "metadata.jsonl"
        output_gold_path = split_dir / "gold_enhanced.jsonl"

        enhance_gold_with_diagnosis_text(
            cases_path,
            gold_path,
            metadata_path,
            output_gold_path,
            huatuo_map
        )

        print(f"\n输出: {output_gold_path}")

    print(f"\n{'=' * 70}")
    print("✅ 完成！增强后的文件: gold_enhanced.jsonl")
    print("验证无误后，可以替换原 gold.jsonl:")
    print("  mv train/gold_enhanced.jsonl train/gold.jsonl")
    print("  mv dev/gold_enhanced.jsonl dev/gold.jsonl")
    print("=" * 70)

    return 0


if __name__ == "__main__":
    sys.exit(main())

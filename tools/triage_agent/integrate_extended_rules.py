#!/usr/bin/env python3
"""将扩展规则集成到主文件的脚本。"""

from pathlib import Path

def integrate_extended_rules():
    """将 generation_rules_extended.py 的规则添加到 generation_rules.py"""

    # 读取扩展规则文件
    extended_file = Path("triage_agent/generation_rules_extended.py")

    if not extended_file.exists():
        print(f"错误：找不到 {extended_file}")
        return False

    with open(extended_file, 'r', encoding='utf-8') as f:
        extended_content = f.read()

    # 提取 NEW_FAMILY_RULES 的内容
    start_marker = "NEW_FAMILY_RULES = ("
    end_marker = ")\n\n# 能力桶分布统计"

    start_idx = extended_content.find(start_marker)
    end_idx = extended_content.find(end_marker)

    if start_idx == -1 or end_idx == -1:
        print("错误：无法找到规则定义")
        return False

    # 提取规则定义（跳过第一个 FamilyRule 前的部分）
    rules_section = extended_content[start_idx:end_idx]

    # 找到第一个 FamilyRule
    first_family = rules_section.find("    # 8.")
    if first_family == -1:
        print("错误：无法找到规则开始")
        return False

    new_rules = rules_section[first_family:].strip()

    # 读取主文件
    main_file = Path("triage_agent/generation_rules.py")
    with open(main_file, 'r', encoding='utf-8') as f:
        main_content = f.read()

    # 找到插入位置（最后一个 FamilyRule 的结束）
    insert_marker = "    ),\n)\n\nRULES_BY_ID"
    insert_idx = main_content.find(insert_marker)

    if insert_idx == -1:
        print("错误：无法找到插入位置")
        return False

    # 构建新内容
    before = main_content[:insert_idx + 6]  # 包含 "    ),"
    after = main_content[insert_idx + 6:]   # 从 "\n)" 开始

    new_content = before + "\n" + new_rules + "\n" + after

    # 写回文件（先备份）
    backup_file = main_file.with_suffix('.py.backup')
    with open(backup_file, 'w', encoding='utf-8') as f:
        f.write(main_content)
    print(f"✓ 已备份原文件到: {backup_file}")

    with open(main_file, 'w', encoding='utf-8') as f:
        f.write(new_content)

    print(f"✓ 已将扩展规则集成到: {main_file}")
    print(f"✓ 新增 13 个 FamilyRule")

    return True


if __name__ == "__main__":
    import sys

    print("=" * 70)
    print("集成扩展规则")
    print("=" * 70)

    success = integrate_extended_rules()

    if success:
        print("\n下一步：")
        print("1. 验证语法：python -c 'import triage_agent.generation_rules'")
        print("2. 测试生成：python tools/triage_agent/construct_silver_data.py --dry-run --max-families 10")
    else:
        print("\n集成失败！")
        sys.exit(1)

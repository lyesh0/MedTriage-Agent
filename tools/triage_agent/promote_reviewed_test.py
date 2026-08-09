#!/usr/bin/env python3
"""Promote clinically approved v3 family pairs into formal test.jsonl."""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from triage_agent.scenario_data import (  # noqa: E402
    DEFAULT_V3_DATA_DIR,
    has_complete_clinical_review,
)
from triage_agent.schemas import assert_valid_scenario  # noqa: E402


def read_candidates(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        raise FileNotFoundError(f"test candidate file does not exist: {path}")
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            assert_valid_scenario(row)
            if row.get("split") != "test":
                raise ValueError(f"{path}:{line_number}: candidate split must be test")
            rows.append(row)
    return rows


def approved_families(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    families: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        families[row["case_family_id"]].append(row)
    approved: list[dict[str, Any]] = []
    for family_id, members in sorted(families.items()):
        if len(members) != 2:
            continue
        by_id = {member["scenario_id"]: member for member in members}
        paired = all(
            by_id.get(member.get("counterfactual_pair_id"), {}).get("counterfactual_pair_id")
            == member["scenario_id"]
            for member in members
        )
        if paired and all(has_complete_clinical_review(member) for member in members):
            approved.extend(sorted(members, key=lambda item: item["scenario_id"]))
    return approved


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    temporary.replace(path)


def update_manifest(path: Path, candidate_count: int, approved_count: int) -> None:
    if not path.exists():
        return
    manifest = json.loads(path.read_text(encoding="utf-8"))
    counts = manifest.setdefault("counts_by_split", {})
    counts["test_candidates"] = candidate_count
    counts["test"] = approved_count
    manifest["approved_test_families"] = approved_count // 2
    manifest["clinical_review_completed"] = candidate_count > 0 and approved_count == candidate_count
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_V3_DATA_DIR)
    args = parser.parse_args()
    candidates = read_candidates(args.data_dir / "test_candidates.jsonl")
    approved = approved_families(candidates)
    write_jsonl(args.data_dir / "test.jsonl", approved)
    update_manifest(args.data_dir / "run_manifest.json", len(candidates), len(approved))
    print(json.dumps({"candidate_scenarios": len(candidates), "approved_scenarios": len(approved), "approved_families": len(approved) // 2}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

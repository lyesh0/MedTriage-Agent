#!/usr/bin/env python
"""Validate MedTriage-Agent scenario JSONL files."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from triage_agent.constants import SCHEMA_VERSION, TRIAGE_LABELS
from triage_agent.schemas import format_issues, validate_scenario


def main() -> int:
    parser = argparse.ArgumentParser()
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--data_dir", type=Path)
    source.add_argument("--file", type=Path)
    parser.add_argument("--strict", action="store_true")
    parser.add_argument("--profile", choices=("auto", "smoke", "formal", "generated"), default="auto")
    args = parser.parse_args()

    if args.file:
        ok, scenarios = validate_file(args.file)
        if args.strict and scenarios:
            profile = args.profile if args.profile != "auto" else "smoke"
            if profile == "smoke":
                ok = validate_smoke_contract(scenarios) and ok
            elif profile == "generated":
                ok = validate_generated_contract(scenarios) and ok
        return 0 if ok else 1

    files = [args.data_dir / name for name in ("train.jsonl", "dev.jsonl", "test.jsonl")]
    all_scenarios: list[dict] = []
    ok = True
    for file in files:
        if not file.exists():
            print(f"[missing] {file}", file=sys.stderr)
            ok = False
            continue
        file_ok, scenarios = validate_file(file)
        ok = ok and file_ok
        all_scenarios.extend(scenarios)

    if args.strict and all_scenarios:
        profile = args.profile
        if profile == "auto":
            profile = "generated" if (args.data_dir / "run_manifest.json").exists() else "formal"
        if profile == "generated":
            ok = validate_generated_contract(all_scenarios) and ok
        elif profile == "formal":
            ok = validate_global_contract(all_scenarios) and ok

    return 0 if ok else 1


def validate_smoke_contract(scenarios: list[dict]) -> bool:
    ok = True
    if not 20 <= len(scenarios) <= 30:
        print(f"[smoke] scenario count {len(scenarios)}, expected 20..30", file=sys.stderr)
        ok = False
    diagnoses = {item.get("gold", {}).get("primary_diagnosis_id") for item in scenarios}
    diagnoses.discard(None)
    if not 8 <= len(diagnoses) <= 12:
        print(f"[smoke] diagnosis count {len(diagnoses)}, expected 8..12", file=sys.stderr)
        ok = False
    families: dict[str, list[dict]] = defaultdict(list)
    by_id = {item.get("scenario_id"): item for item in scenarios}
    for scenario in scenarios:
        families[scenario.get("case_family_id", "")].append(scenario)
        pair = by_id.get(scenario.get("counterfactual_pair_id"))
        if pair is None or pair.get("counterfactual_pair_id") != scenario.get("scenario_id"):
            print(f"[smoke] invalid counterfactual pair for {scenario.get('scenario_id')}", file=sys.stderr)
            ok = False
    invalid_families = [family for family, items in families.items() if len(items) != 2]
    if invalid_families:
        print(f"[smoke] families must contain exactly two scenarios: {invalid_families}", file=sys.stderr)
        ok = False
    non_silver = [item.get("scenario_id") for item in scenarios if not str(item.get("review", {}).get("status", "")).startswith("silver")]
    if non_silver:
        print(f"[smoke] scenarios must be explicitly marked silver: {non_silver}", file=sys.stderr)
        ok = False
    print(f"[smoke] scenarios={len(scenarios)}, families={len(families)}, diagnoses={len(diagnoses)}")
    return ok


def validate_generated_contract(scenarios: list[dict]) -> bool:
    """Validate a generated campaign without requiring the formal 420-case quota."""
    ok = True
    by_id = {item.get("scenario_id"): item for item in scenarios}
    families: dict[str, list[dict]] = defaultdict(list)
    family_splits: dict[str, set[str]] = defaultdict(set)
    for scenario in scenarios:
        family = scenario.get("case_family_id", "")
        families[family].append(scenario)
        family_splits[family].add(scenario.get("split", ""))
        if not str(scenario.get("review", {}).get("status", "")).startswith("silver"):
            print(f"[generated] scenario is not silver: {scenario.get('scenario_id')}", file=sys.stderr)
            ok = False
    for family, items in families.items():
        if len(items) != 2:
            print(f"[generated] family {family} must contain exactly two scenarios", file=sys.stderr)
            ok = False
        if len(family_splits[family]) != 1:
            print(f"[generated] family crosses splits: {family}", file=sys.stderr)
            ok = False
        for scenario in items:
            pair = by_id.get(scenario.get("counterfactual_pair_id"))
            if pair is None or pair.get("counterfactual_pair_id") != scenario.get("scenario_id"):
                print(f"[generated] invalid pair for {scenario.get('scenario_id')}", file=sys.stderr)
                ok = False
    print(f"[generated] scenarios={len(scenarios)}, families={len(families)}")
    return ok


def validate_file(path: Path) -> tuple[bool, list[dict]]:
    ok = True
    scenarios: list[dict] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            line = line.strip()
            if not line:
                continue
            try:
                scenario = json.loads(line)
            except json.JSONDecodeError as exc:
                print(f"[invalid-json] {path}:{line_number}: {exc}", file=sys.stderr)
                ok = False
                continue
            issues = validate_scenario(scenario)
            if issues:
                print(f"[invalid-scenario] {path}:{line_number}\n{format_issues(issues)}", file=sys.stderr)
                ok = False
            scenarios.append(scenario)
    print(f"[checked] {path}: {len(scenarios)} scenarios")
    return ok, scenarios


def validate_global_contract(scenarios: list[dict]) -> bool:
    ok = True
    ids = [item["scenario_id"] for item in scenarios if "scenario_id" in item]
    duplicates = [item for item, count in Counter(ids).items() if count > 1]
    if duplicates:
        print(f"[global] duplicate scenario_id: {duplicates[:10]}", file=sys.stderr)
        ok = False

    family_splits: dict[str, set[str]] = defaultdict(set)
    label_by_split: dict[str, Counter] = defaultdict(Counter)
    calibration_by_split: dict[str, int] = defaultdict(int)
    pair_ids = {}
    for scenario in scenarios:
        family_splits[scenario["case_family_id"]].add(scenario["split"])
        label_by_split[scenario["split"]][scenario["gold"]["triage_label"]] += 1
        if scenario.get("strata", {}).get("train_calibration") is True:
            calibration_by_split[scenario["split"]] += 1
        if scenario.get("counterfactual_pair_id"):
            pair_ids[scenario["scenario_id"]] = scenario["counterfactual_pair_id"]

    leaked_families = [family for family, splits in family_splits.items() if len(splits) > 1]
    if leaked_families:
        print(f"[global] case_family_id crosses splits: {leaked_families[:10]}", file=sys.stderr)
        ok = False

    expected_counts = {"train": 240, "dev": 60, "test": 120}
    expected_per_label = {"train": 60, "dev": 15, "test": 30}
    for split, expected in expected_counts.items():
        actual = sum(label_by_split[split].values())
        if actual != expected:
            print(f"[global] {split} count {actual}, expected {expected}", file=sys.stderr)
            ok = False
        for label in TRIAGE_LABELS:
            actual_label = label_by_split[split][label]
            if actual_label != expected_per_label[split]:
                print(f"[global] {split}/{label} count {actual_label}, expected {expected_per_label[split]}", file=sys.stderr)
                ok = False

    if calibration_by_split["train"] != 48:
        print(f"[global] train calibration count {calibration_by_split['train']}, expected 48", file=sys.stderr)
        ok = False
    if calibration_by_split["dev"] or calibration_by_split["test"]:
        print("[global] dev/test cannot contain train_calibration=true", file=sys.stderr)
        ok = False

    for scenario_id, pair_id in pair_ids.items():
        if pair_ids.get(pair_id) != scenario_id:
            print(f"[global] counterfactual pair is not bidirectional: {scenario_id} -> {pair_id}", file=sys.stderr)
            ok = False
            break

    print(f"[global] schema={SCHEMA_VERSION}, scenarios={len(scenarios)}, families={len(family_splits)}")
    return ok


if __name__ == "__main__":
    raise SystemExit(main())

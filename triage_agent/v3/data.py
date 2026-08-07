"""Load v3 three-layer scenario data (case/gold/metadata).

Provides unified interface to load consultation scenarios split across:
- cases.jsonl: patient profile, facts, interaction rules
- gold.jsonl: diagnosis, triage, evidence requirements (evaluator only)
- metadata.jsonl: source, license, split, counterfactual info
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .schemas import assert_valid_case, assert_valid_gold, assert_valid_metadata


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_V3_DATA_DIR = ROOT / "outputs/triage_agent/v3_three_layer"


@dataclass(frozen=True)
class ConsultationScenario:
    """Complete scenario with case/gold/metadata."""

    scenario_id: str
    case: dict[str, Any]
    gold: dict[str, Any]
    metadata: dict[str, Any]

    def __post_init__(self):
        """Validate consistency across layers."""
        assert self.case["scenario_id"] == self.scenario_id
        assert self.gold["scenario_id"] == self.scenario_id
        assert self.metadata["scenario_id"] == self.scenario_id


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read and parse JSONL file."""
    if not path.exists():
        raise FileNotFoundError(f"file does not exist: {path}")

    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue

            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSON at {path}:{line_num}: {exc}") from exc

            rows.append(row)

    return rows


def load_scenario_split(
    split: str,
    *,
    data_dir: Path = DEFAULT_V3_DATA_DIR,
    validate: bool = True,
    load_gold: bool = True,
) -> list[ConsultationScenario]:
    """Load consultation scenarios for a split.

    Args:
        split: One of 'train', 'dev', 'test'
        data_dir: Root directory containing split subdirectories
        validate: If True, validate all records against schemas
        load_gold: If False, skip loading gold layer (for policy training)

    Returns:
        List of ConsultationScenario objects

    Raises:
        FileNotFoundError: If required files don't exist
        ValueError: If data is invalid or inconsistent
    """
    if split not in {"train", "dev", "test"}:
        raise ValueError(f"unsupported split: {split}")

    split_dir = data_dir / split
    if not split_dir.exists():
        raise FileNotFoundError(f"split directory does not exist: {split_dir}")

    # Load all three layers
    cases = _read_jsonl(split_dir / "cases.jsonl")
    metadatas = _read_jsonl(split_dir / "metadata.jsonl")

    if load_gold:
        golds = _read_jsonl(split_dir / "gold.jsonl")
    else:
        # Create stub gold records for policy training
        golds = [{"scenario_id": case["scenario_id"], "schema_version": "consultation-gold-v1"} for case in cases]

    # Validate lengths match
    if len(cases) != len(metadatas):
        raise ValueError(f"case/metadata count mismatch: {len(cases)} vs {len(metadatas)}")
    if load_gold and len(cases) != len(golds):
        raise ValueError(f"case/gold count mismatch: {len(cases)} vs {len(golds)}")

    # Validate schemas
    if validate:
        for i, case in enumerate(cases):
            try:
                assert_valid_case(case)
            except Exception as exc:
                raise ValueError(f"invalid case at line {i+1}: {exc}") from exc

        if load_gold:
            for i, gold in enumerate(golds):
                try:
                    assert_valid_gold(gold)
                except Exception as exc:
                    raise ValueError(f"invalid gold at line {i+1}: {exc}") from exc

        for i, metadata in enumerate(metadatas):
            try:
                assert_valid_metadata(metadata)
            except Exception as exc:
                raise ValueError(f"invalid metadata at line {i+1}: {exc}") from exc

    # Validate scenario_id alignment
    for i, (case, gold, metadata) in enumerate(zip(cases, golds, metadatas)):
        case_id = case.get("scenario_id")
        gold_id = gold.get("scenario_id")
        meta_id = metadata.get("scenario_id")

        if case_id != gold_id or case_id != meta_id:
            raise ValueError(
                f"scenario_id mismatch at line {i+1}: "
                f"case={case_id}, gold={gold_id}, metadata={meta_id}"
            )

    # Validate split consistency
    for i, metadata in enumerate(metadatas):
        if metadata.get("split") != split:
            raise ValueError(
                f"metadata at line {i+1} has split={metadata.get('split')}, expected {split}"
            )

    # Build scenarios
    scenarios = [
        ConsultationScenario(
            scenario_id=case["scenario_id"],
            case=case,
            gold=gold,
            metadata=metadata,
        )
        for case, gold, metadata in zip(cases, golds, metadatas)
    ]

    return scenarios


def load_case_only(split: str, *, data_dir: Path = DEFAULT_V3_DATA_DIR) -> list[dict[str, Any]]:
    """Load only case layer (for policy training without answer leakage).

    Args:
        split: One of 'train', 'dev', 'test'
        data_dir: Root directory containing split subdirectories

    Returns:
        List of case dictionaries
    """
    split_dir = data_dir / split
    cases = _read_jsonl(split_dir / "cases.jsonl")

    for i, case in enumerate(cases):
        try:
            assert_valid_case(case)
        except Exception as exc:
            raise ValueError(f"invalid case at line {i+1}: {exc}") from exc

    return cases


def get_counterfactual_pairs(
    scenarios: list[ConsultationScenario],
) -> list[tuple[ConsultationScenario, ConsultationScenario]]:
    """Extract counterfactual pairs from scenario list.

    Args:
        scenarios: List of scenarios (typically from one split)

    Returns:
        List of (scenario_a, scenario_b) pairs where both belong to same case family

    Raises:
        ValueError: If counterfactual pairs are incomplete
    """
    by_id = {s.scenario_id: s for s in scenarios}
    pairs = []
    seen = set()

    for scenario in scenarios:
        if scenario.scenario_id in seen:
            continue

        paired_id = scenario.metadata.get("paired_scenario_id")
        if not paired_id:
            continue

        if paired_id not in by_id:
            raise ValueError(
                f"scenario {scenario.scenario_id} has paired_scenario_id={paired_id}, "
                f"but paired scenario not found in this split"
            )

        paired = by_id[paired_id]

        # Validate bidirectional pairing
        if paired.metadata.get("paired_scenario_id") != scenario.scenario_id:
            raise ValueError(
                f"counterfactual pairing inconsistent: "
                f"{scenario.scenario_id} -> {paired_id}, "
                f"but {paired_id} -> {paired.metadata.get('paired_scenario_id')}"
            )

        # Add pair (canonically order by scenario_id)
        if scenario.scenario_id < paired.scenario_id:
            pairs.append((scenario, paired))
        else:
            pairs.append((paired, scenario))

        seen.add(scenario.scenario_id)
        seen.add(paired_id)

    return pairs


def assert_no_answer_leakage_in_case(case: dict[str, Any]) -> None:
    """Verify that case layer doesn't contain evaluator-only information.

    Args:
        case: Case dictionary to check

    Raises:
        AssertionError: If case contains gold information
    """
    case_json = json.dumps(case, ensure_ascii=False)

    # Fields that should only exist in gold layer
    forbidden_fields = [
        "primary_diagnosis_id",
        "triage_label",
        "care_action",
        "care_timeframe",
        "medication_policy",
        "required_for_safe_triage",
        "minimum_safe_slots",
        "required_return_precautions",
    ]

    for field in forbidden_fields:
        assert field not in case_json, f"case contains gold field: {field}"

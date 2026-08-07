"""Load generated v3 scenario splits with review gates."""

from __future__ import annotations

import json
from collections import defaultdict
from datetime import date
from pathlib import Path
from typing import Any

from .schemas import assert_valid_scenario


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_V3_DATA_DIR = ROOT / "outputs/triage_agent/v3_silver"
APPROVED_REVIEW_STATUS = "clinically_reviewed_approved"


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"scenario split does not exist: {path}")
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSON at {path}:{line_number}: {exc}") from exc
            assert_valid_scenario(row)
            rows.append(row)
    return rows


def _assert_complete_families(rows: list[dict[str, Any]]) -> None:
    families: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_id = {row["scenario_id"]: row for row in rows}
    for row in rows:
        families[row["case_family_id"]].append(row)
    for family_id, members in families.items():
        if len(members) != 2:
            raise ValueError(f"{family_id}: expected exactly two scenarios")
        for member in members:
            pair = by_id.get(member.get("counterfactual_pair_id"))
            if pair is None or pair.get("counterfactual_pair_id") != member["scenario_id"]:
                raise ValueError(f"{family_id}: counterfactual pair is incomplete")


def has_complete_clinical_review(scenario: dict[str, Any]) -> bool:
    review = scenario.get("review", {})
    structurally_complete = (
        review.get("status") == APPROVED_REVIEW_STATUS
        and isinstance(review.get("reviewer_roles"), list)
        and "clinician" in review["reviewer_roles"]
        and isinstance(review.get("reviewed_at"), str)
        and len(review["reviewed_at"]) == 10
        and isinstance(review.get("review_notes"), str)
        and bool(review["review_notes"].strip())
    )
    if not structurally_complete:
        return False
    try:
        date.fromisoformat(review["reviewed_at"])
    except ValueError:
        return False
    return True


def load_scenario_split(
    split: str,
    *,
    data_dir: Path = DEFAULT_V3_DATA_DIR,
    allow_builtin_fallback: bool = False,
) -> list[dict[str, Any]]:
    if split not in {"train", "dev", "test"}:
        raise ValueError(f"unsupported split: {split}")
    path = data_dir / f"{split}.jsonl"
    if not path.exists() or not path.read_text(encoding="utf-8").strip():
        if allow_builtin_fallback:
            from .decision_families import build_all_scenarios

            return build_all_scenarios()
        raise FileNotFoundError(f"no {split} scenarios available at {path}")
    rows = _read_jsonl(path)
    if any(row.get("split") != split for row in rows):
        raise ValueError(f"{path}: scenario split metadata does not match {split}")
    _assert_complete_families(rows)
    if split == "test" and any(not has_complete_clinical_review(row) for row in rows):
        raise ValueError("formal test data contains scenarios without complete clinical approval")
    return rows

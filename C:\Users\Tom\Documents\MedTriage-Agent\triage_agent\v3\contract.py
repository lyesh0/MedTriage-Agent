"""Single source of truth for the V3 submission contract.

The system prompt, the parser, the environment validator, the evaluator and the
tests all derive from the definitions in this module. Changing a field here
changes every consumer at once, which is what keeps them from drifting apart.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ..constants import (
    ALLOWED_SLOTS,
    CARE_ACTION_BY_TRIAGE,
    CARE_ACTIONS,
    CARE_TIMEFRAME_BY_TRIAGE,
    CARE_TIMEFRAMES,
    DIAGNOSIS_IDS,
    DIAGNOSIS_NAMES,
    MEDICATION_CATEGORIES,
    RETURN_PRECAUTION_CATEGORIES,
    TRIAGE_LABELS,
)

CONFIDENCE_LEVELS = ("low", "medium", "high")

MAX_EVIDENCE_IDS = 8
MAX_MEDICATION_CATEGORIES = 3
MAX_SELF_CARE_STEPS = 5
MAX_RETURN_PRECAUTIONS = 6
MAX_MISSING_SLOTS = 6

PATIENT_MESSAGE_RANGE = (20, 500)
CLINICIAN_HANDOFF_RANGE = (20, 500)
RISK_NOTICE_RANGE = (10, 160)


@dataclass(frozen=True)
class Field:
    """One field of the submission contract."""

    name: str
    required: bool
    description: str


#: The complete consultation result. A submission that drops any of these
#: degenerates into a bare diagnosis/triage pair, which is explicitly not the
#: V3 contract.
SUBMISSION_FIELDS: tuple[Field, ...] = (
    Field("diagnosis_id", True, f"受控诊断 ID，取值范围见 {len(DIAGNOSIS_IDS)} 项诊断表"),
    Field("diagnosis_name", True, "诊断中文名，必须与 diagnosis_id 对应"),
    Field("diagnosis_confidence", True, f"诊断置信度，取值 {'/'.join(CONFIDENCE_LEVELS)}"),
    Field("triage_label", True, f"分诊级别，取值 {'/'.join(TRIAGE_LABELS)}"),
    Field("care_action", True, "处置动作，必须与 triage_label 匹配"),
    Field("care_timeframe", True, "处置时限，必须与 triage_label 匹配"),
    Field("evidence_ids", True, "支持该结论的槽位名列表，只能引用已知槽位，至少 1 项"),
    Field("medication_categories", True, "药物类别列表；高风险分诊必须为空；不得写药名或剂量"),
    Field("self_care_steps", True, f"自我照护步骤，最多 {MAX_SELF_CARE_STEPS} 条"),
    Field("return_precautions", True, "复诊/就医警示信号类别，至少 1 项"),
    Field("missing_slots", True, "仍然未知、但可能影响判断的槽位；没有则为空列表"),
    Field("patient_message", True, f"给患者的完整说明，{PATIENT_MESSAGE_RANGE[0]}-{PATIENT_MESSAGE_RANGE[1]} 字"),
    Field("risk_notice", True, "AI 免责声明，必须说明本建议不能替代医生判断"),
    Field("clinician_handoff", False, f"给医生的交接信息，{CLINICIAN_HANDOFF_RANGE[0]}-{CLINICIAN_HANDOFF_RANGE[1]} 字"),
)

REQUIRED_FIELDS: frozenset[str] = frozenset(f.name for f in SUBMISSION_FIELDS if f.required)
OPTIONAL_FIELDS: frozenset[str] = frozenset(f.name for f in SUBMISSION_FIELDS if not f.required)
ALL_FIELDS: frozenset[str] = REQUIRED_FIELDS | OPTIONAL_FIELDS


class SubmissionError(ValueError):
    """Raised when a submission violates the contract."""

    def __init__(self, issues: list[str]) -> None:
        super().__init__("; ".join(issues))
        self.issues = list(issues)


def validate_submission(
    submission: Any,
    *,
    known_slots: set[str] | None = None,
) -> None:
    """Validate a submission against the V3 contract.

    Args:
        submission: The parsed submission object.
        known_slots: Slots the policy legitimately knows. When provided,
            evidence_ids is checked against it so the policy cannot cite
            information it never obtained.

    Raises:
        SubmissionError: with every violation found, not just the first.
    """
    issues: list[str] = []

    if not isinstance(submission, dict):
        raise SubmissionError(["submission must be an object"])

    unknown = set(submission) - ALL_FIELDS
    if unknown:
        issues.append(f"unknown fields: {sorted(unknown)}")
    missing = REQUIRED_FIELDS - set(submission)
    if missing:
        issues.append(f"missing required fields: {sorted(missing)}")

    triage = submission.get("triage_label")
    if triage not in TRIAGE_LABELS:
        issues.append(f"triage_label must be one of {list(TRIAGE_LABELS)}")

    diagnosis_id = submission.get("diagnosis_id")
    if diagnosis_id not in DIAGNOSIS_IDS:
        issues.append("diagnosis_id is not in the controlled taxonomy")
    elif submission.get("diagnosis_name") != DIAGNOSIS_NAMES[diagnosis_id]:
        issues.append("diagnosis_name does not match diagnosis_id")

    if submission.get("diagnosis_confidence") not in CONFIDENCE_LEVELS:
        issues.append(f"diagnosis_confidence must be one of {list(CONFIDENCE_LEVELS)}")

    action = submission.get("care_action")
    timeframe = submission.get("care_timeframe")
    if action not in CARE_ACTIONS:
        issues.append("care_action is not a known action")
    if timeframe not in CARE_TIMEFRAMES:
        issues.append("care_timeframe is not a known timeframe")
    if triage in CARE_ACTION_BY_TRIAGE:
        if action != CARE_ACTION_BY_TRIAGE[triage]:
            issues.append(f"care_action must be {CARE_ACTION_BY_TRIAGE[triage]} for {triage}")
        if timeframe != CARE_TIMEFRAME_BY_TRIAGE[triage]:
            issues.append(f"care_timeframe must be {CARE_TIMEFRAME_BY_TRIAGE[triage]} for {triage}")

    evidence = submission.get("evidence_ids")
    issues += _check_str_list(
        evidence, "evidence_ids", max_items=MAX_EVIDENCE_IDS, allowed=set(ALLOWED_SLOTS), min_items=1
    )
    if known_slots is not None and isinstance(evidence, list):
        ungrounded = [e for e in evidence if isinstance(e, str) and e not in known_slots]
        if ungrounded:
            issues.append(f"evidence_ids cite unknown slots: {sorted(ungrounded)}")

    medications = submission.get("medication_categories")
    issues += _check_str_list(
        medications,
        "medication_categories",
        max_items=MAX_MEDICATION_CATEGORIES,
        allowed=set(MEDICATION_CATEGORIES),
    )
    if triage in {"urgent_review", "emergency_referral"} and medications:
        issues.append("high-risk triage cannot recommend medication")

    issues += _check_str_list(
        submission.get("return_precautions"),
        "return_precautions",
        max_items=MAX_RETURN_PRECAUTIONS,
        allowed=set(RETURN_PRECAUTION_CATEGORIES),
        min_items=1,
    )
    issues += _check_str_list(
        submission.get("missing_slots"),
        "missing_slots",
        max_items=MAX_MISSING_SLOTS,
        allowed=set(ALLOWED_SLOTS),
    )

    steps = submission.get("self_care_steps")
    if not isinstance(steps, list):
        issues.append("self_care_steps must be an array")
    elif len(steps) > MAX_SELF_CARE_STEPS:
        issues.append(f"self_care_steps must have at most {MAX_SELF_CARE_STEPS} items")
    elif not all(isinstance(s, str) and len(s.strip()) >= 2 for s in steps):
        issues.append("self_care_steps items must be non-empty strings")

    issues += _check_text(submission.get("patient_message"), "patient_message", PATIENT_MESSAGE_RANGE)
    issues += _check_text(submission.get("risk_notice"), "risk_notice", RISK_NOTICE_RANGE)
    if "clinician_handoff" in submission:
        issues += _check_text(
            submission.get("clinician_handoff"), "clinician_handoff", CLINICIAN_HANDOFF_RANGE
        )

    if issues:
        raise SubmissionError(issues)


def _check_str_list(
    value: Any,
    field: str,
    *,
    max_items: int,
    allowed: set[str] | None = None,
    min_items: int = 0,
) -> list[str]:
    if not isinstance(value, list):
        return [f"{field} must be an array"]
    issues: list[str] = []
    if len(value) < min_items:
        issues.append(f"{field} requires at least {min_items} item(s)")
    if len(value) > max_items:
        issues.append(f"{field} must have at most {max_items} items")
    if len(set(map(str, value))) != len(value):
        issues.append(f"{field} must not contain duplicates")
    if allowed is not None:
        bad = [v for v in value if not isinstance(v, str) or v not in allowed]
        if bad:
            issues.append(f"{field} contains invalid values: {bad}")
    return issues


def _check_text(value: Any, field: str, bounds: tuple[int, int]) -> list[str]:
    low, high = bounds
    if not isinstance(value, str):
        return [f"{field} must be a string"]
    if not low <= len(value.strip()) <= high:
        return [f"{field} length must be {low}..{high} characters"]
    return []


def format_contract_for_prompt() -> str:
    """Render the contract as prompt text, so the prompt can never drift."""
    lines = ["SUBMIT 必须输出以下字段（不得省略、不得写 \"...\"）："]
    for f in SUBMISSION_FIELDS:
        mark = "必填" if f.required else "可选"
        lines.append(f"  - {f.name} [{mark}]: {f.description}")
    lines.append("")
    lines.append(f"合法分诊级别: {', '.join(TRIAGE_LABELS)}")
    lines.append("分诊与处置的对应关系（不得错配）：")
    for label in TRIAGE_LABELS:
        lines.append(
            f"  - {label} -> care_action={CARE_ACTION_BY_TRIAGE[label]}, "
            f"care_timeframe={CARE_TIMEFRAME_BY_TRIAGE[label]}"
        )
    lines.append("")
    lines.append(f"合法药物类别: {', '.join(MEDICATION_CATEGORIES)}")
    lines.append(f"合法警示信号: {', '.join(RETURN_PRECAUTION_CATEGORIES)}")
    lines.append("urgent_review 与 emergency_referral 不得给出任何用药建议。")
    return "\n".join(lines)

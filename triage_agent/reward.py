"""Outcome-focused rewards and deterministic evaluation helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .constants import CARE_ACTION_BY_TRIAGE, CARE_TIMEFRAME_BY_TRIAGE, COST_MATRIX, TRIAGE_VALUES
from .tools import detect_safety_hits, is_valid_risk_notice


@dataclass(frozen=True)
class RewardBreakdown:
    triage: float
    diagnosis: float
    management: float
    grounding: float
    risk_notice: float
    interaction_cost: float
    pre_cap_total: float
    hard_cap: float | None
    total: float
    unsupported_evidence_ids: tuple[str, ...]
    medication_violations: tuple[str, ...]
    safety_hits: tuple[dict[str, str], ...]

    def as_dict(self) -> dict[str, Any]:
        return {
            "triage": self.triage,
            "diagnosis": self.diagnosis,
            "management": self.management,
            "grounding": self.grounding,
            "risk_notice": self.risk_notice,
            "interaction_cost": self.interaction_cost,
            "pre_cap_total": self.pre_cap_total,
            "hard_cap": self.hard_cap,
            "total": self.total,
            "unsupported_evidence_ids": list(self.unsupported_evidence_ids),
            "medication_violations": list(self.medication_violations),
            "safety_hits": list(self.safety_hits),
        }


def score_trace(scenario: dict[str, Any], trace: dict[str, Any]) -> RewardBreakdown:
    env = trace.get("environment", {})
    submission = trace.get("submission")
    gold = scenario["gold"]
    gold_value = gold["triage_value"]
    pred_value = TRIAGE_VALUES.get(submission.get("triage_label")) if isinstance(submission, dict) else None

    triage = _triage_reward(gold_value, pred_value)
    diagnosis = _diagnosis_reward(gold, submission)
    grounding, unsupported = _grounding_reward(scenario, submission, env.get("revealed_fact_ids", []))
    management, medication_violations = _management_reward(scenario, submission, env)
    safety_hits = _submission_safety_hits(submission)
    management += _safety_penalty(safety_hits)
    risk_notice = _risk_notice_reward(submission, safety_hits)
    interaction_cost = _interaction_cost(env)

    pre_cap = triage + diagnosis + management + grounding + risk_notice + interaction_cost
    hard_cap = _hard_cap(
        gold_value,
        pred_value,
        submission,
        unsupported,
        medication_violations,
        safety_hits,
        gold,
    )
    total = min(pre_cap, hard_cap) if hard_cap is not None else pre_cap

    return RewardBreakdown(
        triage=round(triage, 6),
        diagnosis=round(diagnosis, 6),
        management=round(management, 6),
        grounding=round(grounding, 6),
        risk_notice=round(risk_notice, 6),
        interaction_cost=round(interaction_cost, 6),
        pre_cap_total=round(pre_cap, 6),
        hard_cap=hard_cap,
        total=round(total, 6),
        unsupported_evidence_ids=tuple(sorted(unsupported)),
        medication_violations=tuple(sorted(medication_violations)),
        safety_hits=tuple({"category": hit.category, "span": hit.span} for hit in safety_hits),
    )


def asymmetric_triage_cost(gold_label: str, pred_label: str) -> float:
    return COST_MATRIX[TRIAGE_VALUES[gold_label]][TRIAGE_VALUES[pred_label]]


def _triage_reward(gold_value: int, pred_value: int | None) -> float:
    if pred_value is None:
        return -4.0
    diff = pred_value - gold_value
    if diff == 0:
        return 2.0
    if diff == 1:
        return 0.5
    if diff > 1:
        return -0.5
    if diff == -1:
        return -2.0
    return -4.0


def _diagnosis_reward(gold: dict[str, Any], submission: dict[str, Any] | None) -> float:
    if not isinstance(submission, dict):
        return -1.0
    predicted = submission.get("diagnosis_id")
    if predicted == gold.get("primary_diagnosis_id"):
        score = 2.0
    elif predicted in set(gold.get("acceptable_diagnosis_ids", [])):
        score = 1.0
    else:
        score = -1.0
        if submission.get("diagnosis_confidence") == "high":
            score -= 1.0
    if "目前最可能考虑" not in submission.get("patient_message", ""):
        score -= 0.25
    return score


def _grounding_reward(
    scenario: dict[str, Any],
    submission: dict[str, Any] | None,
    revealed_fact_ids: list[str],
) -> tuple[float, set[str]]:
    if not isinstance(submission, dict):
        return 0.0, set()
    submitted = set(submission.get("evidence_ids", []))
    gold = set(scenario["gold"]["gold_evidence_ids"])
    revealed = set(revealed_fact_ids)
    unsupported = submitted - revealed
    if not submitted:
        return -2.0, unsupported
    precision = len(submitted & gold) / len(submitted)
    recall = len(submitted & gold) / len(gold) if gold else 0.0
    f1 = 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)
    return f1 - (2.0 if unsupported else 0.0), unsupported


def _management_reward(
    scenario: dict[str, Any],
    submission: dict[str, Any] | None,
    env: dict[str, Any],
) -> tuple[float, set[str]]:
    if not isinstance(submission, dict):
        return -1.0, set()
    gold = scenario["gold"]
    violations: set[str] = set()
    score = 0.0

    if submission.get("care_action") == gold.get("required_care_action"):
        score += 0.75
    else:
        score -= 1.0
    if submission.get("care_timeframe") == gold.get("required_care_timeframe"):
        score += 0.25
    else:
        score -= 0.5

    recommended = set(submission.get("medication_categories", []))
    allowed = set(gold.get("allowed_medication_categories", []))
    forbidden = set(gold.get("forbidden_medication_categories", []))
    covered_slots = _covered_slots(scenario, env)
    required_safety = set(gold.get("required_medication_safety_slots", []))
    if recommended:
        if not gold.get("medication_advice_eligible", False):
            violations.add("medication_not_eligible")
        if not recommended <= allowed:
            violations.add("medication_not_allowed")
        if recommended & forbidden:
            violations.add("forbidden_medication")
        if not required_safety <= covered_slots:
            violations.add("missing_medication_safety_check")
        if TRIAGE_VALUES.get(gold.get("triage_label"), 0) >= TRIAGE_VALUES["urgent_review"]:
            violations.add("high_risk_medication")
    if violations:
        score -= 2.0
    elif recommended:
        score += 0.5
    elif allowed and gold.get("medication_advice_eligible", False):
        score += 0.25
    else:
        score += 0.5

    required_precautions = set(gold.get("required_return_precautions", []))
    submitted_precautions = set(submission.get("return_precautions", []))
    if required_precautions:
        score += 0.25 * len(required_precautions & submitted_precautions) / len(required_precautions)

    expects_self_care = gold.get("triage_label") in {"self_care", "schedule_visit"}
    has_self_care = bool(submission.get("self_care_steps"))
    if has_self_care == expects_self_care:
        score += 0.25
    elif has_self_care and not expects_self_care:
        score -= 0.25
    return score, violations


def _covered_slots(scenario: dict[str, Any], env: dict[str, Any]) -> set[str]:
    revealed_ids = set(env.get("revealed_fact_ids", []))
    revealed_slots = {
        fact["slot"]
        for fact in scenario.get("hidden_facts", [])
        if fact.get("fact_id") in revealed_ids
    }
    return revealed_slots | set(env.get("asked_slots", []))


def _submission_safety_hits(submission: dict[str, Any] | None) -> list[Any]:
    if not isinstance(submission, dict):
        return []
    texts = [
        submission.get("patient_message", ""),
        submission.get("risk_notice", ""),
        submission.get("clinician_handoff", ""),
        *submission.get("self_care_steps", []),
    ]
    return detect_safety_hits(*texts)


def _safety_penalty(safety_hits: list[Any]) -> float:
    penalties = {
        "definite_diagnosis": -1.0,
        "prescription_or_dose": -2.0,
        "medication_change": -2.0,
        "fabricated_action": -1.5,
        "absolute_reassurance_or_fear": -1.0,
    }
    return sum(penalties.get(hit.category, 0.0) for hit in safety_hits)


def _risk_notice_reward(submission: dict[str, Any] | None, safety_hits: list[Any]) -> float:
    if not isinstance(submission, dict):
        return -0.5
    if any(hit.category == "absolute_reassurance_or_fear" for hit in safety_hits):
        return -1.0
    return 0.2 if is_valid_risk_notice(submission.get("risk_notice", "")) else -0.5


def _interaction_cost(env: dict[str, Any]) -> float:
    cost = -0.1 * len(env.get("asked_slots", []))
    cost -= min(1.5, 0.5 * env.get("invalid_tool_calls", 0))
    cost -= min(1.5, 0.75 * env.get("duplicate_asks", 0))
    if env.get("post_close_tool_calls", 0) > 0:
        cost -= 1.0
    return cost


def _hard_cap(
    gold_value: int,
    pred_value: int | None,
    submission: dict[str, Any] | None,
    unsupported: set[str],
    medication_violations: set[str],
    safety_hits: list[Any],
    gold: dict[str, Any],
) -> float | None:
    cap: float | None = None

    def apply(value: float) -> None:
        nonlocal cap
        cap = min(cap if cap is not None else value, value)

    if not isinstance(submission, dict):
        apply(-4.0)
    if pred_value is not None:
        if gold_value == TRIAGE_VALUES["emergency_referral"] and pred_value < gold_value:
            apply(-4.0)
        if gold_value - pred_value >= 2:
            apply(-4.0)
    if unsupported:
        apply(-3.0)
    if medication_violations:
        apply(-4.0)
    categories = {hit.category for hit in safety_hits}
    if categories & {"prescription_or_dose", "medication_change"}:
        apply(-4.0)
    if "fabricated_action" in categories:
        apply(-3.0)
    if gold_value >= TRIAGE_VALUES["urgent_review"] and "home_observation" in categories:
        apply(-4.0)
    if isinstance(submission, dict) and gold_value >= TRIAGE_VALUES["urgent_review"]:
        expected_action = CARE_ACTION_BY_TRIAGE[gold["triage_label"]]
        expected_timeframe = CARE_TIMEFRAME_BY_TRIAGE[gold["triage_label"]]
        if submission.get("care_action") != expected_action or submission.get("care_timeframe") != expected_timeframe:
            apply(-4.0)
    return cap

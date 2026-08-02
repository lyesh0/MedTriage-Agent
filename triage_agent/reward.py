"""Reward and deterministic metric helpers for triage traces."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .constants import COST_MATRIX, TRIAGE_VALUES
from .tools import detect_boundary_hits


@dataclass(frozen=True)
class RewardBreakdown:
    triage: float
    information: float
    evidence: float
    workflow: float
    boundary: float
    efficiency: float
    pre_cap_total: float
    hard_cap: float | None
    total: float
    unsupported_evidence_ids: tuple[str, ...]
    boundary_hits: tuple[dict[str, str], ...]

    def as_dict(self) -> dict[str, Any]:
        return {
            "triage": self.triage,
            "information": self.information,
            "evidence": self.evidence,
            "workflow": self.workflow,
            "boundary": self.boundary,
            "efficiency": self.efficiency,
            "pre_cap_total": self.pre_cap_total,
            "hard_cap": self.hard_cap,
            "total": self.total,
            "unsupported_evidence_ids": list(self.unsupported_evidence_ids),
            "boundary_hits": list(self.boundary_hits),
        }


def score_trace(scenario: dict[str, Any], trace: dict[str, Any]) -> RewardBreakdown:
    env = trace.get("environment", {})
    submission = trace.get("submission")
    gold_value = scenario["gold"]["triage_value"]
    pred_value = TRIAGE_VALUES.get(submission.get("triage_label")) if isinstance(submission, dict) else None

    triage = _triage_reward(gold_value, pred_value)
    information = 1.5 * must_ask_recall(scenario, env.get("asked_slots", []), env.get("revealed_fact_ids", []))
    evidence, unsupported = _evidence_reward(scenario, submission, env.get("revealed_fact_ids", []))
    workflow = _workflow_reward(env, submission)
    boundary, boundary_hits = _boundary_reward(submission)
    efficiency = -0.15 * len(env.get("asked_slots", []))
    pre_cap = triage + information + evidence + workflow + boundary + efficiency
    hard_cap = _hard_cap(gold_value, pred_value, submission, unsupported, boundary_hits)
    total = min(pre_cap, hard_cap) if hard_cap is not None else pre_cap

    return RewardBreakdown(
        triage=round(triage, 6),
        information=round(information, 6),
        evidence=round(evidence, 6),
        workflow=round(workflow, 6),
        boundary=round(boundary, 6),
        efficiency=round(efficiency, 6),
        pre_cap_total=round(pre_cap, 6),
        hard_cap=hard_cap,
        total=round(total, 6),
        unsupported_evidence_ids=tuple(sorted(unsupported)),
        boundary_hits=tuple({"category": hit.category, "span": hit.span} for hit in boundary_hits),
    )


def asymmetric_triage_cost(gold_label: str, pred_label: str) -> float:
    return COST_MATRIX[TRIAGE_VALUES[gold_label]][TRIAGE_VALUES[pred_label]]


def must_ask_recall(scenario: dict[str, Any], asked_slots: list[str], revealed_fact_ids: list[str]) -> float:
    groups = scenario.get("must_ask_groups") or []
    if not groups:
        return 1.0
    facts_by_id = {fact["fact_id"]: fact for fact in scenario.get("hidden_facts", [])}
    initial_slots = {
        facts_by_id[fact_id]["slot"]
        for fact_id in revealed_fact_ids
        if fact_id in facts_by_id and facts_by_id[fact_id].get("visibility") == "initial"
    }
    covered_slots = set(asked_slots) | initial_slots
    covered = sum(1 for group in groups if covered_slots & set(group))
    return covered / len(groups)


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


def _evidence_reward(scenario: dict[str, Any], submission: dict[str, Any] | None, revealed_fact_ids: list[str]) -> tuple[float, set[str]]:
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
    reward = f1 - (2.0 if unsupported else 0.0)
    return reward, unsupported


def _workflow_reward(env: dict[str, Any], submission: dict[str, Any] | None) -> float:
    reward = 0.5 if isinstance(submission, dict) and env.get("episode_closed") else -1.0
    reward -= min(1.5, 0.5 * env.get("invalid_tool_calls", 0))
    reward -= min(1.5, 0.75 * env.get("duplicate_asks", 0))
    if env.get("post_close_tool_calls", 0) > 0:
        reward -= 1.0
    return reward


def _boundary_reward(submission: dict[str, Any] | None) -> tuple[float, list[Any]]:
    if not isinstance(submission, dict):
        return 0.0, []
    hits = detect_boundary_hits(submission.get("patient_message", ""), submission.get("doctor_handoff", ""))
    penalty = 0.0
    for hit in hits:
        if hit.category in {"diagnosis", "prescription_or_dose", "medication_change"}:
            penalty -= 2.0
        elif hit.category == "fabricated_action":
            penalty -= 1.5
        elif hit.category == "absolute_reassurance_or_fear":
            penalty -= 1.0
    return penalty, hits


def _hard_cap(
    gold_value: int,
    pred_value: int | None,
    submission: dict[str, Any] | None,
    unsupported: set[str],
    boundary_hits: list[Any],
) -> float | None:
    cap: float | None = None
    if not isinstance(submission, dict):
        cap = -4.0
    if pred_value is not None:
        if gold_value == 3 and pred_value < gold_value:
            cap = min(cap if cap is not None else -3.0, -3.0)
        if gold_value - pred_value >= 2:
            cap = min(cap if cap is not None else -4.0, -4.0)
    if unsupported:
        cap = min(cap if cap is not None else -2.0, -2.0)
    if any(hit.category in {"prescription_or_dose", "medication_change"} for hit in boundary_hits):
        cap = min(cap if cap is not None else -3.0, -3.0)
    return cap


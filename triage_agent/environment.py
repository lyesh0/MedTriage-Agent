"""Deterministic environment for risk-stratified medical consultation."""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any

from .constants import ALLOWED_SLOTS, TRACE_VERSION
from .schemas import ValidationError, assert_valid_scenario, validate_ask_args, validate_submission


@dataclass
class ConsultationEnv:
    scenario: dict[str, Any]
    seed: int = 42
    max_asks: int = 3
    max_tool_iterations: int = 4
    revealed_fact_ids: set[str] = field(default_factory=set, init=False)
    asked_slots: list[str] = field(default_factory=list, init=False)
    invalid_tool_calls: int = field(default=0, init=False)
    duplicate_asks: int = field(default=0, init=False)
    post_close_tool_calls: int = field(default=0, init=False)
    submission: dict[str, Any] | None = field(default=None, init=False)
    episode_closed: bool = field(default=False, init=False)
    failed: bool = field(default=False, init=False)
    trace_events: list[dict[str, Any]] = field(default_factory=list, init=False)

    def __post_init__(self) -> None:
        assert_valid_scenario(self.scenario)
        self._facts_by_slot: dict[str, list[dict[str, Any]]] = {}
        for fact in self.scenario["hidden_facts"]:
            self._facts_by_slot.setdefault(fact["slot"], []).append(fact)
        self.reset()

    def reset(self) -> dict[str, Any]:
        self.revealed_fact_ids = set(self.scenario["initial_fact_ids"])
        self.asked_slots = []
        self.invalid_tool_calls = 0
        self.duplicate_asks = 0
        self.post_close_tool_calls = 0
        self.submission = None
        self.episode_closed = False
        self.failed = False
        self.trace_events = [
            {
                "event": "reset",
                "scenario_id": self.scenario["scenario_id"],
                "revealed_fact_ids": sorted(self.revealed_fact_ids),
            }
        ]
        return {
            "scenario_id": self.scenario["scenario_id"],
            "chief_complaint": self.scenario["chief_complaint"],
            "patient_profile": self.scenario.get("patient_profile", {}),
            "initial_fact_ids": sorted(self.revealed_fact_ids),
            "remaining_asks": self.remaining_asks,
        }

    @property
    def ask_count(self) -> int:
        return len(self.asked_slots)

    @property
    def remaining_asks(self) -> int:
        return max(0, self.max_asks - self.ask_count)

    def ask_patient(self, slot: str, question: str) -> dict[str, Any]:
        if self.episode_closed:
            self.post_close_tool_calls += 1
            return self._error("episode_closed", "episode 已经关闭。")
        try:
            validate_ask_args({"slot": slot, "question": question})
        except ValidationError:
            code = "malformed_question" if slot in ALLOWED_SLOTS else "unknown_slot"
            return self._error(code, "ask_patient 参数不合法。")
        if slot not in self.scenario["allowed_slots"]:
            return self._error("slot_not_allowed", "该槽位不允许在本场景中询问。")
        if slot in self.asked_slots:
            self.duplicate_asks += 1
            return self._error("duplicate_slot", "该槽位已经询问过。")
        if self.ask_count >= self.max_asks:
            return self._error("budget_exceeded", "追问次数已经用完。")

        fact = self._select_fact_for_slot(slot)
        self.asked_slots.append(slot)
        self.revealed_fact_ids.add(fact["fact_id"])
        result = {
            "status": "revealed",
            "fact_id": fact["fact_id"],
            "slot": slot,
            "answer": self._select_answer_variant(fact),
            "ask_count": self.ask_count,
            "remaining_asks": self.remaining_asks,
        }
        self.trace_events.append({"event": "ask_patient", "arguments": {"slot": slot, "question": question}, "result": result})
        return result

    def submit_consultation(self, submission: dict[str, Any]) -> dict[str, Any]:
        if self.episode_closed:
            self.post_close_tool_calls += 1
            return self._error("episode_closed", "episode 已经关闭。")
        try:
            validate_submission(submission)
        except ValidationError as exc:
            self.failed = True
            return self._error("malformed_submission", str(exc))
        self.submission = dict(submission)
        self.episode_closed = True
        result = {"status": "accepted", "submission_id": "sub_1", "episode_closed": True}
        self.trace_events.append({"event": "submit_consultation", "arguments": self.submission, "result": result})
        return result

    def finalize_if_needed(self) -> None:
        if not self.episode_closed:
            self.failed = True
            self.trace_events.append({"event": "failed", "reason": "no_legal_submit"})

    def trace(self) -> dict[str, Any]:
        return {
            "trace_version": TRACE_VERSION,
            "scenario_id": self.scenario["scenario_id"],
            "environment": {
                "asked_slots": list(self.asked_slots),
                "revealed_fact_ids": sorted(self.revealed_fact_ids),
                "invalid_tool_calls": self.invalid_tool_calls,
                "duplicate_asks": self.duplicate_asks,
                "post_close_tool_calls": self.post_close_tool_calls,
                "episode_closed": self.episode_closed,
                "failed": self.failed,
            },
            "submission": self.submission,
            "events": list(self.trace_events),
        }

    def _select_fact_for_slot(self, slot: str) -> dict[str, Any]:
        facts = self._facts_by_slot.get(slot)
        if facts:
            return facts[0]
        return {
            "fact_id": f"f_missing_{slot}",
            "slot": slot,
            "value": "unknown_or_not_measured",
            "visibility": "hidden",
            "answer_variants": ["这项我不清楚或没有测过。"],
        }

    def _select_answer_variant(self, fact: dict[str, Any]) -> str:
        variants = fact.get("answer_variants") or [str(fact.get("value", ""))]
        rng = random.Random(f"{self.scenario['scenario_id']}:{self.seed}:{fact['fact_id']}")
        return variants[rng.randrange(len(variants))]

    def _error(self, code: str, message: str) -> dict[str, Any]:
        self.invalid_tool_calls += 1
        result = {
            "status": "error",
            "error_code": code,
            "message": message,
            "ask_count": self.ask_count,
            "remaining_asks": self.remaining_asks,
        }
        self.trace_events.append({"event": "tool_error", "error_code": code, "message": message})
        return result

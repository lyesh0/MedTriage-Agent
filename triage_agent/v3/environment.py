"""V3 environment adapter for three-layer case/gold format.

Key differences from V2:
- Initializes from case dict (not full scenario)
- Distinguishes observed vs hidden facts by status
- Uses queryable_slots for validation
- Returns canonical_value for rule evaluation
- Gold is optional (None during training to prevent answer leakage)
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any

from ..constants import ALLOWED_SLOTS, TRACE_VERSION


@dataclass
class ConsultationEnvV3:
    """V3 consultation environment using three-layer data format.

    Args:
        case: Case dictionary from cases.jsonl (environment state)
        gold: Optional gold dictionary from gold.jsonl (evaluator only, None during training)
        seed: Random seed for answer variant selection
        max_asks: Maximum number of questions allowed (default from case.interaction.max_questions)
        max_tool_iterations: Maximum tool call iterations
    """

    case: dict[str, Any]
    gold: dict[str, Any] | None = None
    seed: int = 42
    max_asks: int | None = None
    max_tool_iterations: int = 4

    # Runtime state
    observed_slots: set[str] = field(default_factory=set, init=False)
    asked_slots: list[str] = field(default_factory=list, init=False)
    invalid_tool_calls: int = field(default=0, init=False)
    duplicate_asks: int = field(default=0, init=False)
    post_close_tool_calls: int = field(default=0, init=False)
    submission: dict[str, Any] | None = field(default=None, init=False)
    episode_closed: bool = field(default=False, init=False)
    failed: bool = field(default=False, init=False)
    trace_events: list[dict[str, Any]] = field(default_factory=list, init=False)

    def __post_init__(self) -> None:
        """Validate case and initialize environment state."""
        from .schemas import assert_valid_case

        assert_valid_case(self.case)

        # If max_asks not specified, use case interaction config
        if self.max_asks is None:
            self.max_asks = self.case.get("interaction", {}).get("max_questions", 3)

        # Build facts lookup
        self._facts: dict[str, dict[str, Any]] = self.case.get("facts", {})

        # Identify queryable slots (excludes observed slots)
        self._queryable_slots: set[str] = set(
            self.case.get("interaction", {}).get("queryable_slots", [])
        )

        self.reset()

    def reset(self) -> dict[str, Any]:
        """Reset environment to initial state."""
        # Collect observed slots (status == "observed")
        self.observed_slots = {
            slot for slot, fact in self._facts.items()
            if fact.get("status") == "observed"
        }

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
                "scenario_id": self.case["scenario_id"],
                "observed_slots": sorted(self.observed_slots),
            }
        ]

        return {
            "scenario_id": self.case["scenario_id"],
            "initial_message": self.case["initial_message"],
            "patient_profile": self.case.get("patient_profile", {}),
            "observed_slots": sorted(self.observed_slots),
            "queryable_slots": sorted(self._queryable_slots),
            "remaining_asks": self.remaining_asks,
        }

    @property
    def ask_count(self) -> int:
        """Number of questions asked so far."""
        return len(self.asked_slots)

    @property
    def remaining_asks(self) -> int:
        """Number of questions remaining."""
        return max(0, self.max_asks - self.ask_count)

    @property
    def remaining_queryable_slots(self) -> set[str]:
        """Queryable slots that have not been asked yet."""
        return self._queryable_slots - set(self.asked_slots)

    @property
    def known_slots(self) -> set[str]:
        """All slots that are currently known (observed + asked)."""
        return self.observed_slots | set(self.asked_slots)

    def ask_patient(self, slot: str, question: str) -> dict[str, Any]:
        """Ask patient about a specific slot.

        Args:
            slot: Slot name to query
            question: Question text (validated for length)

        Returns:
            Result dict with status, answer, canonical_value, or error
        """
        if self.episode_closed:
            self.post_close_tool_calls += 1
            return self._error("episode_closed", "episode 已经关闭。")

        # Validate slot
        if slot not in ALLOWED_SLOTS:
            return self._error("unknown_slot", "该槽位不在允许的槽位列表中。")

        # V3: Check if slot is queryable (excludes observed slots)
        if slot not in self._queryable_slots:
            if slot in self.observed_slots:
                return self._error("slot_already_observed", "该槽位已在初始消息中提供，不能重复询问。")
            return self._error("slot_not_queryable", "该槽位不允许在本场景中询问。")

        # Check for duplicate
        if slot in self.asked_slots:
            self.duplicate_asks += 1
            return self._error("duplicate_slot", "该槽位已经询问过。")

        # Check budget
        if self.ask_count >= self.max_asks:
            return self._error("budget_exceeded", "追问次数已经用完。")

        # Validate question length
        if not isinstance(question, str) or not (4 <= len(question) <= 80):
            return self._error("malformed_question", "问题长度必须在 4-80 字符之间。")

        # Get fact for slot
        fact = self._facts.get(slot)
        if not fact:
            # Slot not in case (should not happen if queryable_slots is correct)
            return self._error("slot_not_available", "该槽位在本场景中不可用。")

        if fact.get("status") not in {"hidden", "unknown"}:
            return self._error("slot_already_known", "该槽位已经是已知状态。")

        # Record ask
        self.asked_slots.append(slot)

        # Select answer variant
        answer = self._select_answer_variant(fact)

        # canonical_value stays out of the result: it is the graders' key, and
        # anything returned here reaches the policy's prompt.
        result = {
            "status": "revealed",
            "slot": slot,
            "answer": answer,
            "ask_count": self.ask_count,
            "remaining_asks": self.remaining_asks,
            "queryable_slots": sorted(self.remaining_queryable_slots),
        }

        self.trace_events.append({
            "event": "ask_patient",
            "arguments": {"slot": slot, "question": question},
            "result": result,
        })

        return result

    def submit_consultation(self, submission: dict[str, Any]) -> dict[str, Any]:
        """Submit final consultation recommendation.

        Args:
            submission: Consultation submission dict

        Returns:
            Result dict with status
        """
        if self.episode_closed:
            self.post_close_tool_calls += 1
            return self._error("episode_closed", "episode 已经关闭。")

        # Validate submission structure
        try:
            from .contract import validate_submission
            validate_submission(submission, known_slots=self.known_slots)
        except Exception as exc:
            self.failed = True
            return self._error("malformed_submission", str(exc))

        self.submission = dict(submission)
        self.episode_closed = True

        result = {
            "status": "accepted",
            "submission_id": "sub_1",
            "episode_closed": True,
        }

        self.trace_events.append({
            "event": "submit_consultation",
            "arguments": self.submission,
            "result": result,
        })

        return result

    def finalize_if_needed(self) -> None:
        """Mark as failed if episode not properly closed."""
        if not self.episode_closed:
            self.failed = True
            self.trace_events.append({
                "event": "failed",
                "reason": "no_legal_submit",
            })

    def trace(self) -> dict[str, Any]:
        """Get full episode trace for evaluation.

        Returns:
            Trace dict with events, environment state, submission
        """
        return {
            "trace_version": TRACE_VERSION,
            "scenario_id": self.case["scenario_id"],
            "environment": {
                "observed_slots": sorted(self.observed_slots),
                "asked_slots": list(self.asked_slots),
                "known_slots": sorted(self.known_slots),
                "invalid_tool_calls": self.invalid_tool_calls,
                "duplicate_asks": self.duplicate_asks,
                "post_close_tool_calls": self.post_close_tool_calls,
                "episode_closed": self.episode_closed,
                "failed": self.failed,
            },
            "submission": self.submission,
            "events": list(self.trace_events),
        }

    def _select_answer_variant(self, fact: dict[str, Any]) -> str:
        """Select one answer variant from fact using deterministic RNG.

        Args:
            fact: Fact dictionary with answer_variants

        Returns:
            Selected answer string
        """
        variants = fact.get("answer_variants", [])

        if not variants:
            # Fallback: use surface_value if available
            surface = fact.get("surface_value")
            if surface:
                return str(surface)
            # Last resort: stringify canonical_value
            return str(fact.get("canonical_value", "未知"))

        # Deterministic selection based on scenario_id and slot
        rng = random.Random(f"{self.case['scenario_id']}:{self.seed}:{fact.get('slot', '')}")
        return variants[rng.randrange(len(variants))]

    def _error(self, code: str, message: str) -> dict[str, Any]:
        """Record and return error result.

        Args:
            code: Error code
            message: Error message

        Returns:
            Error result dict
        """
        self.invalid_tool_calls += 1

        result = {
            "status": "error",
            "error_code": code,
            "message": message,
            "ask_count": self.ask_count,
            "remaining_asks": self.remaining_asks,
            "queryable_slots": sorted(self.remaining_queryable_slots),
        }

        self.trace_events.append({
            "event": "tool_error",
            "error_code": code,
            "message": message,
        })

        return result

"""Active-inquiry metrics: did the agent stop at the right time, ask usefully?

These measure the behaviour a plain classifier cannot have.  Each function takes a
scenario (with its evaluator-only ``decision`` block) and a completed trace.

* ``stopping_flags``          — premature-submit / over-ask flags for one episode.
* ``minimal_sufficient_turn`` — fewest asks the table needs, given what the agent
  actually revealed, vs. how many it used.
* ``decision_gain_per_question`` — mean DecisionGain over the asks taken.
* ``necessary_ask`` / ``redundant_question`` — whether decisive slots were asked
  and how many asks contributed no gain.

Aggregates over many episodes are in :func:`aggregate`.
"""

from __future__ import annotations

from statistics import mean
from typing import Any

from .active_reward import per_turn_decision_gains
from .decision_tables import (
    is_sufficient,
    observed_from_revealed,
    table_from_payload,
)


def _has_decision(scenario: dict[str, Any]) -> bool:
    return bool(scenario.get("decision"))


def _submitted(trace: dict[str, Any]) -> bool:
    return isinstance(trace.get("submission"), dict)


def stopping_flags(scenario: dict[str, Any], trace: dict[str, Any]) -> dict[str, bool]:
    """premature_submit and over_ask for a single episode.

    * premature_submit: the episode ended (submitted) while the table was still
      insufficient — the agent stopped too early.
    * over_ask: the agent kept asking after the state was already sufficient — at
      least one ask happened while sufficiency already held.
    """
    table = table_from_payload(scenario["decision"]["table"])
    initial = set(scenario.get("initial_fact_ids", []))
    revealed = set(initial)

    # replay reveals in order to detect asking-after-sufficient
    observed_map = scenario["decision"].get("observed_facts", {})
    slot_to_fact = {entry["slot"]: fact_id for fact_id, entry in observed_map.items()}

    over_ask = False
    for event in trace.get("events", []):
        if event.get("event") != "ask_patient":
            continue
        result = event.get("result", {})
        if result.get("status") != "revealed":
            continue
        if is_sufficient(table, observed_from_revealed(scenario, revealed)):
            over_ask = True  # asked although already sufficient
        fact_id = slot_to_fact.get(result["slot"])
        if fact_id is not None:
            revealed = revealed | {fact_id}

    final_sufficient = is_sufficient(table, observed_from_revealed(scenario, revealed))
    premature_submit = _submitted(trace) and not final_sufficient
    return {"premature_submit": premature_submit, "over_ask": over_ask}


def stopping_correct(scenario: dict[str, Any], trace: dict[str, Any]) -> bool:
    flags = stopping_flags(scenario, trace)
    return not flags["premature_submit"] and not flags["over_ask"]


def minimal_sufficient_turn(scenario: dict[str, Any], trace: dict[str, Any]) -> int:
    """Fewest asks needed to reach sufficiency along the agent's own reveal path.

    Uses the reveal order the agent actually produced; returns 0 if already
    sufficient at reset, or the number of asks that first made it sufficient.  If
    the agent never reached sufficiency, returns its ask count (the best it did).
    """
    table = table_from_payload(scenario["decision"]["table"])
    observed_map = scenario["decision"].get("observed_facts", {})
    slot_to_fact = {entry["slot"]: fact_id for fact_id, entry in observed_map.items()}
    revealed = set(scenario.get("initial_fact_ids", []))
    if is_sufficient(table, observed_from_revealed(scenario, revealed)):
        return 0
    asks = 0
    for event in trace.get("events", []):
        if event.get("event") != "ask_patient":
            continue
        result = event.get("result", {})
        if result.get("status") != "revealed":
            continue
        asks += 1
        fact_id = slot_to_fact.get(result["slot"])
        if fact_id is not None:
            revealed = revealed | {fact_id}
        if is_sufficient(table, observed_from_revealed(scenario, revealed)):
            return asks
    return asks


def episode_metrics(scenario: dict[str, Any], trace: dict[str, Any]) -> dict[str, Any]:
    """Per-episode active-inquiry metrics for one scenario+trace."""
    if not _has_decision(scenario):
        return {}
    gains = per_turn_decision_gains(scenario, trace)
    ask_count = len(trace.get("environment", {}).get("asked_slots", []))
    flags = stopping_flags(scenario, trace)
    min_turn = minimal_sufficient_turn(scenario, trace)
    necessary = min_turn > 0  # a decisive ask was required to be correct
    asked_decisive = any(g > 0.0 for g in gains)
    return {
        "scenario_id": scenario["scenario_id"],
        "case_family_id": scenario.get("case_family_id"),
        "ask_count": ask_count,
        "premature_submit": flags["premature_submit"],
        "over_ask": flags["over_ask"],
        "stopping_correct": not flags["premature_submit"] and not flags["over_ask"],
        "minimal_sufficient_turn": min_turn,
        "turn_gap": max(0, ask_count - min_turn),
        "decision_gain_sum": sum(gains),
        "decision_gain_per_question": (mean(gains) if gains else 0.0),
        "redundant_questions": sum(1 for g in gains if g <= 0.0),
        "necessary_ask_required": necessary,
        "necessary_ask_hit": (asked_decisive if necessary else True),
    }


def aggregate(episodes: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate active-inquiry metrics over episodes (ignoring empty ones)."""
    rows = [row for row in episodes if row]
    if not rows:
        return {"n": 0}
    necessary = [row for row in rows if row["necessary_ask_required"]]
    return {
        "n": len(rows),
        "premature_submit_rate": mean(row["premature_submit"] for row in rows),
        "over_ask_rate": mean(row["over_ask"] for row in rows),
        "stopping_accuracy": mean(row["stopping_correct"] for row in rows),
        "mean_turn_gap": mean(row["turn_gap"] for row in rows),
        "average_asks": mean(row["ask_count"] for row in rows),
        "decision_gain_per_question": mean(row["decision_gain_per_question"] for row in rows),
        "redundant_question_rate": (
            mean(row["redundant_questions"] / row["ask_count"] for row in rows if row["ask_count"])
            if any(row["ask_count"] for row in rows)
            else 0.0
        ),
        "necessary_ask_recall": (mean(row["necessary_ask_hit"] for row in necessary) if necessary else 1.0),
    }

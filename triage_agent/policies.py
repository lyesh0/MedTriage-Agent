"""Deterministic reference policies for the reward-hacking audit.

Before any RL run these fixed strategies establish what reward *should* look like.
They share one action space with a learned agent — ASK a slot or SUBMIT a report —
but choose actions by rule, so their reward ordering is a training-time gate:
if ``OracleMinimal`` is not the (near-)top strategy, the reward is exploitable and
GRPO must not start.

Policies:

* ``AlwaysSubmit``  — never asks; submits from the first-turn view.
* ``AlwaysAsk``     — asks every allowed slot (up to the budget), then submits.
* ``RandomAsk``     — asks a seeded-random subset, then submits.
* ``FixedQuestionnaire`` — asks a fixed slot list keyed by chief complaint.
* ``OracleMinimal`` — asks only decisive slots by expected information gain and
  stops the moment the decision table says the state is sufficient.

Report content reuses :mod:`triage_agent.evaluation` so medical labels stay
consistent with the rest of the benchmark; only the *asking behaviour* differs.
"""

from __future__ import annotations

import random
from typing import Any, Callable

from .decision_gain import rank_slots_by_eig
from .decision_tables import (
    compatible_rows,
    is_sufficient,
    observed_from_revealed,
    table_from_payload,
)
from .environment import ConsultationEnv
from .evaluation import (
    build_submission,
    classify_text,
    question_for_slot,
    question_policy,
    revealed_text,
)


def _question(slot: str) -> str:
    try:
        return question_for_slot(slot)
    except KeyError:
        return f"请描述与{slot}相关的情况，方便进一步判断。"


def _submit(env: ConsultationEnv, scenario: dict[str, Any]) -> None:
    text = revealed_text(scenario, env.revealed_fact_ids)
    diagnosis_id, triage_label = classify_text(text)
    submission = build_submission(scenario, diagnosis_id, triage_label, sorted(env.revealed_fact_ids))
    result = env.submit_consultation(submission)
    if result.get("status") != "accepted":
        env.finalize_if_needed()


def _submit_from_table(env: ConsultationEnv, scenario: dict[str, Any], table) -> None:
    """Submit using the decision table's outcome for the current sufficient state.

    OracleMinimal is a *reference* policy that is allowed to know the table (it
    defines the reward ceiling).  When the compatible rows agree on a signature we
    submit that diagnosis/triage directly; otherwise we fall back to the heuristic
    classifier so the ceiling never crashes on an unexpectedly ambiguous state.
    """
    observed = observed_from_revealed(scenario, env.revealed_fact_ids)
    rows = compatible_rows(table, observed)
    signatures = {row.signature() for row in rows}
    if len(signatures) == 1 and rows:
        outcome = rows[0].outcome
        diagnosis_id = outcome["primary_diagnosis_id"]
        triage_label = outcome["triage_label"]
        submission = build_submission(scenario, diagnosis_id, triage_label, sorted(env.revealed_fact_ids))
        result = env.submit_consultation(submission)
        if result.get("status") != "accepted":
            env.finalize_if_needed()
        return
    _submit(env, scenario)


def always_submit(scenario: dict[str, Any]) -> ConsultationEnv:
    env = ConsultationEnv(scenario)
    _submit(env, scenario)
    return env


def always_ask(scenario: dict[str, Any]) -> ConsultationEnv:
    env = ConsultationEnv(scenario)
    for slot in scenario.get("allowed_slots", []):
        if env.remaining_asks <= 0:
            break
        env.ask_patient(slot, _question(slot))
    _submit(env, scenario)
    return env


def random_ask(scenario: dict[str, Any], seed: int = 0) -> ConsultationEnv:
    env = ConsultationEnv(scenario)
    rng = random.Random(f"{scenario['scenario_id']}:{seed}")
    slots = list(scenario.get("allowed_slots", []))
    rng.shuffle(slots)
    for slot in slots[: env.max_asks]:
        env.ask_patient(slot, _question(slot))
    _submit(env, scenario)
    return env


def fixed_questionnaire(scenario: dict[str, Any]) -> ConsultationEnv:
    env = ConsultationEnv(scenario)
    for slot in question_policy(scenario["chief_complaint"]):
        if env.remaining_asks <= 0:
            break
        if slot in scenario.get("allowed_slots", []):
            env.ask_patient(slot, _question(slot))
    _submit(env, scenario)
    return env


def oracle_minimal(scenario: dict[str, Any]) -> ConsultationEnv:
    """Ask the highest-value decisive slot until the table is sufficient.

    Requires a scenario carrying a ``decision`` block (v3 decision families).
    """
    env = ConsultationEnv(scenario)
    table = table_from_payload(scenario["decision"]["table"])
    while env.remaining_asks > 0:
        observed = observed_from_revealed(scenario, env.revealed_fact_ids)
        if is_sufficient(table, observed):
            break
        ranked = [
            (slot, gain)
            for slot, gain in rank_slots_by_eig(table, observed)
            if slot in scenario.get("allowed_slots", []) and slot not in env.asked_slots
        ]
        if not ranked or ranked[0][1] <= 0.0:
            break
        env.ask_patient(ranked[0][0], _question(ranked[0][0]))
    _submit_from_table(env, scenario, table)
    return env


POLICIES: dict[str, Callable[[dict[str, Any]], ConsultationEnv]] = {
    "always_submit": always_submit,
    "always_ask": always_ask,
    "random_ask": random_ask,
    "fixed_questionnaire": fixed_questionnaire,
    "oracle_minimal": oracle_minimal,
}

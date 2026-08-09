"""DecisionGain: how much a question reduces decision uncertainty.

DecisionGain is the deterministic process signal that lets L2 GRPO reward *useful*
questions without rewarding asking per se.  It is defined against a family
:class:`~triage_agent.decision_tables.DecisionTable`:

    DecisionGain(s_t, s_{t+1}) = H(Y | s_t) - H(Y | s_{t+1})

where ``Y`` is the outcome signature (diagnosis / triage / medication eligibility)
and ``H`` is the Shannon entropy of the outcome distribution over the rows still
compatible with the observed facts.

Properties enforced here (and asserted by tests):

* An irrelevant, duplicate, or invalid question reveals no new decisive fact and
  therefore has gain exactly 0.
* Gain is clamped to be non-negative.
* The total gain over a trajectory cannot exceed ``H(Y | s_0)`` — you cannot farm
  reward by asking forever.
* A sufficient state has entropy 0.

Uniform outcome prior: without a validated frequency prior over branches we treat
each compatible row as equally likely.  This is a modelling choice, documented so
it is not mistaken for a clinical probability.
"""

from __future__ import annotations

import math

from .decision_tables import DecisionTable, compatible_rows


def outcome_distribution(table: DecisionTable, observed: dict[str, str]) -> dict[tuple, float]:
    """Uniform distribution over the outcome signatures still compatible."""
    rows = compatible_rows(table, observed)
    if not rows:
        return {}
    weight = 1.0 / len(rows)
    dist: dict[tuple, float] = {}
    for row in rows:
        dist[row.signature()] = dist.get(row.signature(), 0.0) + weight
    return dist


def entropy(table: DecisionTable, observed: dict[str, str]) -> float:
    """Shannon entropy (nats) of the compatible-outcome distribution."""
    dist = outcome_distribution(table, observed)
    return -sum(p * math.log(p) for p in dist.values() if p > 0.0) or 0.0


def decision_gain(
    table: DecisionTable,
    observed_before: dict[str, str],
    observed_after: dict[str, str],
) -> float:
    """Non-negative entropy reduction between two observation states.

    Callers pass the *evaluator's* view of observed facts (slot -> canonical
    value), never model-visible text.  If ``observed_after`` adds nothing
    decisive the gain is 0.
    """
    before = entropy(table, observed_before)
    after = entropy(table, observed_after)
    return max(0.0, before - after)


def expected_decision_gain(table: DecisionTable, observed: dict[str, str], slot: str) -> float:
    """Expected gain from learning ``slot``, before the answer is known.

    Enumerates the distinct canonical values this table assigns to ``slot`` among
    currently-compatible rows, weights them by the uniform row prior, and returns
    the expected entropy reduction.  Asking a slot no compatible row constrains,
    or one already pinned to a single value, yields 0.
    """
    rows = compatible_rows(table, observed)
    if not rows:
        return 0.0
    values = [row.conditions[slot] for row in rows if slot in row.conditions]
    if len(set(values)) <= 1:
        # slot is irrelevant here, or all compatible rows agree on it already
        return 0.0
    before = entropy(table, observed)
    total_rows = len(rows)
    expected_after = 0.0
    for value in set(values):
        branch_prob = sum(1 for v in values if v == value) / total_rows
        after = entropy(table, {**observed, slot: value})
        expected_after += branch_prob * after
    return max(0.0, before - expected_after)


def rank_slots_by_eig(table: DecisionTable, observed: dict[str, str]) -> list[tuple[str, float]]:
    """Decisive slots ranked by expected information gain, highest first."""
    scored = [
        (slot, expected_decision_gain(table, observed, slot))
        for slot in table.decisive_slots
        if slot not in observed
    ]
    return sorted(scored, key=lambda item: item[1], reverse=True)

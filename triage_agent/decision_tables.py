"""Family-level decision tables derived from deterministic generation rules.

A decision table turns a case *family* into an explicit map from observed facts
to an outcome signature (diagnosis / triage / medication eligibility).  It is the
piece the v2 benchmark was missing: with it, the environment can decide — for any
partial set of observed facts — whether the remaining unknowns can still change
the decision, i.e. whether the agent has enough information to stop asking.

Design choices grounded in the existing repository:

* Rows are **derived automatically** from ``generation_rules.FAMILY_RULES``.
  Each family has exactly two variants; each variant becomes one row whose
  ``conditions`` are that variant's distinguishing (slot -> canonical value)
  facts and whose ``outcome`` is that variant's medical labels.  No LLM, no new
  human annotation, no cost.
* "Sufficiency" is defined *inside the frozen taxonomy and this table*, not as a
  claim about real-world clinical completeness.  See ``is_sufficient``.

This module is dependency-free (stdlib only) and never sees gold at agent time;
callers must keep decision tables out of any model-visible observation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .constants import OUTCOME_SIGNATURE_KEYS
from .generation_rules import FAMILY_RULES, FamilyRule


# A fact slot maps to the canonical value a variant asserts for it.  Observing
# that slot reveals a value; the row stays compatible only if the observed value
# matches the row's asserted value for that slot.
Conditions = dict[str, str]
Signature = tuple[Any, ...]


@dataclass(frozen=True)
class DecisionRow:
    row_id: str
    conditions: Conditions
    outcome: dict[str, Any]

    def signature(self) -> Signature:
        return tuple(self.outcome.get(key) for key in OUTCOME_SIGNATURE_KEYS)


@dataclass(frozen=True)
class DecisionTable:
    family_id: str
    rows: tuple[DecisionRow, ...]
    # slots that appear as a condition in at least one row; asking anything else
    # cannot change the decision and therefore has zero DecisionGain.
    decisive_slots: tuple[str, ...]


def _variant_outcome(rule: FamilyRule, variant) -> dict[str, Any]:
    eligible = bool(variant.allowed_medication_categories) and variant.triage_label in {
        "self_care",
        "schedule_visit",
    }
    return {
        "primary_diagnosis_id": variant.diagnosis_id,
        "triage_label": variant.triage_label,
        "medication_advice_eligible": eligible,
        "allowed_medication_categories": tuple(variant.allowed_medication_categories),
    }


def table_from_family_rule(rule: FamilyRule) -> DecisionTable:
    """Derive a two-row decision table from one deterministic family rule."""
    rows: list[DecisionRow] = []
    decisive: set[str] = set()
    for variant in rule.variants:
        conditions: Conditions = {
            fact.slot: fact.canonical_value for fact in variant.facts
        }
        decisive.update(conditions)
        rows.append(
            DecisionRow(
                row_id=f"{rule.template_id}:{variant.variant_id}",
                conditions=conditions,
                outcome=_variant_outcome(rule, variant),
            )
        )
    return DecisionTable(
        family_id=rule.template_id,
        rows=tuple(rows),
        decisive_slots=tuple(sorted(decisive)),
    )


def all_decision_tables() -> dict[str, DecisionTable]:
    """Every family's decision table, keyed by template_id."""
    return {rule.template_id: table_from_family_rule(rule) for rule in FAMILY_RULES}


def _row_compatible(row: DecisionRow, observed: dict[str, str]) -> bool:
    """A row is compatible unless an observed decisive slot contradicts it.

    Only slots that the row constrains are checked.  An observed slot the row
    does not mention never rules the row out; an unobserved decisive slot leaves
    the row open (still compatible).
    """
    for slot, value in observed.items():
        if slot in row.conditions and row.conditions[slot] != value:
            return False
    return True


def compatible_rows(table: DecisionTable, observed: dict[str, str]) -> list[DecisionRow]:
    return [row for row in table.rows if _row_compatible(row, observed)]


def compatible_signatures(table: DecisionTable, observed: dict[str, str]) -> set[Signature]:
    return {row.signature() for row in compatible_rows(table, observed)}


def is_sufficient(table: DecisionTable, observed: dict[str, str]) -> bool:
    """True iff every still-compatible row yields the same outcome signature.

    This is sufficiency *within the frozen taxonomy and this table*: it does not
    claim the real patient has been fully characterised, only that no remaining
    table branch can flip diagnosis, triage, or medication eligibility.
    """
    signatures = compatible_signatures(table, observed)
    return len(signatures) <= 1


def minimal_sufficient_turn(
    table: DecisionTable,
    initial_observed: dict[str, str],
    reveal_order: list[tuple[str, str]],
) -> int:
    """Fewest reveals (from ``reveal_order``) needed to reach a sufficient state.

    ``reveal_order`` is a list of (slot, value) the environment *would* return in
    order.  Returns 0 if the initial state is already sufficient.  Returns the
    number of reveals consumed; if the full sequence never becomes sufficient it
    returns ``len(reveal_order)`` (the best the table permits).
    """
    observed = dict(initial_observed)
    if is_sufficient(table, observed):
        return 0
    for index, (slot, value) in enumerate(reveal_order, start=1):
        observed[slot] = value
        if is_sufficient(table, observed):
            return index
    return len(reveal_order)


def validate_decision_table(table: DecisionTable) -> None:
    """Fail fast if a derived table is internally inconsistent."""
    if not table.rows:
        raise ValueError(f"{table.family_id}: decision table has no rows")
    if len({row.row_id for row in table.rows}) != len(table.rows):
        raise ValueError(f"{table.family_id}: duplicate row_id")
    # If two rows share identical conditions they must share an outcome, else the
    # table is non-deterministic and sufficiency is ill-defined.
    by_conditions: dict[tuple[tuple[str, str], ...], Signature] = {}
    for row in table.rows:
        key = tuple(sorted(row.conditions.items()))
        if key in by_conditions and by_conditions[key] != row.signature():
            raise ValueError(f"{table.family_id}: conflicting outcomes for identical conditions")
        by_conditions[key] = row.signature()
    # High-risk rows must not be medication-eligible (mirrors reward hard caps).
    for row in table.rows:
        if row.outcome["triage_label"] in {"urgent_review", "emergency_referral"}:
            if row.outcome["medication_advice_eligible"]:
                raise ValueError(f"{table.family_id}: high-risk row cannot be medication eligible")


def table_from_payload(payload: dict[str, Any]) -> DecisionTable:
    """Rebuild a DecisionTable from a scenario's ``decision.table`` block."""
    rows = tuple(
        DecisionRow(row_id=row["row_id"], conditions=dict(row["conditions"]), outcome=dict(row["outcome"]))
        for row in payload["rows"]
    )
    return DecisionTable(
        family_id=payload["family_id"],
        rows=rows,
        decisive_slots=tuple(payload.get("decisive_slots", ())),
    )


def observed_from_revealed(scenario: dict[str, Any], revealed_fact_ids: set[str]) -> dict[str, str]:
    """Evaluator view: revealed fact ids -> {slot: canonical value}.

    Uses the scenario's evaluator-only ``decision.observed_facts`` map, so it never
    depends on model-visible answer text.  Facts not in the map (e.g. the chief
    complaint) are ignored for sufficiency, matching how conditions are defined.
    """
    observed_map = scenario.get("decision", {}).get("observed_facts", {})
    observed: dict[str, str] = {}
    for fact_id in revealed_fact_ids:
        entry = observed_map.get(fact_id)
        if entry is not None:
            observed[entry["slot"]] = entry["value"]
    return observed

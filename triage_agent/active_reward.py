"""L2 DecisionGain-shaped reward for multi-turn GRPO.

This is the reward function a GRPO trainer calls per rollout.  It does **not**
train anything; it turns a completed episode trace into a scalar reward with a
dense, bounded process term so that useful questions get credit while asking per
se does not.

    R = R_final
      + beta * min( sum_t DecisionGain_t , H(Y | s_0) )    # bounded process bonus
      - lambda_ask   * N_ask
      - mu_invalid   * N_invalid

Design invariants (asserted by tests):

* ``R_final`` is the existing outcome reward from :func:`triage_agent.reward.score_trace`,
  including all safety hard caps.
* The process bonus is capped at ``H(Y | s_0)`` (total available uncertainty), so
  no amount of asking can farm reward.
* The process bonus may **never** lift a hard-capped trajectory above its cap:
  if ``score_trace`` returned a hard cap, the shaped reward is re-clamped to that
  cap.  A dangerous triage or medication violation cannot be paid off by asking
  good questions.
* ``N_ask`` here is the interaction count already priced into ``R_final`` via the
  environment's interaction cost; ``lambda_ask``/``mu_invalid`` default to 0 so we
  do not double-charge.  They are exposed for ablations.

The reward reconstructs per-turn DecisionGain from the trace's ordered ask events
and the scenario's evaluator-only decision block; it never reads model-visible
text and never needs gold at the agent's side.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .decision_gain import decision_gain, entropy
from .decision_tables import observed_from_revealed, table_from_payload
from .reward import RewardBreakdown, score_trace


@dataclass(frozen=True)
class ShapedReward:
    final: float                 # R_final from score_trace (already hard-capped)
    process_bonus: float         # capped beta * sum DecisionGain
    ask_penalty: float           # -lambda_ask * N_ask (0 by default)
    invalid_penalty: float       # -mu_invalid * N_invalid (0 by default)
    total: float
    hard_cap: float | None
    decision_gain_sum: float     # raw sum of per-turn gains (uncapped)
    per_turn_gain: tuple[float, ...]
    initial_entropy: float

    def as_dict(self) -> dict[str, Any]:
        return {
            "final": self.final,
            "process_bonus": self.process_bonus,
            "ask_penalty": self.ask_penalty,
            "invalid_penalty": self.invalid_penalty,
            "total": self.total,
            "hard_cap": self.hard_cap,
            "decision_gain_sum": self.decision_gain_sum,
            "per_turn_gain": list(self.per_turn_gain),
            "initial_entropy": self.initial_entropy,
        }


def _asked_slot_sequence(trace: dict[str, Any]) -> list[str]:
    """Ordered list of slots that were successfully revealed, from trace events."""
    slots: list[str] = []
    for event in trace.get("events", []):
        if event.get("event") == "ask_patient":
            result = event.get("result", {})
            if result.get("status") == "revealed":
                slots.append(result["slot"])
    return slots


def per_turn_decision_gains(scenario: dict[str, Any], trace: dict[str, Any]) -> list[float]:
    """Reconstruct DecisionGain for each successful ask, in order.

    Returns an empty list for scenarios without a decision block (e.g. legacy v2
    smoke), so this reward degrades gracefully to outcome-only there.
    """
    decision = scenario.get("decision")
    if not decision:
        return []
    table = table_from_payload(decision["table"])
    observed_map = decision.get("observed_facts", {})
    slot_to_fact = {entry["slot"]: fact_id for fact_id, entry in observed_map.items()}

    initial_ids = set(scenario.get("initial_fact_ids", []))
    revealed = set(initial_ids)
    observed_before = observed_from_revealed(scenario, revealed)
    gains: list[float] = []
    for slot in _asked_slot_sequence(trace):
        fact_id = slot_to_fact.get(slot)
        if fact_id is not None:
            revealed = revealed | {fact_id}
        observed_after = observed_from_revealed(scenario, revealed)
        gains.append(decision_gain(table, observed_before, observed_after))
        observed_before = observed_after
    return gains


def shaped_reward(
    scenario: dict[str, Any],
    trace: dict[str, Any],
    *,
    beta: float = 0.5,
    lambda_ask: float = 0.0,
    mu_invalid: float = 0.0,
    process_bonus_cap: float | None = 1.0,
    base: RewardBreakdown | None = None,
) -> ShapedReward:
    """Compute the L2 shaped reward for one episode.

    ``process_bonus_cap`` is an absolute ceiling on the (already H0-bounded) bonus,
    defending against a pathological table with very high entropy dominating the
    outcome term.  Set to ``None`` to rely on the H0 bound alone.
    """
    base = base if base is not None else score_trace(scenario, trace)

    gains = per_turn_decision_gains(scenario, trace)
    gain_sum = sum(gains)

    decision = scenario.get("decision")
    if decision:
        table = table_from_payload(decision["table"])
        h0 = entropy(table, observed_from_revealed(scenario, set(scenario.get("initial_fact_ids", []))))
    else:
        h0 = 0.0

    bounded = min(gain_sum, h0)
    process_bonus = beta * bounded
    if process_bonus_cap is not None:
        process_bonus = min(process_bonus, process_bonus_cap)

    env = trace.get("environment", {})
    n_ask = len(env.get("asked_slots", []))
    n_invalid = int(env.get("invalid_tool_calls", 0)) + int(env.get("duplicate_asks", 0))
    ask_penalty = -lambda_ask * n_ask
    invalid_penalty = -mu_invalid * n_invalid

    total = base.total + process_bonus + ask_penalty + invalid_penalty

    # Hard caps are inviolable: a shaped bonus can never lift a capped trajectory
    # above its cap.  Penalties may still lower it further.
    if base.hard_cap is not None:
        total = min(total, base.hard_cap)

    return ShapedReward(
        final=base.total,
        process_bonus=round(process_bonus, 6),
        ask_penalty=round(ask_penalty, 6),
        invalid_penalty=round(invalid_penalty, 6),
        total=round(total, 6),
        hard_cap=base.hard_cap,
        decision_gain_sum=round(gain_sum, 6),
        per_turn_gain=tuple(round(gain, 6) for gain in gains),
        initial_entropy=round(h0, 6),
    )

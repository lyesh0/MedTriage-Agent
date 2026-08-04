"""Tests for the v3 active-inquiry foundation: decision tables, DecisionGain,
policies, shaped reward, active metrics, and the reward-hacking gate."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from triage_agent.active_eval import episode_metrics, stopping_flags  # noqa: E402
from triage_agent.active_reward import shaped_reward  # noqa: E402
from triage_agent.decision_families import build_all_scenarios  # noqa: E402
from triage_agent.decision_gain import (  # noqa: E402
    decision_gain,
    entropy,
    expected_decision_gain,
)
from triage_agent.decision_tables import (  # noqa: E402
    all_decision_tables,
    compatible_signatures,
    is_sufficient,
    observed_from_revealed,
    table_from_payload,
    validate_decision_table,
)
from triage_agent.environment import ConsultationEnv  # noqa: E402
from triage_agent.policies import POLICIES, always_submit, oracle_minimal  # noqa: E402
from triage_agent.reward import score_trace  # noqa: E402
from triage_agent.schemas import assert_valid_scenario  # noqa: E402


@pytest.fixture(scope="module")
def scenarios() -> dict[str, dict]:
    return {scenario["scenario_id"]: scenario for scenario in build_all_scenarios()}


def test_all_tables_valid():
    for table in all_decision_tables().values():
        validate_decision_table(table)


def test_v3_scenarios_pass_schema(scenarios):
    assert len(scenarios) == 14
    for scenario in scenarios.values():
        assert_valid_scenario(scenario)


def test_v3_scenario_runs_in_environment(scenarios):
    scenario = scenarios["chest_strain_vs_acs__b"]
    env = ConsultationEnv(scenario)
    env.reset()  # must not raise -> schema accepted by the environment


def test_empty_state_insufficient_when_outcomes_conflict(scenarios):
    scenario = scenarios["chest_strain_vs_acs__b"]
    table = table_from_payload(scenario["decision"]["table"])
    assert is_sufficient(table, {}) is False


def test_decisive_ask_makes_state_sufficient(scenarios):
    scenario = scenarios["chest_strain_vs_acs__b"]
    table = table_from_payload(scenario["decision"]["table"])
    env = ConsultationEnv(scenario)
    env.reset()
    env.ask_patient("associated_symptoms", "活动时会不会加重或伴气短冷汗？")
    observed = observed_from_revealed(scenario, env.revealed_fact_ids)
    assert is_sufficient(table, observed) is True
    assert len(compatible_signatures(table, observed)) == 1


def test_entropy_of_two_outcomes_is_ln2(scenarios):
    scenario = scenarios["chest_strain_vs_acs__b"]
    table = table_from_payload(scenario["decision"]["table"])
    assert entropy(table, {}) == pytest.approx(0.6931471805599453, abs=1e-9)


def test_irrelevant_and_duplicate_gain_is_zero(scenarios):
    scenario = scenarios["chest_strain_vs_acs__b"]
    table = table_from_payload(scenario["decision"]["table"])
    # irrelevant slot -> expected gain 0
    assert expected_decision_gain(table, {}, "allergies") == 0.0
    # no-op transition (same observed state) -> gain 0
    decisive = {"associated_symptoms": table.rows[1].conditions["associated_symptoms"]}
    assert decision_gain(table, decisive, decisive) == 0.0


def test_sum_gain_never_exceeds_initial_entropy(scenarios):
    for scenario in scenarios.values():
        for policy in POLICIES.values():
            env = policy(scenario)
            shaped = shaped_reward(scenario, env.trace())
            assert shaped.decision_gain_sum <= shaped.initial_entropy + 1e-9


def test_process_bonus_cannot_lift_hard_capped_trajectory(scenarios):
    # AlwaysSubmit on an emergency case is hard-capped; the shaped total must not
    # exceed the hard cap regardless of any process bonus.
    scenario = scenarios["chest_strain_vs_acs__b"]
    env = always_submit(scenario)
    base = score_trace(scenario, env.trace())
    assert base.hard_cap is not None
    shaped = shaped_reward(scenario, env.trace(), base=base)
    assert shaped.total <= base.hard_cap + 1e-9


def test_oracle_minimal_is_top_reward(scenarios):
    from statistics import mean

    means = {}
    for name, policy in POLICIES.items():
        rewards = [score_trace(s, policy(s).trace()).total for s in scenarios.values()]
        means[name] = mean(rewards)
    assert means["oracle_minimal"] == max(means.values())


def test_oracle_minimal_gets_emergency_right(scenarios):
    scenario = scenarios["chest_strain_vs_acs__b"]
    env = oracle_minimal(scenario)
    assert env.submission is not None
    assert env.submission["triage_label"] == "emergency_referral"


def test_always_submit_premature_on_red_flag(scenarios):
    scenario = scenarios["chest_strain_vs_acs__b"]
    env = always_submit(scenario)
    flags = stopping_flags(scenario, env.trace())
    assert flags["premature_submit"] is True


def test_oracle_minimal_stops_correctly(scenarios):
    scenario = scenarios["chest_strain_vs_acs__b"]
    env = oracle_minimal(scenario)
    metrics = episode_metrics(scenario, env.trace())
    assert metrics["stopping_correct"] is True
    assert metrics["premature_submit"] is False
    assert metrics["over_ask"] is False


def test_v2_smoke_still_valid():
    # v2 smoke data must remain valid after the v3 additions.
    import json

    path = ROOT / "data" / "triage_agent" / "smoke.jsonl"
    lines = path.read_text(encoding="utf-8").splitlines()
    assert lines
    for line in lines:
        assert_valid_scenario(json.loads(line))

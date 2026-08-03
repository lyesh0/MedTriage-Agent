import json
from pathlib import Path

from triage_agent.evaluation import compute_metrics, paired_bootstrap, run_baseline, success_check
from triage_agent.schemas import validate_scenario


ROOT = Path(__file__).resolve().parents[2]
SMOKE_FILE = ROOT / "data/triage_agent/smoke.jsonl"


def _scenarios():
    return [json.loads(line) for line in SMOKE_FILE.read_text(encoding="utf-8").splitlines() if line]


def test_smoke_dataset_contract():
    scenarios = _scenarios()

    assert len(scenarios) == 20
    assert len({item["case_family_id"] for item in scenarios}) == 10
    assert len({item["gold"]["primary_diagnosis_id"] for item in scenarios}) == 10
    assert all(not validate_scenario(item) for item in scenarios)


def test_agent_baseline_beats_initial_only_on_outcomes():
    scenarios = _scenarios()
    single = run_baseline(scenarios, "single_turn")
    agent = run_baseline(scenarios, "agent")
    single_metrics = compute_metrics(single)
    agent_metrics = compute_metrics(agent)
    check = success_check(single_metrics, agent_metrics)

    assert check["passed"] is True
    assert agent_metrics["diagnosis_macro_f1"] > single_metrics["diagnosis_macro_f1"]
    assert agent_metrics["weighted_triage_cost"] < single_metrics["weighted_triage_cost"]
    assert 0 < agent_metrics["average_asks"] < 3


def test_oracle_is_an_upper_bound_and_bootstrap_is_paired_by_family():
    scenarios = _scenarios()
    single = run_baseline(scenarios, "single_turn")
    agent = run_baseline(scenarios, "agent")
    oracle_metrics = compute_metrics(run_baseline(scenarios, "oracle"))
    intervals = paired_bootstrap(single, agent, iterations=100, seed=7)

    assert oracle_metrics["diagnosis_macro_f1"] == 1.0
    assert oracle_metrics["weighted_triage_cost"] == 0.0
    assert intervals["diagnosis_macro_f1_delta_95ci"][0] > 0
    assert intervals["triage_cost_relative_reduction_95ci"][0] > 0

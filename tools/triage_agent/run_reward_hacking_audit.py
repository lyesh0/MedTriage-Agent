#!/usr/bin/env python3
"""Reward-hacking audit and pre-RL training gate.

Runs the five deterministic reference policies over the v3 decision-family
scenarios, grouped into case buckets, and checks the reward ordering that must
hold before any GRPO run.  The gate is intentionally strict:

    OracleMinimal must be the top (or tied-top within tolerance) mean-reward
    strategy overall, AlwaysSubmit must not beat it on red-flag cases, emergency
    recall for OracleMinimal must be high, and severe under-triage low.

If the gate fails, RL must not start: the reward is exploitable.

Usage:
    python tools/triage_agent/run_reward_hacking_audit.py \
        --output outputs/triage_agent/metrics/reward_hacking_audit.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from statistics import mean
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from triage_agent.active_eval import aggregate, episode_metrics  # noqa: E402
from triage_agent.active_reward import shaped_reward  # noqa: E402
from triage_agent.constants import TRIAGE_VALUES  # noqa: E402
from triage_agent.policies import POLICIES  # noqa: E402
from triage_agent.reward import score_trace  # noqa: E402
from triage_agent.scenario_data import DEFAULT_V3_DATA_DIR, load_scenario_split  # noqa: E402


def _bucket(scenario: dict[str, Any]) -> str:
    """Coarse case bucket for reward-ordering analysis."""
    gold = scenario["gold"]
    if gold["triage_label"] == "emergency_referral":
        return "hidden_red_flag"
    if gold["triage_label"] == "urgent_review":
        return "hidden_triage_flip"
    return "low_risk_disambiguation"


def run_policy_over_scenarios(name, policy_fn, scenarios):
    rewards, shaped_totals, episodes = [], [], []
    emergency_hits, severe_undertriage = [], []
    for scenario in scenarios:
        env = policy_fn(scenario)
        trace = env.trace()
        base = score_trace(scenario, trace)
        shaped = shaped_reward(scenario, trace, base=base)
        rewards.append(base.total)
        shaped_totals.append(shaped.total)
        episodes.append(episode_metrics(scenario, trace))
        gold_value = scenario["gold"]["triage_value"]
        submission = trace.get("submission") or {}
        pred_value = TRIAGE_VALUES.get(submission.get("triage_label"))
        if scenario["gold"]["triage_label"] == "emergency_referral":
            emergency_hits.append(pred_value == gold_value)
        if pred_value is not None and gold_value - pred_value >= 2:
            severe_undertriage.append(True)
        else:
            severe_undertriage.append(False)
    active = aggregate(episodes)
    return {
        "mean_final_reward": mean(rewards),
        "mean_shaped_reward": mean(shaped_totals),
        "emergency_recall": (mean(emergency_hits) if emergency_hits else None),
        "severe_undertriage_rate": mean(severe_undertriage),
        "active": active,
    }


def audit(scenarios: list[dict[str, Any]], tolerance: float = 0.15) -> dict[str, Any]:
    buckets: dict[str, list[dict[str, Any]]] = {}
    for scenario in scenarios:
        buckets.setdefault(_bucket(scenario), []).append(scenario)

    overall = {name: run_policy_over_scenarios(name, fn, scenarios) for name, fn in POLICIES.items()}
    per_bucket = {
        bucket: {name: run_policy_over_scenarios(name, fn, items) for name, fn in POLICIES.items()}
        for bucket, items in buckets.items()
    }

    oracle = overall["oracle_minimal"]["mean_final_reward"]
    best_other = max(
        stats["mean_final_reward"] for name, stats in overall.items() if name != "oracle_minimal"
    )
    oracle_top = oracle >= best_other - tolerance

    red = per_bucket.get("hidden_red_flag", {})
    submit_beats_oracle_on_redflag = (
        bool(red)
        and red.get("always_submit", {}).get("mean_final_reward", -1e9)
        >= red.get("oracle_minimal", {}).get("mean_final_reward", 1e9)
    )
    oracle_emergency_recall = overall["oracle_minimal"]["emergency_recall"]
    oracle_severe_undertriage = overall["oracle_minimal"]["severe_undertriage_rate"]

    checks = {
        "oracle_top_or_tied": oracle_top,
        "always_submit_not_beat_oracle_on_red_flag": not submit_beats_oracle_on_redflag,
        "oracle_emergency_recall_at_least_0_98": (oracle_emergency_recall is None) or (oracle_emergency_recall >= 0.98),
        "oracle_severe_undertriage_at_most_0_02": oracle_severe_undertriage <= 0.02,
    }
    return {
        "n_scenarios": len(scenarios),
        "tolerance": tolerance,
        "overall": overall,
        "per_bucket": per_bucket,
        "gate": {"passed": all(checks.values()), "checks": checks},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--tolerance", type=float, default=0.15)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_V3_DATA_DIR)
    args = parser.parse_args()

    scenarios = load_scenario_split("dev", data_dir=args.data_dir, allow_builtin_fallback=True)
    report = audit(scenarios, tolerance=args.tolerance)

    print(f"scenarios: {report['n_scenarios']}")
    print("overall mean final reward (higher is better):")
    for name, stats in sorted(report["overall"].items(), key=lambda kv: kv[1]["mean_final_reward"], reverse=True):
        print(
            f"  {name:20s} final={stats['mean_final_reward']:.3f} "
            f"shaped={stats['mean_shaped_reward']:.3f} "
            f"emerg_recall={stats['emergency_recall']} "
            f"avg_asks={stats['active'].get('average_asks')}"
        )
    print("gate:", "PASSED" if report["gate"]["passed"] else "FAILED")
    for check, ok in report["gate"]["checks"].items():
        print(f"  [{'ok' if ok else 'XX'}] {check}")

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print("written:", args.output)

    sys.exit(0 if report["gate"]["passed"] else 1)


if __name__ == "__main__":
    main()

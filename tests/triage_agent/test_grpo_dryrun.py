"""Tests for the GRPO dry-run harness: advantage math, zero-std, rollout, gate."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from triage_agent import grpo_dryrun as dryrun  # noqa: E402
from triage_agent.decision_families import build_all_scenarios  # noqa: E402
from triage_agent.rollout import parse_action, run_episode  # noqa: E402


def test_parse_action_extracts_json_from_noise():
    assert parse_action('前缀 {"action":"ASK","slot":"duration","question":"多久了？"} 后缀') == {
        "action": "ASK",
        "slot": "duration",
        "question": "多久了？",
    }
    assert parse_action("no json here") is None


def test_group_relative_advantage_normalizes():
    adv, zero = dryrun.group_relative_advantage([1.0, 2.0, 3.0])
    assert zero is False
    assert adv[0] < 0 < adv[2]
    assert abs(sum(adv)) < 1e-6  # advantages centered at 0


def test_group_relative_advantage_flags_zero_std():
    adv, zero = dryrun.group_relative_advantage([5.0, 5.0, 5.0, 5.0])
    assert zero is True
    assert all(a == 0.0 for a in adv)


def test_stub_rollout_closes_episode():
    scenario = build_all_scenarios()[0]
    policy = dryrun.StubPolicy(seed=0, explore=0.0)
    policy.k = 0
    rollout = run_episode(policy, scenario)
    assert rollout.env.episode_closed
    assert rollout.action_token_spans()  # produced at least one action span


def test_dry_run_canary_passes():
    report = dryrun.dry_run(group_size=8, seed=0, explore=0.5)
    assert report["canary"]["passed"] is True
    assert report["zero_std_ratio"] <= report["zero_std_threshold"]
    assert report["action_token_fraction"] > 0.0


def test_dry_run_produces_advantage_spread():
    # With exploration, at least one group must be non-zero-std (real signal).
    report = dryrun.dry_run(group_size=8, seed=0, explore=0.5)
    assert report["zero_std_groups"] < report["n_groups"]

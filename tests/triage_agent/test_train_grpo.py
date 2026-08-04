"""Test the GRPO trainer script is CPU-importable and its wiring is correct."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def test_trainer_dry_run_cli():
    """The trainer's --dry-run must run on CPU (no torch/TRL) and pass canary."""
    script = ROOT / "tools" / "triage_agent" / "train_grpo.py"
    result = subprocess.run(
        [sys.executable, str(script), "--dry-run"],
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode == 0, f"dry-run failed: {result.stderr}"
    assert "canary: PASSED" in result.stdout


def test_reward_wiring_from_package():
    """The L2 shaped_reward is correctly wired (import from package helpers)."""
    from triage_agent.decision_families import build_all_scenarios
    from triage_agent.active_reward import shaped_reward
    from triage_agent.policies import oracle_minimal
    from triage_agent.reward import score_trace

    scenario = build_all_scenarios()[0]
    env = oracle_minimal(scenario)
    base = score_trace(scenario, env.trace())
    shaped = shaped_reward(scenario, env.trace(), base=base, beta=0.5)
    # The trainer will call this same path; verify it returns a scalar
    assert isinstance(shaped.total, float)

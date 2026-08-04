#!/usr/bin/env python3
"""CLI wrapper for the GRPO dry-run harness (see triage_agent/grpo_dryrun.py).

Runs the full GRPO orchestration with a stub policy — no GPU, no model — and
reports the canary gate.  Green here means the pipeline (rollout -> L2 reward ->
group-relative advantage -> zero-std accounting -> loss mask) is correct and a
real run only needs to swap in a TRL-backed policy.

Usage:
    python tools/triage_agent/grpo_dryrun.py --group-size 8 --seed 0
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from triage_agent.grpo_dryrun import dry_run  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--explore", type=float, default=0.5)
    parser.add_argument("--zero-std-threshold", type=float, default=0.30)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    report = dry_run(
        group_size=args.group_size,
        seed=args.seed,
        explore=args.explore,
        zero_std_threshold=args.zero_std_threshold,
    )

    print("GRPO dry run (stub policy, no GPU)")
    print(f"  groups (scenarios)     : {report['n_groups']}, K={report['group_size']}")
    print("  reward source          : active_reward.shaped_reward (L2)")
    print(f"  zero_std_ratio         : {report['zero_std_ratio']:.3f} "
          f"(threshold <= {report['zero_std_threshold']})")
    print("  reward-component var    : "
          + ", ".join(f"{k}={v:.3f}" for k, v in report["reward_component_variance"].items()))
    print(f"  action-token fraction  : {report['action_token_fraction']:.3f} (loss mask target)")
    ex = report["example_group"]
    print(f"  example group {ex['scenario_id']}:")
    print(f"    rewards    = {ex['rewards']}")
    print(f"    advantages = {ex['advantages']}  zero_std={ex['zero_std']}")
    print("  canary:", "PASSED" if report["canary"]["passed"] else "FAILED")
    for check, ok in report["canary"]["checks"].items():
        print(f"    [{'ok' if ok else 'XX'}] {check}")

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print("  written:", args.output)

    sys.exit(0 if report["canary"]["passed"] else 1)


if __name__ == "__main__":
    main()

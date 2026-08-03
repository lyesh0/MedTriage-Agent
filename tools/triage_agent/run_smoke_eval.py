#!/usr/bin/env python
"""Run the four deterministic smoke baselines and report outcome metrics."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from triage_agent.evaluation import compute_metrics, paired_bootstrap, run_baseline, success_check


def load_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=ROOT / "data/triage_agent/smoke.jsonl")
    parser.add_argument("--mode", choices=["all", "classifier", "single_turn", "agent", "oracle"], default="all")
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    scenarios = load_jsonl(args.data)
    modes = ["classifier", "single_turn", "agent", "oracle"] if args.mode == "all" else [args.mode]
    results = {mode: run_baseline(scenarios, mode) for mode in modes}
    report: dict[str, object] = {"data": str(args.data), "metrics": {mode: compute_metrics(items) for mode, items in results.items()}}
    if args.mode == "all":
        report["agent_vs_single_turn"] = success_check(report["metrics"]["single_turn"], report["metrics"]["agent"])
        report["paired_family_bootstrap"] = paired_bootstrap(results["single_turn"], results["agent"], args.bootstrap)

    rendered = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
        print(f"[written] {args.output}")
    else:
        print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

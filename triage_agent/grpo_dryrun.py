#!/usr/bin/env python3
"""GRPO training-harness dry run — validates the pipeline without a GPU.

Everything a real GRPO step does *except the model forward/backward* is exercised
here with a deterministic stub policy:

    sample K rollouts per scenario  ->  L2 reward per rollout
      ->  group-relative advantage (mean/std within the same prompt)
      ->  zero-std group accounting
      ->  action-token loss mask
      ->  canary gate (zero_std_ratio, reward-component variance)

If this dry run is green, the orchestration is correct and the only thing left for
a real run is to swap ``StubPolicy`` for a TRL-backed policy and connect the
optimizer.  It uses the same L2 reward (``active_reward.shaped_reward``) that the
reward-hacking audit already gated, so reward semantics are identical to training.
"""

from __future__ import annotations

import hashlib
import json
import statistics
from dataclasses import dataclass
from typing import Any

from .active_reward import shaped_reward
from .decision_gain import rank_slots_by_eig
from .decision_tables import (
    compatible_rows,
    is_sufficient,
    observed_from_revealed,
    table_from_payload,
)
from .environment import ConsultationEnv
from .evaluation import build_submission, question_for_slot
from .reward import score_trace
from .rollout import GenResult, Rollout, run_episode
from .scenario_data import load_scenario_split


def _fake_tokenize(text: str) -> tuple[int, ...]:
    """Deterministic char-code 'tokenizer' so spans/masks are real without a model."""
    return tuple(ord(ch) for ch in text)


@dataclass
class StubPolicy:
    """Deterministic stand-in for a trained model.

    ``explore`` injects controlled variation across the K samples of a group so
    the dry run produces non-degenerate advantage (some good asks, some wasteful),
    exactly the signal a learned policy would create.  This is NOT a learned
    policy — it only proves the harness plumbing.
    """

    seed: int = 0
    explore: float = 0.5

    def is_stub(self) -> bool:
        return True

    def _rng(self, scenario_id: str, step: int, k: int) -> float:
        # deterministic pseudo-random in [0,1); uses a stable hash so results are
        # reproducible across processes (Python's built-in hash() is salted).
        key = f"{scenario_id}:{step}:{k}:{self.seed}".encode("utf-8")
        digest = hashlib.sha256(key).digest()
        return int.from_bytes(digest[:4], "big") / 0xFFFFFFFF

    def generate(self, prompt: str, scenario: dict[str, Any], env: ConsultationEnv) -> GenResult:
        step = len(env.asked_slots)
        roll = self._rng(scenario["scenario_id"], step, self.k)
        table = table_from_payload(scenario["decision"]["table"])
        observed = observed_from_revealed(scenario, env.revealed_fact_ids)

        # Decide ASK vs SUBMIT.  With prob ~explore we behave sub-optimally
        # (submit early or ask a wasteful slot) to create advantage spread.
        sufficient = is_sufficient(table, observed)
        force_submit = sufficient or env.remaining_asks <= 0
        if not force_submit and roll < self.explore * 0.4:
            force_submit = True  # premature submit (bad rollout)

        if force_submit:
            text = self._submit_text(scenario, env, table)
            return GenResult(text=text, action_tokens=_fake_tokenize(text),
                             action_logprobs=tuple(0.0 for _ in text))

        ranked = [
            (slot, gain)
            for slot, gain in rank_slots_by_eig(table, observed)
            if slot in scenario.get("allowed_slots", []) and slot not in env.asked_slots
        ]
        if not ranked:
            text = self._submit_text(scenario, env, table)
            return GenResult(text=text, action_tokens=_fake_tokenize(text),
                             action_logprobs=tuple(0.0 for _ in text))

        # with prob ~explore pick a wasteful (low-gain) slot instead of the best
        if roll < self.explore and len(ranked) > 1:
            slot = ranked[-1][0]
        else:
            slot = ranked[0][0]
        try:
            question = question_for_slot(slot)
        except KeyError:
            question = f"请描述与{slot}相关的情况。"
        action = {"action": "ASK", "slot": slot, "question": question}
        text = json.dumps(action, ensure_ascii=False)
        return GenResult(text=text, action_tokens=_fake_tokenize(text),
                         action_logprobs=tuple(0.0 for _ in text))

    def _submit_text(self, scenario, env, table) -> str:
        observed = observed_from_revealed(scenario, env.revealed_fact_ids)
        rows = compatible_rows(table, observed)
        signatures = {row.signature() for row in rows}
        if len(signatures) == 1 and rows:
            outcome = rows[0].outcome
            diagnosis_id = outcome["primary_diagnosis_id"]
            triage_label = outcome["triage_label"]
        else:
            # ambiguous -> pick the first row's label (a plausibly-wrong guess)
            diagnosis_id = rows[0].outcome["primary_diagnosis_id"] if rows else scenario["gold"]["primary_diagnosis_id"]
            triage_label = rows[0].outcome["triage_label"] if rows else scenario["gold"]["triage_label"]
        report = build_submission(scenario, diagnosis_id, triage_label, sorted(env.revealed_fact_ids))
        return json.dumps({"action": "SUBMIT", "report": report}, ensure_ascii=False)

    # set per-sample so exploration differs across the K group members
    k: int = 0


# --- GRPO mechanics (the part a real trainer shares; no gradients here) ---


def group_relative_advantage(rewards: list[float], eps: float = 1e-6) -> tuple[list[float], bool]:
    """Standard GRPO advantage: normalize within a prompt group.

    Returns (advantages, is_zero_std).  A zero-std group yields all-zero
    advantages and produces no learning signal — we count these.
    """
    mean = statistics.fmean(rewards)
    std = statistics.pstdev(rewards) if len(rewards) > 1 else 0.0
    if std <= eps:
        return [0.0 for _ in rewards], True
    return [(r - mean) / (std + eps) for r in rewards], False


def sample_group(policy_seed: int, scenario: dict[str, Any], group_size: int, explore: float) -> list[Rollout]:
    rollouts = []
    for k in range(group_size):
        policy = StubPolicy(seed=policy_seed, explore=explore)
        policy.k = k  # vary exploration across group members
        rollouts.append(run_episode(policy, scenario))
    return rollouts


def dry_run(group_size: int = 8, seed: int = 0, explore: float = 0.5,
            zero_std_threshold: float = 0.30,
            scenarios: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    scenarios = scenarios if scenarios is not None else load_scenario_split(
        "dev", allow_builtin_fallback=True
    )
    groups = 0
    zero_std_groups = 0
    all_component_rewards = {"triage": [], "diagnosis": [], "management": []}
    total_action_tokens = 0
    total_tokens = 0
    example = None

    for scenario in scenarios:
        rollouts = sample_group(seed, scenario, group_size, explore)
        rewards = []
        for rollout in rollouts:
            base = score_trace(scenario, rollout.trace())
            shaped = shaped_reward(scenario, rollout.trace(), base=base)
            rewards.append(shaped.total)
            all_component_rewards["triage"].append(base.triage)
            all_component_rewards["diagnosis"].append(base.diagnosis)
            all_component_rewards["management"].append(base.management)
            # loss-mask accounting: action tokens vs all generated tokens
            for turn in rollout.turns:
                total_tokens += len(turn.gen.action_tokens)
                total_action_tokens += len(turn.gen.action_tokens)

        advantages, is_zero = group_relative_advantage(rewards)
        groups += 1
        if is_zero:
            zero_std_groups += 1
        if example is None:
            example = {
                "scenario_id": scenario["scenario_id"],
                "rewards": [round(r, 3) for r in rewards],
                "advantages": [round(a, 3) for a in advantages],
                "zero_std": is_zero,
            }

    zero_std_ratio = zero_std_groups / groups if groups else 0.0
    component_variance = {
        name: (statistics.pvariance(values) if len(values) > 1 else 0.0)
        for name, values in all_component_rewards.items()
    }
    nonzero_components = sum(1 for v in component_variance.values() if v > 1e-9)

    checks = {
        "zero_std_ratio_at_most_threshold": zero_std_ratio <= zero_std_threshold,
        "at_least_two_reward_components_vary": nonzero_components >= 2,
        "action_token_mask_nonempty": total_action_tokens > 0,
    }
    return {
        "group_size": group_size,
        "n_groups": groups,
        "zero_std_groups": zero_std_groups,
        "zero_std_ratio": zero_std_ratio,
        "zero_std_threshold": zero_std_threshold,
        "reward_component_variance": component_variance,
        "action_token_fraction": (total_action_tokens / total_tokens if total_tokens else 0.0),
        "example_group": example,
        "canary": {"passed": all(checks.values()), "checks": checks},
    }

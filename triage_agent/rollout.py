"""Single-episode rollout driver shared by dry-run and real GRPO training.

The learned agent's action space is exactly two structured JSON actions:

    {"action": "ASK", "slot": "<allowed slot>", "question": "<zh question>"}
    {"action": "SUBMIT", "report": { ...submit_consultation fields... }}

This module owns the loop that turns a *policy* (anything with ``.generate``) into
a completed :class:`~triage_agent.environment.ConsultationEnv` trace, plus the
parsing/observation helpers.  It never computes reward or gradients — that keeps
the reward (L2) and the optimizer (GRPO) cleanly separable and independently
testable.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Protocol

from .environment import ConsultationEnv


@dataclass
class TokenSpan:
    """One generated turn's tokens, tagged so training can mask loss correctly.

    ``role`` is ``"action"`` for tokens the policy generated (the only tokens a
    GRPO loss should update) or ``"context"`` for prompt/observation tokens that
    must be masked out.
    """

    role: str
    tokens: tuple[int, ...]


@dataclass
class GenResult:
    """What a policy returns for one step."""

    text: str
    action_tokens: tuple[int, ...] = ()
    action_logprobs: tuple[float, ...] = ()


class Policy(Protocol):
    def generate(self, prompt: str, scenario: dict[str, Any], env: ConsultationEnv) -> GenResult:
        ...

    def is_stub(self) -> bool:
        ...


@dataclass
class Turn:
    prompt: str
    gen: GenResult
    parsed: dict[str, Any] | None
    valid: bool


@dataclass
class Rollout:
    scenario_id: str
    case_family_id: str
    env: ConsultationEnv
    turns: list[Turn] = field(default_factory=list)

    def trace(self) -> dict[str, Any]:
        return self.env.trace()

    def action_token_spans(self) -> list[tuple[int, ...]]:
        """Token spans that a GRPO loss is allowed to update (action tokens only)."""
        return [turn.gen.action_tokens for turn in self.turns if turn.gen.action_tokens]


def build_observation_prompt(scenario: dict[str, Any], env: ConsultationEnv, obs: dict[str, Any]) -> str:
    """Model-visible prompt for the current step.

    Deliberately excludes gold, the decision table, sufficiency, and reward — only
    the chief complaint, profile, revealed answers, and remaining budget.
    """
    revealed = []
    facts_by_id = {fact["fact_id"]: fact for fact in scenario["hidden_facts"]}
    for fact_id in sorted(env.revealed_fact_ids):
        fact = facts_by_id.get(fact_id)
        if fact:
            revealed.append(f"- [{fact['slot']}] {fact.get('answer_variants', [''])[0]}")
    lines = [
        f"主诉：{scenario['chief_complaint']}",
        f"剩余追问次数：{env.remaining_asks}",
        "已知信息：" if revealed else "已知信息：（暂无追问结果）",
        *revealed,
        "请输出一个 JSON 动作：ASK 或 SUBMIT。",
    ]
    return "\n".join(lines)


def parse_action(text: str) -> dict[str, Any] | None:
    """Parse a model action; tolerate surrounding text by extracting the JSON."""
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end < start:
        return None
    try:
        obj = json.loads(text[start : end + 1])
    except (json.JSONDecodeError, ValueError):
        return None
    return obj if isinstance(obj, dict) else None


def run_episode(policy: Policy, scenario: dict[str, Any], max_steps: int = 4) -> Rollout:
    """Drive one policy through one scenario to a closed episode."""
    env = ConsultationEnv(scenario)
    obs = env.reset()
    rollout = Rollout(
        scenario_id=scenario["scenario_id"],
        case_family_id=scenario.get("case_family_id", ""),
        env=env,
    )
    for _ in range(max_steps):
        if env.episode_closed:
            break
        prompt = build_observation_prompt(scenario, env, obs)
        gen = policy.generate(prompt, scenario, env)
        action = parse_action(gen.text)
        valid = False
        if action and action.get("action") == "ASK":
            result = env.ask_patient(action.get("slot", ""), action.get("question", ""))
            valid = result.get("status") == "revealed"
            obs = result
        elif action and action.get("action") == "SUBMIT":
            result = env.submit_consultation(action.get("report", {}))
            valid = result.get("status") == "accepted"
        rollout.turns.append(Turn(prompt=prompt, gen=gen, parsed=action, valid=valid))
        if action and action.get("action") == "SUBMIT":
            break
    env.finalize_if_needed()
    return rollout

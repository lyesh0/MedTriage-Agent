"""V3 rollout: prompt construction, action parsing, episode execution.

The policy sees only what a real clinician would see at that point in the
conversation: the chief complaint, the answers it has actually elicited, and
which slots remain askable. Canonical values, hidden facts and gold never enter
a prompt built here.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Callable

from .contract import format_contract_for_prompt
from .environment import ConsultationEnvV3

SYSTEM_PROMPT = """你是一位专业的医疗咨询助手。你需要通过有针对性的追问收集必要信息，然后给出完整的咨询结果。

每一步只能输出一个 JSON 对象，包含 action 字段，取值为 ASK 或 SUBMIT。

ASK 用于向患者追问一个槽位：
{"action": "ASK", "slot": "<槽位名>", "question": "<问题，4-80字>"}

SUBMIT 用于给出最终咨询结果：
{"action": "SUBMIT", ...contract fields...}

""" + format_contract_for_prompt() + """

追问原则：
- 只追问可能改变诊断、分诊或处置的槽位；信息足够时应尽早 SUBMIT。
- 不要重复追问已经回答过的槽位。
- 追问次数有限，用完后必须 SUBMIT。
"""


@dataclass
class Turn:
    """One policy decision and its outcome."""

    prompt: str
    raw_output: str
    action: dict[str, Any] | None
    result: dict[str, Any] | None
    generation: Any = None


@dataclass
class Trajectory:
    """A full episode: every prompt, every action, the trace and the reward."""

    scenario_id: str
    turns: list[Turn] = field(default_factory=list)
    trace: dict[str, Any] | None = None
    reward: float = 0.0

    @property
    def prompts(self) -> list[str]:
        return [t.prompt for t in self.turns]


def build_observation_prompt(
    case: dict[str, Any],
    env: ConsultationEnvV3,
    history: list[tuple[str, str, str]],
) -> str:
    """Render the policy's current view of the consultation.

    Args:
        case: The case (only patient-visible parts are read).
        env: The live environment, for budget and remaining slots.
        history: (slot, question, answer) triples, in the order they happened.
            The answer is the patient's surface reply, never a canonical value.
    """
    parts = [f"患者主诉：{case['initial_message']}"]

    profile = case.get("patient_profile") or {}
    if profile.get("age_group"):
        parts.append(f"患者年龄段：{profile['age_group']}")

    observed = {
        slot: fact.get("surface_value")
        for slot, fact in case.get("facts", {}).items()
        if fact.get("status") == "observed" and fact.get("surface_value")
    }
    if observed:
        parts.append("")
        parts.append("初始已知信息：")
        for slot, value in sorted(observed.items()):
            parts.append(f"  - {slot}: {value}")

    # The whole point of the history: each answer must be visible in the next
    # prompt, or later turns are asking blind.
    if history:
        parts.append("")
        parts.append("已进行的追问：")
        for i, (slot, question, answer) in enumerate(history, 1):
            parts.append(f"  第{i}轮 [{slot}]")
            parts.append(f"    你问：{question}")
            parts.append(f"    患者答：{answer}")

    remaining = sorted(env.remaining_queryable_slots)
    parts.append("")
    if remaining:
        parts.append(f"仍可追问的槽位：{', '.join(remaining)}")
    else:
        parts.append("没有可追问的槽位了，请直接 SUBMIT。")
    parts.append(f"剩余追问次数：{env.remaining_asks}")

    parts.append("")
    parts.append("请输出下一步操作的 JSON（ASK 或 SUBMIT）：")
    return "\n".join(parts)


_JSON_BLOCK = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)


def parse_action(text: str) -> dict[str, Any] | None:
    """Extract the action object from raw policy output.

    Returns None when nothing parseable is present; the caller decides how to
    penalise that.
    """
    if not isinstance(text, str) or not text.strip():
        return None

    candidates: list[str] = []
    block = _JSON_BLOCK.search(text)
    if block:
        candidates.append(block.group(1))
    candidates.append(text.strip())

    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        candidates.append(text[start : end + 1])

    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
        except (json.JSONDecodeError, TypeError):
            continue
        if isinstance(parsed, dict) and "action" in parsed:
            return parsed
    return None


def extract_submission(action: dict[str, Any]) -> dict[str, Any]:
    """Strip the routing key, leaving the submission the contract validates.

    No defaults are injected: an incomplete submission must fail validation
    rather than be silently patched into a different one.
    """
    return {k: v for k, v in action.items() if k != "action"}


def run_episode(
    case: dict[str, Any],
    policy: Callable[[str], Any],
    *,
    max_steps: int = 8,
    seed: int = 42,
) -> Trajectory:
    """Run one consultation episode.

    The environment is constructed without gold, so nothing the policy sees can
    depend on the answer key.

    Args:
        case: The case to run.
        policy: Callable taking the prompt and returning either raw text or an
            object exposing ``.text`` (plus whatever the trainer needs).
        max_steps: Hard stop on policy turns.
        seed: Answer-variant seed.
    """
    env = ConsultationEnvV3(case, gold=None, seed=seed)
    env.reset()

    traj = Trajectory(scenario_id=case["scenario_id"])
    history: list[tuple[str, str, str]] = []

    for _ in range(max_steps):
        if env.episode_closed:
            break

        prompt = build_observation_prompt(case, env, history)
        generation = policy(prompt)
        raw = getattr(generation, "text", generation)
        raw = raw if isinstance(raw, str) else str(raw)

        action = parse_action(raw)
        turn = Turn(prompt=prompt, raw_output=raw, action=action, result=None, generation=generation)
        traj.turns.append(turn)

        if action is None:
            env.failed = True
            break

        kind = action.get("action")
        if kind == "ASK":
            result = env.ask_patient(action.get("slot"), action.get("question", ""))
            turn.result = result
            if result.get("status") == "revealed":
                history.append((result["slot"], action.get("question", ""), result["answer"]))
            elif result.get("error_code") in {"budget_exceeded", "episode_closed"}:
                break
        elif kind == "SUBMIT":
            # A rejected submission ends the episode: retrying the same broken
            # payload until max_steps would only pad the trajectory.
            turn.result = env.submit_consultation(extract_submission(action))
            if turn.result.get("status") != "accepted":
                break
        else:
            env.failed = True
            break

    env.finalize_if_needed()
    traj.trace = env.trace()
    return traj

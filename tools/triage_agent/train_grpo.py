#!/usr/bin/env python3
"""Multi-turn GRPO trainer for the active-inquiry agent (GPU required to train).

Why a custom loop instead of ``trl.GRPOTrainer``: TRL's GRPO samples a single
completion per prompt and scores it.  Our task is *multi-turn* — the policy issues
ASK/ASK/SUBMIT actions against ``ConsultationEnv`` — so we drive the environment
ourselves with :func:`triage_agent.rollout.run_episode`, reward each trajectory
with the L2 :func:`triage_agent.active_reward.shaped_reward`, and apply the same
group-relative advantage used (and tested) in the dry run.  Only the model
forward / log-prob / backward is new and needs a GPU.

Everything torch/TRL-related is imported lazily so this module — its config,
prompt building, and reward wiring — imports and unit-tests on a CPU box without
those packages.  Run ``--dry-run`` to exercise the whole loop with the stub
policy (no model, no GPU); run without it to train.

Model choice: default ``Qwen/Qwen3-4B-Instruct`` (instruct, not base — the policy
must emit structured JSON actions from step one, or GRPO sees only invalid,
zero-variance rollouts).  Qwen3 thinking mode is disabled: actions are short JSON,
long reasoning chains only slow rollout and hide the JSON from the parser.

Usage:
    # CPU, no model — validate the full loop:
    python tools/triage_agent/train_grpo.py --dry-run

    # GPU training (2x4090, QLoRA):
    python tools/triage_agent/train_grpo.py \
        --model Qwen/Qwen3-4B-Instruct --group-size 8 --steps 200 --qlora
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from triage_agent.active_reward import shaped_reward  # noqa: E402
from triage_agent.grpo_dryrun import StubPolicy, group_relative_advantage  # noqa: E402
from triage_agent.rollout import build_observation_prompt, parse_action, run_episode  # noqa: E402
from triage_agent.reward import score_trace  # noqa: E402
from triage_agent.scenario_data import DEFAULT_V3_DATA_DIR, load_scenario_split  # noqa: E402


# --- system prompt for the learned policy (kept minimal; no gold, no table) ---

SYSTEM_PROMPT = (
    "你是离线研究用中文医疗咨询 Agent。每一步只能输出一个 JSON 动作："
    '{"action":"ASK","slot":"<允许槽位>","question":"<中文问题>"} 或 '
    '{"action":"SUBMIT","report":{...}}。最多追问三次。不要输出任何解释或思考，'
    "只输出 JSON。"
)


@dataclass
class GRPOConfig:
    model: str = "Qwen/Qwen3-4B-Instruct"
    group_size: int = 8
    steps: int = 200
    lr: float = 1e-6
    kl_coef: float = 0.02
    clip_eps: float = 0.2
    max_new_tokens: int = 128
    qlora: bool = True
    thinking: bool = False  # Qwen3 thinking mode off for short JSON actions
    seed: int = 0
    zero_std_threshold: float = 0.30
    output_dir: str = "outputs/triage_agent/grpo"
    data_dir: str = str(DEFAULT_V3_DATA_DIR)
    beta: float = 0.5  # DecisionGain shaping weight (L2)


# --- reward wiring (shared by dry-run and real training) ---


def reward_for_rollout(scenario: dict[str, Any], trace: dict[str, Any], beta: float) -> float:
    """The scalar GRPO optimizes: the L2 shaped reward (hard caps intact)."""
    base = score_trace(scenario, trace)
    return shaped_reward(scenario, trace, base=base, beta=beta).total


def build_chat_prompt(scenario: dict[str, Any], env, obs: dict[str, Any]) -> list[dict[str, str]]:
    """Chat-format messages for the current step (system + user observation)."""
    user = build_observation_prompt(scenario, env, obs)
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


# --- dry-run path: reuse the tested stub harness, no model ---


def run_dry(config: GRPOConfig) -> dict[str, Any]:
    from triage_agent.grpo_dryrun import dry_run

    return dry_run(
        group_size=config.group_size,
        seed=config.seed,
        explore=0.5,
        zero_std_threshold=config.zero_std_threshold,
    )


# --- real training path: everything below imports torch/TRL lazily ---


def _load_model_and_tokenizer(config: GRPOConfig):
    """Lazy: only called when actually training on GPU."""
    import torch  # noqa: F401
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(config.model, trust_remote_code=True)
    model_kwargs: dict[str, Any] = {"trust_remote_code": True, "torch_dtype": "auto"}
    if config.qlora:
        from transformers import BitsAndBytesConfig

        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype="bfloat16",
            bnb_4bit_use_double_quant=True,
        )
    model = AutoModelForCausalLM.from_pretrained(config.model, **model_kwargs)
    if config.qlora:
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

        model = prepare_model_for_kbit_training(model)
        model = get_peft_model(
            model,
            LoraConfig(
                r=16,
                lora_alpha=32,
                lora_dropout=0.05,
                target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
                task_type="CAUSAL_LM",
            ),
        )
    return model, tokenizer


class HFModelPolicy:
    """Wraps a HF causal LM as a rollout Policy (real, GPU-bound)."""

    def __init__(self, model, tokenizer, config: GRPOConfig):
        self.model = model
        self.tokenizer = tokenizer
        self.config = config

    def is_stub(self) -> bool:
        return False

    def generate(self, prompt: str, scenario: dict[str, Any], env) -> Any:
        import torch

        from triage_agent.rollout import GenResult

        messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt}]
        text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=self.config.thinking,  # Qwen3: off
        )
        inputs = self.tokenizer(text, return_tensors="pt").to(self.model.device)
        with torch.no_grad():
            out = self.model.generate(
                **inputs,
                max_new_tokens=self.config.max_new_tokens,
                do_sample=True,
                temperature=1.0,
                top_p=1.0,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        gen_ids = out[0][inputs["input_ids"].shape[1] :]
        decoded = self.tokenizer.decode(gen_ids, skip_special_tokens=True)
        return GenResult(text=decoded, action_tokens=tuple(gen_ids.tolist()))


def train(config: GRPOConfig) -> None:
    """Real GRPO training loop (GPU).  Structure only — the heavy math is standard.

    Per step: for each scenario sample K multi-turn rollouts, reward with L2,
    compute group-relative advantage, then a PPO-clipped policy-gradient loss
    masked to the generated action tokens plus a KL penalty to a frozen reference.
    """
    import torch

    model, tokenizer = _load_model_and_tokenizer(config)
    policy = HFModelPolicy(model, tokenizer, config)
    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad), lr=config.lr
    )
    scenarios = load_scenario_split("train", data_dir=Path(config.data_dir))
    Path(config.output_dir).mkdir(parents=True, exist_ok=True)

    for step in range(config.steps):
        scenario = scenarios[step % len(scenarios)]
        rollouts = [run_episode(policy, scenario) for _ in range(config.group_size)]
        rewards = [reward_for_rollout(scenario, r.trace(), config.beta) for r in rollouts]
        advantages, zero_std = group_relative_advantage(rewards)

        if zero_std:
            # No signal from this group; skip the update (and log for canary).
            print(f"step {step}: zero-std group, skipped (scenario {scenario['scenario_id']})")
            continue

        # NOTE: the log-prob recomputation, action-token loss mask, PPO-clip and
        # KL term go here.  They are standard GRPO math over
        # ``rollout.action_token_spans()`` and ``advantages``; kept as a marked
        # extension point so the reward/advantage spine (already tested) stays the
        # source of truth.  Filling this in requires the GPU environment.
        raise NotImplementedError(
            "policy-gradient update requires torch + GPU; run --dry-run on CPU to "
            "validate the rollout/reward/advantage pipeline first."
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=GRPOConfig.model)
    parser.add_argument("--group-size", type=int, default=GRPOConfig.group_size)
    parser.add_argument("--steps", type=int, default=GRPOConfig.steps)
    parser.add_argument("--lr", type=float, default=GRPOConfig.lr)
    parser.add_argument("--beta", type=float, default=GRPOConfig.beta)
    parser.add_argument("--no-qlora", action="store_true")
    parser.add_argument("--thinking", action="store_true", help="enable Qwen3 thinking (not recommended)")
    parser.add_argument("--seed", type=int, default=GRPOConfig.seed)
    parser.add_argument("--output-dir", default=GRPOConfig.output_dir)
    parser.add_argument("--data-dir", default=GRPOConfig.data_dir)
    parser.add_argument("--dry-run", action="store_true", help="CPU stub-policy validation, no model")
    args = parser.parse_args()

    config = GRPOConfig(
        model=args.model,
        group_size=args.group_size,
        steps=args.steps,
        lr=args.lr,
        beta=args.beta,
        qlora=not args.no_qlora,
        thinking=args.thinking,
        seed=args.seed,
        output_dir=args.output_dir,
        data_dir=args.data_dir,
    )

    if args.dry_run:
        report = run_dry(config)
        print("GRPO dry run via train_grpo (stub policy, no GPU)")
        print(f"  model (unused in dry-run): {config.model}")
        print(f"  zero_std_ratio: {report['zero_std_ratio']:.3f} "
              f"(threshold <= {report['zero_std_threshold']})")
        print("  canary:", "PASSED" if report["canary"]["passed"] else "FAILED")
        sys.exit(0 if report["canary"]["passed"] else 1)

    train(config)


if __name__ == "__main__":
    main()

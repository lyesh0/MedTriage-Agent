#!/usr/bin/env python3
"""V3 GRPO training.

Real GRPO, not a stub: rollouts record the exact token span the policy
generated and the log-probs under the sampling policy, K trajectories per
scenario give a group-relative advantage, and the update is a clipped policy
loss with a KL penalty against the frozen reference.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from triage_agent.v3.data import load_case_only, load_scenario_split  # noqa: E402
from triage_agent.v3.evaluator import compute_reward  # noqa: E402
from triage_agent.v3.rollout import SYSTEM_PROMPT, run_episode  # noqa: E402


@dataclass
class GRPOConfig:
    model: str = "Qwen/Qwen2.5-0.5B-Instruct"
    data_dir: str = "outputs/triage_agent/v3_three_layer"
    output_dir: str = "outputs/models/v3_grpo"

    epochs: int = 1
    group_size: int = 4
    max_new_tokens: int = 256
    lr: float = 1e-5
    grad_accum_steps: int = 1

    clip_range: float = 0.2
    kl_coef: float = 0.05
    temperature: float = 1.0

    qlora: bool = False
    max_cases: int | None = None
    seed: int = 42
    log_steps: int = 1


@dataclass
class Generation:
    """One policy generation, with everything the update needs.

    Attributes:
        text: Decoded completion, consumed by the rollout.
        prompt_ids: Token ids of the prompt.
        action_ids: Token ids the policy generated. This is the span the loss
            applies to; prompt tokens must never be trained on.
        old_logprobs: Per-token log-probs under the sampling policy, captured
            at generation time. Recomputing them later would silently make the
            ratio 1 and turn the clipped objective into plain REINFORCE.
    """

    text: str
    prompt_ids: Any
    action_ids: Any
    old_logprobs: Any


class HFPolicy:
    """Samples actions and records the token spans and log-probs."""

    def __init__(self, model, tokenizer, config: GRPOConfig) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.config = config

    def __call__(self, prompt: str) -> Generation:
        import torch

        text = self.tokenizer.apply_chat_template(
            [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = self.tokenizer(text, return_tensors="pt").to(self.model.device)
        prompt_len = inputs["input_ids"].shape[1]

        with torch.no_grad():
            out = self.model.generate(
                **inputs,
                max_new_tokens=self.config.max_new_tokens,
                do_sample=True,
                temperature=self.config.temperature,
                top_p=1.0,
                return_dict_in_generate=True,
                output_scores=True,
                pad_token_id=self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
            )

        sequence = out.sequences[0]
        action_ids = sequence[prompt_len:]

        # Log-prob of each sampled token under the policy that sampled it.
        logprobs = []
        for step, score in enumerate(out.scores):
            if step >= action_ids.shape[0]:
                break
            logprobs.append(
                torch.log_softmax(score[0].float(), dim=-1)[action_ids[step]]
            )
        old_logprobs = (
            torch.stack(logprobs) if logprobs else torch.zeros(0, device=sequence.device)
        )

        return Generation(
            text=self.tokenizer.decode(action_ids, skip_special_tokens=True),
            prompt_ids=sequence[:prompt_len].detach(),
            action_ids=action_ids.detach(),
            old_logprobs=old_logprobs.detach(),
        )


def group_relative_advantages(rewards: list[float]) -> list[float]:
    """Centre rewards within the group and scale by their spread.

    This is what makes GRPO value-function-free: the group mean stands in for
    the baseline. A group whose members all scored the same carries no learning
    signal, so it yields zeros rather than a divide-by-zero.
    """
    n = len(rewards)
    if n == 0:
        return []
    mean = sum(rewards) / n
    centred = [r - mean for r in rewards]
    var = sum(c * c for c in centred) / n
    std = var ** 0.5
    if std < 1e-8:
        return [0.0] * n
    return [c / std for c in centred]


def sequence_logprobs(model, prompt_ids, action_ids):
    """Log-probs of ``action_ids`` given ``prompt_ids``, with grad attached."""
    import torch

    ids = torch.cat([prompt_ids, action_ids]).unsqueeze(0)
    logits = model(ids).logits[0]

    # Token t is predicted by the logits at position t-1.
    start = prompt_ids.shape[0]
    action_logits = logits[start - 1 : -1]
    log_probs = torch.log_softmax(action_logits.float(), dim=-1)
    return log_probs.gather(-1, action_ids.unsqueeze(-1)).squeeze(-1)


def grpo_loss(model, ref_model, turns, advantage: float, config: GRPOConfig):
    """Clipped policy loss plus KL to the reference, over one trajectory."""
    import torch

    losses = []
    kls = []

    for turn in turns:
        gen = turn.generation
        if gen is None or gen.action_ids.shape[0] == 0:
            continue

        new_logprobs = sequence_logprobs(model, gen.prompt_ids, gen.action_ids)
        old_logprobs = gen.old_logprobs[: new_logprobs.shape[0]]

        ratio = torch.exp(new_logprobs - old_logprobs)
        unclipped = ratio * advantage
        clipped = torch.clamp(ratio, 1.0 - config.clip_range, 1.0 + config.clip_range) * advantage
        losses.append(-torch.min(unclipped, clipped).mean())

        if ref_model is not None:
            with torch.no_grad():
                ref_logprobs = sequence_logprobs(ref_model, gen.prompt_ids, gen.action_ids)
            # k3 estimator: non-negative and lower variance than the naive diff.
            diff = ref_logprobs - new_logprobs
            kls.append((torch.exp(diff) - diff - 1.0).mean())

    if not losses:
        return None, 0.0

    loss = torch.stack(losses).mean()
    kl_value = 0.0
    if kls:
        kl = torch.stack(kls).mean()
        loss = loss + config.kl_coef * kl
        kl_value = float(kl.detach())
    return loss, kl_value


def load_model_and_tokenizer(config: GRPOConfig):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(config.model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    kwargs: dict[str, Any] = {"trust_remote_code": True}
    if config.qlora:
        from transformers import BitsAndBytesConfig

        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
        kwargs["torch_dtype"] = torch.bfloat16

    model = AutoModelForCausalLM.from_pretrained(config.model, **kwargs)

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

    ref_model = AutoModelForCausalLM.from_pretrained(config.model, trust_remote_code=True)
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    return model, ref_model, tokenizer


def train(config: GRPOConfig) -> dict[str, Any]:
    import torch

    random.seed(config.seed)
    torch.manual_seed(config.seed)

    data_dir = Path(config.data_dir)
    cases = load_case_only("train", data_dir=data_dir)
    gold_map = {
        s.case["scenario_id"]: s.gold for s in load_scenario_split("train", data_dir=data_dir)
    }
    if config.max_cases:
        cases = cases[: config.max_cases]
    print(f"cases={len(cases)} group_size={config.group_size} model={config.model}")

    model, ref_model, tokenizer = load_model_and_tokenizer(config)
    policy = HFPolicy(model, tokenizer, config)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=config.lr)
    print(f"trainable tensors: {len(trainable)}")

    stats = {"steps": 0, "losses": [], "rewards": [], "kls": []}
    model.train()

    for epoch in range(config.epochs):
        random.shuffle(cases)

        for index, case in enumerate(cases):
            gold = gold_map[case["scenario_id"]]

            # K trajectories for one scenario: the group the advantage is
            # computed against.
            trajectories = []
            for k in range(config.group_size):
                traj = run_episode(case, policy, seed=config.seed + k)
                traj.reward = compute_reward(case, gold, traj.trace)
                trajectories.append(traj)

            rewards = [t.reward for t in trajectories]
            advantages = group_relative_advantages(rewards)
            stats["rewards"].extend(rewards)

            optimizer.zero_grad()
            step_loss = 0.0
            step_kl = 0.0
            contributing = 0

            for traj, advantage in zip(trajectories, advantages):
                if advantage == 0.0:
                    continue
                loss, kl = grpo_loss(model, ref_model, traj.turns, advantage, config)
                if loss is None:
                    continue
                (loss / config.group_size).backward()
                step_loss += float(loss.detach())
                step_kl += kl
                contributing += 1

            if contributing:
                grad_norm = torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                optimizer.step()
                stats["losses"].append(step_loss / contributing)
                stats["kls"].append(step_kl / contributing)
            else:
                grad_norm = 0.0

            stats["steps"] += 1
            if stats["steps"] % config.log_steps == 0:
                print(
                    f"epoch={epoch} step={stats['steps']} "
                    f"reward_mean={sum(rewards)/len(rewards):.3f} "
                    f"loss={step_loss/max(contributing,1):.5f} "
                    f"kl={step_kl/max(contributing,1):.5f} "
                    f"grad_norm={float(grad_norm):.4f} "
                    f"contributing={contributing}/{config.group_size}"
                )

        out = Path(config.output_dir) / f"epoch_{epoch + 1}"
        out.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(out)
        tokenizer.save_pretrained(out)
        print(f"saved {out}")

    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="V3 GRPO training")
    parser.add_argument("--model", default=GRPOConfig.model)
    parser.add_argument("--data-dir", default=GRPOConfig.data_dir)
    parser.add_argument("--output-dir", default=GRPOConfig.output_dir)
    parser.add_argument("--epochs", type=int, default=GRPOConfig.epochs)
    parser.add_argument("--group-size", type=int, default=GRPOConfig.group_size)
    parser.add_argument("--max-new-tokens", type=int, default=GRPOConfig.max_new_tokens)
    parser.add_argument("--lr", type=float, default=GRPOConfig.lr)
    parser.add_argument("--max-cases", type=int, default=None)
    parser.add_argument("--qlora", action="store_true")
    parser.add_argument("--seed", type=int, default=GRPOConfig.seed)
    args = parser.parse_args()

    config = GRPOConfig(
        model=args.model,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        epochs=args.epochs,
        group_size=args.group_size,
        max_new_tokens=args.max_new_tokens,
        lr=args.lr,
        max_cases=args.max_cases,
        qlora=args.qlora,
        seed=args.seed,
    )
    stats = train(config)
    losses = stats["losses"]
    print(
        f"done: steps={stats['steps']} updates={len(losses)} "
        f"mean_loss={sum(losses)/len(losses) if losses else 0.0:.5f} "
        f"mean_reward={sum(stats['rewards'])/len(stats['rewards']):.3f}"
    )


if __name__ == "__main__":
    main()

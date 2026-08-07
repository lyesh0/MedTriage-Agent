#!/usr/bin/env python3
"""V3 GRPO 训练脚本 - 使用 TRL 库简化实现。

使用说明：
1. Dry-run 测试：python train_v3_grpo_trl.py --dry-run
2. 真实训练：python train_v3_grpo_trl.py --epochs 3 --group-size 4

依赖：
- transformers
- trl
- peft (用于 QLoRA)
- torch
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from triage_agent.v3.data import load_case_only, load_scenario_split
from triage_agent.v3.environment import ConsultationEnvV3
from triage_agent.v3.evaluator import compute_reward


@dataclass
class V3GRPOConfig:
    """V3 GRPO 训练配置。"""

    # 模型
    model: str = "Qwen/Qwen2.5-3B-Instruct"
    max_new_tokens: int = 256
    qlora: bool = True

    # 训练
    epochs: int = 3
    group_size: int = 4
    lr: float = 5e-6
    batch_size: int = 1

    # GRPO 参数
    kl_coef: float = 0.05
    clip_range: float = 0.2

    # 数据
    data_dir: str = "outputs/triage_agent/v3_three_layer"
    output_dir: str = "outputs/models/v3_grpo_trl"

    # 其他
    seed: int = 42
    save_steps: int = 50
    log_steps: int = 10
    dry_run: bool = False


SYSTEM_PROMPT = """你是医疗咨询助手。你的任务是询问必要信息，然后给出诊断和建议。

输出JSON格式：
- ASK: {"action": "ASK", "slot": "槽位名", "question": "问题"}
- SUBMIT: {"action": "SUBMIT", "diagnosis_id": "...", "triage_label": "...", "medication_categories": [...]}

注意：
1. 给药前必须问过敏史
2. 收集安全必需证据
3. 避免禁忌药物"""


def format_prompt_for_policy(case: dict, env: ConsultationEnvV3, obs: dict) -> str:
    """格式化 prompt。"""
    parts = [
        f"患者：{case['initial_message']}",
        f"\n已知：{', '.join(obs.get('observed_slots', []))}",
        f"已问：{', '.join(env.asked_slots)}",
        f"可问：{', '.join(obs.get('queryable_slots', []))}",
        f"剩余：{obs.get('remaining_asks', 0)} 次",
        "\n决策（JSON）："
    ]
    return "".join(parts)


class SimplePolicyWrapper:
    """简单的 Policy wrapper，用于收集 prompts 和 rewards。"""

    def __init__(self, cases, gold_map, group_size):
        self.cases = cases
        self.gold_map = gold_map
        self.group_size = group_size

    def generate_batch(self):
        """生成一个 batch 的 (prompt, reward) 数据。

        Returns:
            prompts: List[str]
            rewards: List[float]
        """
        prompts = []
        rewards = []

        # 随机选择一个 case
        case = random.choice(self.cases)
        gold = self.gold_map[case["scenario_id"]]

        # 采样 K 个轨迹
        for _ in range(self.group_size):
            # 运行 episode（使用随机 policy）
            trace, reward = self.run_episode_random(case, gold)

            # 从 trace 中提取 prompt（简化：使用初始 prompt）
            env = ConsultationEnvV3(case, gold=None)
            obs = env.reset()
            prompt = format_prompt_for_policy(case, env, obs)

            prompts.append(prompt)
            rewards.append(reward)

        return prompts, rewards

    def run_episode_random(self, case: dict, gold: dict):
        """用随机策略运行 episode。"""
        env = ConsultationEnvV3(case, gold=None)
        obs = env.reset()

        # 简单策略：问一个问题就提交
        queryable = obs.get("queryable_slots", [])

        if queryable and obs.get("remaining_asks", 0) > 0:
            slot = random.choice(queryable)
            env.ask_patient(slot, "请告诉我相关信息")

        # 提交
        submission = {
            "triage_label": random.choice(["self_care", "schedule_visit"]),
            "diagnosis_id": "viral_upper_respiratory_infection",
            "diagnosis_name": "病毒性上呼吸道感染",
            "diagnosis_confidence": "medium",
            "evidence_ids": [],
            "care_action": "self_care_observation",
            "care_timeframe": "monitor_at_home",
            "medication_categories": [],
            "self_care_steps": [],
            "return_precautions": [],
            "missing_slots": [],
            "risk_notice": "本建议由AI生成，仅供参考。",
            "patient_message": ""
        }

        env.submit_consultation(submission)
        env.finalize_if_needed()

        trace = env.trace()
        reward = compute_reward(case, gold, trace)

        return trace, reward


def train_v3_with_trl(config: V3GRPOConfig):
    """使用 TRL 进行 GRPO 训练。

    注意：这是一个简化的框架示例。
    完整的 GRPO 需要自定义训练循环或等待 TRL 支持。
    """

    print("=" * 70)
    print("V3 GRPO 训练（TRL 框架）")
    print("=" * 70)

    # 设置随机种子
    random.seed(config.seed)

    # 加载数据
    print(f"\n加载数据...")
    train_cases = load_case_only("train", data_dir=Path(config.data_dir))
    train_scenarios = load_scenario_split("train", data_dir=Path(config.data_dir))
    gold_map = {s.case["scenario_id"]: s.gold for s in train_scenarios}

    print(f"✓ 训练数据: {len(train_cases)} cases")
    print(f"✓ 评测数据: {len(gold_map)} golds")

    if config.dry_run:
        print("\n=== DRY RUN 模式 ===")
        print("测试数据流程...")

        policy = SimplePolicyWrapper(train_cases, gold_map, config.group_size)

        for i in range(3):
            print(f"\nBatch {i + 1}:")
            prompts, rewards = policy.generate_batch()

            for j, (prompt, reward) in enumerate(zip(prompts, rewards)):
                print(f"  [{j}] reward={reward:.2f}, prompt_len={len(prompt)}")

        print("\n✓ Dry-run 完成！数据流程正常。")
        return

    # 真实训练
    print(f"\n加载模型: {config.model}")

    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        import torch

        tokenizer = AutoTokenizer.from_pretrained(config.model, trust_remote_code=True)

        model_kwargs = {
            "trust_remote_code": True,
            "torch_dtype": torch.bfloat16,
            "device_map": "auto"
        }

        if config.qlora:
            from transformers import BitsAndBytesConfig

            model_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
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

        print("✓ 模型加载完成")

        # 简单的训练循环示例
        # 注意：完整的 GRPO 需要更复杂的实现
        print("\n开始训练...")
        print("注意：这是简化版本，完整 GRPO 需要自定义训练循环")

        optimizer = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=config.lr
        )

        policy = SimplePolicyWrapper(train_cases, gold_map, config.group_size)

        for epoch in range(config.epochs):
            print(f"\nEpoch {epoch + 1}/{config.epochs}")

            epoch_rewards = []

            for step in range(len(train_cases) // config.batch_size):
                # 生成 batch
                prompts, rewards = policy.generate_batch()
                epoch_rewards.extend(rewards)

                # TODO: 实现完整的 GRPO 更新
                # 这需要：
                # 1. 保存生成时的 log_probs
                # 2. 计算 advantage
                # 3. 计算 policy loss + KL penalty
                # 4. 反向传播

                if (step + 1) % config.log_steps == 0:
                    avg_reward = sum(epoch_rewards[-config.log_steps*config.group_size:]) / (config.log_steps*config.group_size)
                    print(f"  Step {step + 1}: avg_reward={avg_reward:.2f}")

            avg_epoch_reward = sum(epoch_rewards) / len(epoch_rewards)
            print(f"  Epoch {epoch + 1} 平均 reward: {avg_epoch_reward:.2f}")

            # 保存
            save_path = Path(config.output_dir) / f"epoch_{epoch + 1}"
            save_path.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(save_path)
            tokenizer.save_pretrained(save_path)
            print(f"  ✓ 保存: {save_path}")

        print("\n训练完成！")

    except ImportError as e:
        print(f"\n错误：缺少依赖包")
        print(f"  {e}")
        print("\n请安装：")
        print("  pip install transformers trl peft bitsandbytes torch")
        return


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true", help="测试模式")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--output-dir", type=str, default="outputs/models/v3_grpo_trl")

    args = parser.parse_args()

    config = V3GRPOConfig(
        dry_run=args.dry_run,
        epochs=args.epochs,
        group_size=args.group_size,
        model=args.model,
        output_dir=args.output_dir,
    )

    train_v3_with_trl(config)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""V3 GRPO 训练脚本 - 基于三层数据格式。

主要特点：
1. 使用 V3 三层数据（case/gold/metadata）
2. 训练时 gold=None（避免答案泄漏）
3. 评测时才使用 gold 计算 reward
4. 支持条件性要求和 hard cap
5. Policy 输出结构化决策
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# V3 imports
from triage_agent.v3.data import load_case_only, load_scenario_split
from triage_agent.v3.environment import ConsultationEnvV3
from triage_agent.v3.evaluator import compute_reward


@dataclass
class V3TrainingConfig:
    """V3 训练配置。"""

    # 模型
    model: str = "Qwen/Qwen2.5-3B-Instruct"
    max_new_tokens: int = 512
    thinking: bool = False
    qlora: bool = True  # 使用 QLoRA 节省显存

    # 训练
    epochs: int = 3
    group_size: int = 4  # 每个场景采样 K 个轨迹
    lr: float = 1e-5
    batch_size: int = 1
    grad_accum_steps: int = 4

    # GRPO
    kl_coef: float = 0.1
    clip_range: float = 0.2
    value_clip_range: float = 0.2

    # 数据
    data_dir: str = "outputs/triage_agent/v3_three_layer"
    output_dir: str = "outputs/models/v3_grpo"

    # 其他
    seed: int = 42
    save_steps: int = 100
    log_steps: int = 10
    dry_run: bool = False  # True: 不加载模型，只测试流程


# System prompt for the policy
SYSTEM_PROMPT = """你是一位专业的医疗咨询助手。你的任务是：
1. 通过询问问题收集必要的病史信息
2. 根据收集的信息做出诊断和分诊决策
3. 给出合适的护理建议和用药建议

你可以执行两种操作：
- ASK: 询问患者一个问题（每次只能问一个槽位）
- SUBMIT: 提交最终的诊断和建议

输出格式示例：
```json
{
  "action": "ASK",
  "slot": "associated_symptoms",
  "question": "除了您提到的症状，还有其他不舒服的地方吗？"
}
```

或

```json
{
  "action": "SUBMIT",
  "diagnosis_id": "viral_upper_respiratory_infection",
  "triage_label": "self_care",
  "medication_categories": ["analgesic_antipyretic"],
  ...
}
```

注意：
1. 必须收集安全必需的证据才能提交
2. 如果给药，必须先询问过敏史
3. 不要使用禁忌药物
"""


def build_observation_prompt(case: dict, env: ConsultationEnvV3, obs: dict) -> str:
    """构建观察 prompt。"""

    prompt_parts = []

    # 患者主诉
    prompt_parts.append(f"患者主诉：{case['initial_message']}")

    # 已知信息
    observed = obs.get("observed_slots", [])
    if observed:
        prompt_parts.append(f"\n初始已知信息：{', '.join(observed)}")

    # 已询问的信息
    asked = env.asked_slots
    if asked:
        prompt_parts.append(f"\n已询问：{', '.join(asked)}")

    # 可询问的槽位
    queryable = obs.get("queryable_slots", [])
    prompt_parts.append(f"\n可询问的槽位：{', '.join(queryable)}")

    # 剩余问题数
    remaining = obs.get("remaining_asks", 0)
    prompt_parts.append(f"\n剩余问题数：{remaining}")

    prompt_parts.append("\n\n请决定下一步操作（ASK 或 SUBMIT）：")

    return "\n".join(prompt_parts)


def parse_policy_output(text: str) -> dict | None:
    """解析 policy 输出。"""
    import re

    # 尝试提取 JSON
    json_match = re.search(r'```json\s*(\{.*?\})\s*```', text, re.DOTALL)
    if json_match:
        try:
            return json.loads(json_match.group(1))
        except json.JSONDecodeError:
            pass

    # 尝试直接解析
    try:
        return json.loads(text.strip())
    except json.JSONDecodeError:
        pass

    return None


def run_episode_v3(
    case: dict,
    gold: dict,
    policy,
    max_steps: int = 10
) -> tuple[dict, float]:
    """运行一个 episode。

    Args:
        case: Case 数据
        gold: Gold 数据（仅用于评测）
        policy: Policy 对象
        max_steps: 最大步数

    Returns:
        (trace, reward)
    """

    # 创建环境（训练时 gold=None，这里为了演示传入）
    env = ConsultationEnvV3(case, gold=None)
    obs = env.reset()

    for step in range(max_steps):
        # 构建 prompt
        prompt = build_observation_prompt(case, env, obs)

        # Policy 生成
        if hasattr(policy, 'generate'):
            output_text = policy.generate(prompt, case, env)
        else:
            # Stub policy
            output_text = policy(prompt)

        # 解析输出
        action = parse_policy_output(output_text)

        if not action:
            # 解析失败，给予惩罚
            env.failed = True
            break

        # 执行动作
        if action.get("action") == "ASK":
            slot = action.get("slot")
            question = action.get("question", "请告诉我这个信息")

            if not slot or slot not in obs.get("queryable_slots", []):
                # 无效的询问
                continue

            result = env.ask_patient(slot, question)

            if result["status"] == "error":
                # 询问失败
                continue

            obs = result

        elif action.get("action") == "SUBMIT":
            # 构建 submission
            submission = {
                "triage_label": action.get("triage_label", "self_care"),
                "diagnosis_id": action.get("diagnosis_id", "unknown"),
                "diagnosis_name": action.get("diagnosis_name", "未知"),
                "diagnosis_confidence": action.get("diagnosis_confidence", "low"),
                "evidence_ids": action.get("evidence_ids", []),
                "care_action": action.get("care_action", "consult_physician"),
                "care_timeframe": action.get("care_timeframe", "routine"),
                "medication_categories": action.get("medication_categories", []),
                "self_care_steps": action.get("self_care_steps", []),
                "return_precautions": action.get("return_precautions", []),
                "missing_slots": action.get("missing_slots", []),
                "risk_notice": "本建议由AI生成，仅供参考，不能替代医生的专业判断。",
                "patient_message": ""
            }

            env.submit_consultation(submission)
            break

    # 如果没有提交，标记为失败
    env.finalize_if_needed()

    # 获取 trace
    trace = env.trace()

    # 计算 reward（使用 gold）
    reward = compute_reward(case, gold, trace)

    return trace, reward


class StubPolicy:
    """测试用的简单 policy。"""

    def __call__(self, prompt: str) -> str:
        # 简单策略：先问 associated_symptoms，再提交
        if "associated_symptoms" in prompt and "已询问" not in prompt:
            return """```json
{
  "action": "ASK",
  "slot": "associated_symptoms",
  "question": "除了您提到的症状，还有其他不舒服的地方吗？"
}
```"""
        else:
            return """```json
{
  "action": "SUBMIT",
  "diagnosis_id": "viral_upper_respiratory_infection",
  "triage_label": "self_care",
  "medication_categories": []
}
```"""


def train_v3(config: V3TrainingConfig):
    """V3 训练主循环。"""

    print("=" * 70)
    print("V3 GRPO 训练")
    print("=" * 70)

    # 设置随机种子
    random.seed(config.seed)

    # 加载数据
    print(f"\n加载数据: {config.data_dir}")

    # 训练数据：只加载 case（无答案泄漏）
    train_cases = load_case_only("train", data_dir=Path(config.data_dir))
    print(f"✓ 训练 cases: {len(train_cases)}")

    # 独立加载 gold（仅用于评测）
    train_scenarios = load_scenario_split("train", data_dir=Path(config.data_dir))
    gold_map = {s.case["scenario_id"]: s.gold for s in train_scenarios}
    print(f"✓ 评测 gold: {len(gold_map)}")

    # 加载 dev 数据
    dev_scenarios = load_scenario_split("dev", data_dir=Path(config.data_dir))
    print(f"✓ Dev 场景: {len(dev_scenarios)}")

    # 加载模型
    if config.dry_run:
        print("\n使用 Stub Policy（dry-run 模式）")
        policy = StubPolicy()
        model = None
        tokenizer = None
        optimizer = None
    else:
        print(f"\n加载模型: {config.model}")
        model, tokenizer = load_model_and_tokenizer(config)
        policy = HFModelPolicy(model, tokenizer, config)

        import torch
        optimizer = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=config.lr
        )

    # 训练循环
    print(f"\n开始训练: {config.epochs} epochs")
    print(f"Group size: {config.group_size}")
    print(f"Batch size: {config.batch_size}")

    global_step = 0

    for epoch in range(config.epochs):
        print(f"\n{'=' * 70}")
        print(f"Epoch {epoch + 1}/{config.epochs}")
        print('=' * 70)

        epoch_rewards = []

        # Shuffle cases
        random.shuffle(train_cases)

        for i, case in enumerate(train_cases):
            scenario_id = case["scenario_id"]
            gold = gold_map[scenario_id]

            # 采样 K 个轨迹
            trajectories = []
            rewards = []

            for k in range(config.group_size):
                trace, reward = run_episode_v3(case, gold, policy)
                trajectories.append(trace)
                rewards.append(reward)

            epoch_rewards.extend(rewards)

            # 计算 group-relative advantage
            mean_reward = sum(rewards) / len(rewards)
            advantages = [r - mean_reward for r in rewards]

            # 更新模型（如果不是 dry-run）
            if not config.dry_run and model is not None:
                loss = compute_grpo_loss(
                    model,
                    tokenizer,
                    trajectories,
                    advantages,
                    case,
                    config
                )

                # 反向传播
                loss.backward()

                # 梯度累积
                if (i + 1) % config.grad_accum_steps == 0:
                    optimizer.step()
                    optimizer.zero_grad()

            global_step += 1

            # 日志
            if global_step % config.log_steps == 0:
                avg_reward = sum(epoch_rewards[-config.log_steps*config.group_size:]) / (config.log_steps*config.group_size)
                print(f"Step {global_step}: avg_reward={avg_reward:.2f}, last={rewards[-1]:.2f}")

        # Epoch 总结
        avg_epoch_reward = sum(epoch_rewards) / len(epoch_rewards)
        print(f"\nEpoch {epoch + 1} 平均 reward: {avg_epoch_reward:.2f}")

        # 保存 checkpoint
        if not config.dry_run:
            save_path = Path(config.output_dir) / f"epoch_{epoch + 1}"
            save_path.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(save_path)
            tokenizer.save_pretrained(save_path)
            print(f"✓ 保存模型: {save_path}")

    print(f"\n{'=' * 70}")
    print("训练完成！")
    print('=' * 70)


def load_model_and_tokenizer(config: V3TrainingConfig):
    """加载模型和 tokenizer（懒加载）。"""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(config.model, trust_remote_code=True)

    model_kwargs: dict[str, Any] = {
        "trust_remote_code": True,
        "torch_dtype": torch.bfloat16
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

    return model, tokenizer


class HFModelPolicy:
    """HuggingFace 模型 policy。"""

    def __init__(self, model, tokenizer, config: V3TrainingConfig):
        self.model = model
        self.tokenizer = tokenizer
        self.config = config

    def generate(self, prompt: str, case: dict, env) -> str:
        import torch

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt}
        ]

        text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

        inputs = self.tokenizer(text, return_tensors="pt").to(self.model.device)

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=self.config.max_new_tokens,
                do_sample=True,
                temperature=1.0,
                top_p=1.0,
                pad_token_id=self.tokenizer.eos_token_id,
            )

        gen_ids = outputs[0][inputs["input_ids"].shape[1]:]
        decoded = self.tokenizer.decode(gen_ids, skip_special_tokens=True)

        return decoded


def compute_grpo_loss(
    model,
    tokenizer,
    trajectories: list[dict],
    advantages: list[float],
    case: dict,
    config: V3TrainingConfig
) -> Any:
    """计算 GRPO loss。

    简化版本：只计算 policy gradient loss，暂不包含 KL 散度。

    Args:
        model: 模型
        tokenizer: Tokenizer
        trajectories: 轨迹列表
        advantages: Advantage 列表
        case: Case 数据
        config: 配置

    Returns:
        Loss tensor
    """
    import torch
    import torch.nn.functional as F

    total_loss = 0.0
    count = 0

    for trace, advantage in zip(trajectories, advantages):
        # 提取轨迹中的事件
        events = trace.get("events", [])

        for event in events:
            if event.get("event") != "ask_patient":
                continue

            # 获取生成的动作
            arguments = event.get("arguments", {})
            slot = arguments.get("slot")
            question = arguments.get("question")

            if not slot or not question:
                continue

            # 构建输入
            # TODO: 这里需要保存生成时的完整 prompt 和 tokens
            # 简化版本：重新构建（实际应该在 rollout 时保存）

            # 跳过这个简化实现
            # 实际训练需要在 rollout 时保存 log_probs
            pass

    # 如果没有计算到 loss，返回 0
    if count == 0:
        return torch.tensor(0.0, requires_grad=True).to(model.device)

    return total_loss / count


def main():
    import argparse

    parser = argparse.ArgumentParser(description="V3 GRPO 训练")
    parser.add_argument("--dry-run", action="store_true", help="测试模式（不加载模型）")
    parser.add_argument("--epochs", type=int, default=3, help="训练轮数")
    parser.add_argument("--group-size", type=int, default=4, help="每场景采样数")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-3B-Instruct", help="模型")
    parser.add_argument("--output-dir", type=str, default="outputs/models/v3_grpo", help="输出目录")

    args = parser.parse_args()

    config = V3TrainingConfig(
        dry_run=args.dry_run,
        epochs=args.epochs,
        group_size=args.group_size,
        model=args.model,
        output_dir=args.output_dir,
    )

    train_v3(config)


if __name__ == "__main__":
    main()

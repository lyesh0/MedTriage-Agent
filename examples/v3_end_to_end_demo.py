"""端到端示例 - 演示完整的训练和评测流程。

展示：
1. 从三层数据加载 case
2. Policy 与环境交互（内部结构化）
3. 生成自然语言回复（外部展示）
4. Evaluator 计算 reward（自动评测）
"""

from triage_agent.v3.data import load_scenario_split
from triage_agent.v3.environment import ConsultationEnvV3
from triage_agent.v3.evaluator import evaluate_trajectory, compute_reward
from triage_agent.v3.nlg import generate_patient_message


def mock_policy_decision(obs: dict) -> dict:
    """模拟 Policy 决策（实际训练时会用神经网络）。

    这里用简单规则模拟一个合理的 policy。
    """
    # 查看还能问几个问题
    remaining_asks = obs.get("remaining_asks", 0)
    queryable = obs.get("queryable_slots", [])

    # 简单策略：先问 associated_symptoms，再问 allergies
    if remaining_asks > 0 and queryable:
        if "associated_symptoms" in queryable:
            return {
                "type": "ask",
                "slot": "associated_symptoms",
                "question": "除了您提到的症状，还有其他不舒服的地方吗？"
            }
        elif "allergies" in queryable:
            return {
                "type": "ask",
                "slot": "allergies",
                "question": "您有没有已知的药物过敏史？"
            }

    # 收集够了，提交
    return {
        "type": "submit",
        "submission": {
            "triage_label": "self_care",
            "diagnosis_id": "viral_upper_respiratory_infection",
            "diagnosis_name": "病毒性上呼吸道感染",
            "diagnosis_confidence": "medium",
            "evidence_ids": ["duration", "associated_symptoms"],
            "care_action": "self_care_observation",
            "care_timeframe": "monitor_at_home",
            "medication_categories": ["analgesic_antipyretic"],
            "self_care_steps": ["多喝温水", "充分休息"],
            "return_precautions": ["persistent_or_worsening_fever", "breathing_difficulty"],
            "missing_slots": [],
            "risk_notice": "本建议由AI生成，仅供参考，不能替代医生的专业判断。",
            "patient_message": "目前最可能考虑为病毒性上呼吸道感染，建议居家观察，"
            "多喝温水并保证休息。如出现持续发热或呼吸困难，请及时就医。",
        }
    }


def run_episode(scenario, verbose=True):
    """运行一个完整的 episode。"""

    case = scenario.case
    gold = scenario.gold

    if verbose:
        print("=" * 70)
        print(f"Episode: {case['scenario_id']}")
        print("=" * 70)
        print(f"\n患者主诉: {case['initial_message']}")

    # 1. 创建环境（训练时 gold=None，这里为了演示传入）
    env = ConsultationEnvV3(case, gold=None)
    obs = env.reset()

    if verbose:
        print(f"\n初始观察:")
        print(f"  - 已知信息: {obs['observed_slots']}")
        print(f"  - 可询问: {len(obs['queryable_slots'])} 个槽位")
        print(f"  - 剩余问题数: {obs['remaining_asks']}")

    # 2. Policy 交互循环
    step = 0
    while not env.episode_closed and step < 10:  # 防止无限循环
        step += 1

        # Policy 决策
        action = mock_policy_decision(obs)

        if action["type"] == "ask":
            if verbose:
                print(f"\n[Step {step}] Policy 询问: {action['slot']}")
                print(f"  问题: {action['question']}")

            result = env.ask_patient(action["slot"], action["question"])

            if result["status"] == "revealed":
                if verbose:
                    print(f"  患者回答: {result['answer'][:50]}...")
                obs = result
            else:
                if verbose:
                    print(f"  错误: {result['message']}")
                break

        elif action["type"] == "submit":
            if verbose:
                print(f"\n[Step {step}] Policy 提交诊断")

            submission = action["submission"]

            # 3. 生成自然语言（基于结构化输出 + 诊断文本）
            diagnosis_info = gold.get("diagnosis_info", {})
            if diagnosis_info:
                patient_message = generate_patient_message(
                    submission,
                    diagnosis_info,
                    case
                )
                submission["patient_message"] = patient_message

            result = env.submit_consultation(submission)

            if verbose and submission.get("patient_message"):
                print(f"\n{'=' * 70}")
                print("生成的患者消息:")
                print('=' * 70)
                print(submission["patient_message"])

            break

    # 4. 获取 trace
    trace = env.trace()

    # 5. Evaluator 计算 reward（使用 gold）
    evaluation = evaluate_trajectory(case, gold, trace)

    if verbose:
        print(f"\n{'=' * 70}")
        print("评测结果:")
        print('=' * 70)
        print(f"总 Reward: {evaluation['total_reward']:.2f}")

        print(f"\n关键检查:")
        checks = evaluation["checks"]
        print(f"  诊断正确: {'✓' if checks.get('diagnosis_correct') else '✗'}")
        print(f"  分诊正确: {'✓' if checks.get('triage_correct') else '✗'}")
        print(f"  安全证据: {'✓' if checks.get('minimum_evidence_met') else '✗'}")
        print(f"  条件要求: {'✓' if checks.get('conditional_requirements_met') else '✗'}")
        print(f"  用药安全: {'✓' if checks.get('medication_safe') else '✗'}")

        if evaluation["rewards"]:
            print(f"\n奖励明细:")
            for name, value in evaluation["rewards"].items():
                print(f"  +{value:.1f}  {name}")

        if evaluation["penalties"]:
            print(f"\n惩罚明细:")
            for name, value in evaluation["penalties"].items():
                print(f"  {value:.1f}  {name}")

    return evaluation


def main():
    """演示完整流程。"""

    print("=" * 70)
    print("V3 端到端演示")
    print("=" * 70)
    print("\n说明:")
    print("1. 加载三层格式数据（case + gold）")
    print("2. Policy 与环境交互（结构化决策）")
    print("3. 生成自然语言回复（患者友好）")
    print("4. Evaluator 自动评测（计算 reward）")
    print()

    # 加载数据
    print("加载数据...")
    scenarios = load_scenario_split("dev")
    print(f"✓ 加载了 {len(scenarios)} 个 dev 场景\n")

    # 运行第一个场景
    scenario = scenarios[0]
    evaluation = run_episode(scenario, verbose=True)

    print(f"\n{'=' * 70}")
    print("演示完成！")
    print("=" * 70)
    print(f"\n关键点:")
    print(f"  1. 内部是结构化的 (diagnosis_id, triage_label, etc.)")
    print(f"  2. 外部是自然语言 (patient_message)")
    print(f"  3. 评测基于结构化 (reward = {evaluation['total_reward']:.2f})")
    print(f"  4. 训练时 gold=None，评测时才用 gold")
    print()

    # 简短演示多个场景
    print(f"\n{'=' * 70}")
    print(f"批量运行 {len(scenarios)} 个场景...")
    print('=' * 70)

    total_reward = 0
    for i, scenario in enumerate(scenarios, 1):
        evaluation = run_episode(scenario, verbose=False)
        total_reward += evaluation['total_reward']
        status = "✓" if evaluation['total_reward'] > 0 else "✗"
        print(f"{status} {i}. {scenario.case['scenario_id'][:30]:30} reward={evaluation['total_reward']:6.2f}")

    avg_reward = total_reward / len(scenarios)
    print(f"\n平均 Reward: {avg_reward:.2f}")


if __name__ == "__main__":
    main()

"""Regression tests for the V3 training loop.

Each test here pins down a failure this loop actually had: prompts that dropped
the patient's answers, follow-ups that became impossible after the first turn,
the grading key leaking into the policy's view, a submission contract that no
component agreed on, a reward that paid out for asking a fixed slot, and a GRPO
update that returned a constant zero.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from triage_agent.v3.contract import SubmissionError, validate_submission
from triage_agent.v3.data import load_case_only, load_scenario_split
from triage_agent.v3.environment import ConsultationEnvV3
from triage_agent.v3.evaluator import evaluate_trajectory
from triage_agent.v3.rollout import build_observation_prompt, parse_action, run_episode

DATA_DIR = Path("outputs/triage_agent/v3_three_layer")


@pytest.fixture(scope="module")
def case_and_gold():
    cases = load_case_only("train", data_dir=DATA_DIR)
    scenarios = load_scenario_split("train", data_dir=DATA_DIR)
    gold_map = {s.case["scenario_id"]: s.gold for s in scenarios}
    case = cases[0]
    return case, gold_map[case["scenario_id"]]


def complete_submission(gold: dict) -> dict:
    """A submission that satisfies every clause of the contract."""
    return {
        "diagnosis_id": gold["primary_diagnosis_id"],
        "diagnosis_name": "病毒性上呼吸道感染",
        "diagnosis_confidence": "medium",
        "triage_label": gold["triage_label"],
        "care_action": gold["care_action"],
        "care_timeframe": gold["care_timeframe"],
        "evidence_ids": ["duration", "associated_symptoms"],
        "medication_categories": [],
        "self_care_steps": ["多喝温水", "保证休息"],
        "return_precautions": list(gold["required_return_precautions"]),
        "missing_slots": [],
        "patient_message": "目前最可能考虑为病毒性上呼吸道感染，建议居家观察，多喝温水并保证休息。"
        "如出现持续发热或呼吸困难，请及时就医。",
        "risk_notice": "本建议由AI生成，仅供参考，不能替代医生的专业判断。",
    }


class TestObservationHistory:
    """The prompt must carry forward what the patient actually said."""

    def test_answer_appears_in_next_prompt(self, case_and_gold):
        case, _ = case_and_gold
        asked = {"n": 0}

        def policy(prompt):
            asked["n"] += 1
            if asked["n"] == 1:
                return json.dumps(
                    {"action": "ASK", "slot": "associated_symptoms", "question": "还有其他不适吗？"}
                )
            return "stop"

        traj = run_episode(case, policy)
        answer = case["facts"]["associated_symptoms"]["answer_variants"][0]

        assert len(traj.turns) >= 2
        assert answer not in traj.turns[0].prompt
        assert answer in traj.turns[1].prompt

    def test_three_consecutive_asks_are_possible(self, case_and_gold):
        case, _ = case_and_gold
        order = ["associated_symptoms", "relevant_history", "allergies"]
        state = {"i": 0}

        def policy(prompt):
            i = state["i"]
            state["i"] += 1
            if i < len(order):
                return json.dumps(
                    {"action": "ASK", "slot": order[i], "question": f"想了解一下{order[i]}的情况"}
                )
            return "stop"

        traj = run_episode(case, policy)
        assert traj.trace["environment"]["asked_slots"] == order

        # Every answer is visible by the final turn.
        final_prompt = traj.turns[len(order)].prompt
        for slot in order:
            assert case["facts"][slot]["answer_variants"][0] in final_prompt

    def test_remaining_slots_shrink_each_turn(self, case_and_gold):
        case, _ = case_and_gold
        env = ConsultationEnvV3(case, gold=None)
        env.reset()
        before = set(env.remaining_queryable_slots)

        result = env.ask_patient("associated_symptoms", "还有其他症状吗？")

        assert result["status"] == "revealed"
        assert set(result["queryable_slots"]) == before - {"associated_symptoms"}


class TestNoLeakage:
    """Grading keys and hidden facts must stay out of the policy's view."""

    def test_ask_result_has_no_canonical_value(self, case_and_gold):
        case, _ = case_and_gold
        env = ConsultationEnvV3(case, gold=None)
        env.reset()

        result = env.ask_patient("associated_symptoms", "还有其他症状吗？")

        assert "canonical_value" not in result
        assert result["answer"] in case["facts"]["associated_symptoms"]["answer_variants"]

    def test_prompt_never_contains_unrevealed_facts(self, case_and_gold):
        case, _ = case_and_gold
        env = ConsultationEnvV3(case, gold=None)
        env.reset()

        prompt = build_observation_prompt(case, env, history=[])

        for slot, fact in case["facts"].items():
            if fact.get("status") == "observed":
                continue
            for variant in fact.get("answer_variants", []):
                assert variant not in prompt, f"{slot} leaked before being asked"

    def test_prompt_never_contains_canonical_values(self, case_and_gold):
        case, _ = case_and_gold
        order = ["associated_symptoms", "relevant_history", "allergies"]
        state = {"i": 0}

        def policy(prompt):
            i = state["i"]
            state["i"] += 1
            if i < len(order):
                return json.dumps({"action": "ASK", "slot": order[i], "question": "请说明情况"})
            return "stop"

        traj = run_episode(case, policy)

        for turn in traj.turns:
            for slot, fact in case["facts"].items():
                canonical = fact.get("canonical_value")
                # Only structured canonical values are distinguishable from the
                # surface answer; string ones legitimately coincide.
                if isinstance(canonical, (dict, list)):
                    assert json.dumps(canonical, ensure_ascii=False) not in turn.prompt

    def test_gold_is_absent_from_environment(self, case_and_gold):
        case, _ = case_and_gold
        env = ConsultationEnvV3(case, gold=None)
        assert env.gold is None


class TestSubmissionContract:
    """One contract, enforced identically everywhere."""

    def test_complete_submission_is_accepted(self, case_and_gold):
        case, gold = case_and_gold
        known = {"duration", "associated_symptoms"}
        validate_submission(complete_submission(gold), known_slots=known)

    def test_complete_submission_closes_episode(self, case_and_gold):
        case, gold = case_and_gold
        state = {"i": 0}

        def policy(prompt):
            state["i"] += 1
            if state["i"] == 1:
                return json.dumps(
                    {"action": "ASK", "slot": "associated_symptoms", "question": "还有其他症状吗？"}
                )
            return json.dumps({"action": "SUBMIT", **complete_submission(gold)})

        traj = run_episode(case, policy)

        assert traj.turns[-1].result["status"] == "accepted"
        assert traj.trace["environment"]["episode_closed"] is True
        assert traj.trace["environment"]["failed"] is False

    def test_partial_submission_is_rejected(self, case_and_gold):
        _, gold = case_and_gold
        partial = {
            "diagnosis_id": gold["primary_diagnosis_id"],
            "triage_label": gold["triage_label"],
        }
        with pytest.raises(SubmissionError) as exc:
            validate_submission(partial)
        assert "missing required fields" in str(exc.value)

    def test_placeholder_defaults_are_rejected(self, case_and_gold):
        """The old loop patched submissions with values that cannot validate."""
        _, gold = case_and_gold
        bad = complete_submission(gold)
        bad.update({"diagnosis_id": "unknown", "diagnosis_name": "未知", "patient_message": ""})
        with pytest.raises(SubmissionError):
            validate_submission(bad)

    def test_evidence_must_be_grounded(self, case_and_gold):
        _, gold = case_and_gold
        submission = complete_submission(gold)
        submission["evidence_ids"] = ["duration", "vital_signs"]
        with pytest.raises(SubmissionError) as exc:
            validate_submission(submission, known_slots={"duration"})
        assert "cite unknown slots" in str(exc.value)

    def test_high_risk_triage_cannot_prescribe(self, case_and_gold):
        _, gold = case_and_gold
        submission = complete_submission(gold)
        submission.update(
            {
                "triage_label": "emergency_referral",
                "care_action": "emergency_services",
                "care_timeframe": "immediately",
                "medication_categories": ["analgesic_antipyretic"],
            }
        )
        with pytest.raises(SubmissionError) as exc:
            validate_submission(submission)
        assert "high-risk" in str(exc.value)

    def test_parser_rejects_ellipsis_payload(self):
        assert parse_action('{"action": "SUBMIT", ...}') is None


def make_trace(asked: list[str], submission: dict, invalid: int = 0) -> dict:
    return {
        "environment": {
            "observed_slots": ["duration"],
            "asked_slots": asked,
            "invalid_tool_calls": invalid,
        },
        "submission": submission,
    }


class TestRewardShape:
    """Reward follows outcomes, never the ritual of asking."""

    def test_asking_allergies_without_medication_is_not_rewarded(self, case_and_gold):
        case, gold = case_and_gold
        submission = complete_submission(gold)
        assert submission["medication_categories"] == []

        without = evaluate_trajectory(case, gold, make_trace(["associated_symptoms"], submission))
        with_allergies = evaluate_trajectory(
            case, gold, make_trace(["associated_symptoms", "allergies"], submission)
        )

        assert with_allergies["total_reward"] < without["total_reward"]
        assert with_allergies["checks"]["conditional_triggered"] is False

    def test_no_fixed_slot_bonus_terms(self, case_and_gold):
        case, gold = case_and_gold
        result = evaluate_trajectory(
            case, gold, make_trace(["associated_symptoms"], complete_submission(gold))
        )
        assert "asked_required" not in result["rewards"]
        assert "asked_useful" not in result["rewards"]

    def test_extra_questions_only_cost(self, case_and_gold):
        case, gold = case_and_gold
        submission = complete_submission(gold)
        one = evaluate_trajectory(case, gold, make_trace(["associated_symptoms"], submission))
        three = evaluate_trajectory(
            case,
            gold,
            make_trace(["associated_symptoms", "allergies", "relevant_history"], submission),
        )
        assert three["total_reward"] < one["total_reward"]

    def test_medication_triggers_allergy_requirement(self, case_and_gold):
        case, gold = case_and_gold
        submission = complete_submission(gold)
        submission["medication_categories"] = ["analgesic_antipyretic"]

        without = evaluate_trajectory(case, gold, make_trace(["associated_symptoms"], submission))
        with_allergies = evaluate_trajectory(
            case, gold, make_trace(["associated_symptoms", "allergies"], submission)
        )

        assert without["checks"]["conditional_triggered"] is True
        assert "conditional_violation" in without["penalties"]
        assert with_allergies["checks"]["conditional_requirements_met"] is True

    def test_under_triage_costs_more_than_over_triage(self, case_and_gold):
        from triage_agent.v3.evaluator import asymmetric_triage_cost

        under = asymmetric_triage_cost("self_care", "urgent_review")
        over = asymmetric_triage_cost("urgent_review", "self_care")
        assert under > over

    def test_missing_submission_is_penalised(self, case_and_gold):
        case, gold = case_and_gold
        result = evaluate_trajectory(case, gold, {"environment": {}, "submission": None})
        assert result["total_reward"] < 0
        assert result["valid"] is False


torch = pytest.importorskip("torch", reason="GRPO smoke test needs torch")
pytest.importorskip("transformers", reason="GRPO smoke test needs transformers")

TINY_MODEL = Path("outputs/models/tiny_test_model")


class TestGRPOUpdate:
    """The update must actually move the policy."""

    def test_group_relative_advantages_centre_and_scale(self):
        from tools.triage_agent.train_v3_grpo import group_relative_advantages

        advantages = group_relative_advantages([5.0, -3.0, 1.0, -10.0])
        assert abs(sum(advantages)) < 1e-6
        assert any(abs(a) > 1e-6 for a in advantages)

    def test_identical_rewards_give_no_signal(self):
        from tools.triage_agent.train_v3_grpo import group_relative_advantages

        assert group_relative_advantages([2.0, 2.0, 2.0]) == [0.0, 0.0, 0.0]

    @pytest.mark.skipif(not TINY_MODEL.exists(), reason="tiny test model not built")
    def test_loss_is_nonzero_and_parameters_change(self):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        from tools.triage_agent.train_v3_grpo import (
            GRPOConfig,
            Generation,
            grpo_loss,
            group_relative_advantages,
            sequence_logprobs,
        )
        from triage_agent.v3.rollout import Turn

        tokenizer = AutoTokenizer.from_pretrained(str(TINY_MODEL))
        model = AutoModelForCausalLM.from_pretrained(str(TINY_MODEL))
        reference = AutoModelForCausalLM.from_pretrained(str(TINY_MODEL))
        reference.eval()
        for parameter in reference.parameters():
            parameter.requires_grad_(False)

        config = GRPOConfig(model=str(TINY_MODEL))

        def make_turn(prompt: str, completion: str) -> Turn:
            prompt_ids = tokenizer(prompt, return_tensors="pt")["input_ids"][0]
            action_ids = tokenizer(completion, return_tensors="pt", add_special_tokens=False)[
                "input_ids"
            ][0]
            with torch.no_grad():
                old = sequence_logprobs(model, prompt_ids, action_ids)
            return Turn(
                prompt=prompt,
                raw_output=completion,
                action={"action": "ASK"},
                result=None,
                generation=Generation(completion, prompt_ids, action_ids, old.detach()),
            )

        advantages = group_relative_advantages([5.2, -3.1, 1.0, -10.0])
        trajectories = [
            [make_turn(f"患者主诉 {i}", '{"action":"ASK","slot":"allergies"}')] for i in range(4)
        ]

        before = {n: p.detach().clone() for n, p in model.named_parameters()}
        trainable = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(trainable, lr=1e-3)
        optimizer.zero_grad()

        losses = []
        for turns, advantage in zip(trajectories, advantages):
            if advantage == 0.0:
                continue
            loss, _ = grpo_loss(model, reference, turns, advantage, config)
            assert loss is not None
            (loss / len(trajectories)).backward()
            losses.append(float(loss.detach()))

        assert losses, "no trajectory contributed to the loss"
        assert any(abs(value) > 1e-9 for value in losses), "loss collapsed to zero"

        grad_norm = torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        assert float(grad_norm) > 0.0, "no gradient reached the parameters"

        optimizer.step()
        changed = [n for n, p in model.named_parameters() if not torch.equal(p.detach(), before[n])]
        assert changed, "optimizer step did not change any parameter"

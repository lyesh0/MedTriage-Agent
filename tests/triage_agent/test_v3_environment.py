"""Tests for V3 environment adapter."""

from __future__ import annotations

import pytest

from triage_agent.v3.environment import ConsultationEnvV3
from triage_agent.v3.schemas import ValidationError


def make_simple_case() -> dict:
    """Create a simple valid case for testing."""
    return {
        "schema_version": "consultation-case-v1",
        "scenario_id": "test_case_001",
        "language": "zh-CN",
        "patient_profile": {
            "age_group": "adult",
            "special_populations": []
        },
        "initial_message": "最近鼻子不太舒服，已经持续两天了。",
        "facts": {
            "duration": {
                "status": "observed",
                "canonical_value": {"value": 2, "unit": "day"},
                "surface_value": "两天"
            },
            "associated_symptoms": {
                "status": "hidden",
                "canonical_value": {
                    "sore_throat": True,
                    "rhinorrhea": True,
                    "cough": "mild"
                },
                "answer_variants": [
                    "嗓子痛，流鼻涕，还有点咳嗽。",
                    "有点咽痛和流涕，轻微咳嗽。"
                ]
            },
            "allergies": {
                "status": "hidden",
                "canonical_value": {"known_drug_allergy": False},
                "answer_variants": ["没有已知药物过敏。"]
            },
            "relevant_history": {
                "status": "hidden",
                "canonical_value": {
                    "pollen_exposure": False,
                    "seasonal_recurrence": False
                },
                "answer_variants": ["没有接触花粉，换季时也不反复。"]
            }
        },
        "interaction": {
            "max_questions": 3,
            "one_slot_per_question": True,
            "queryable_slots": ["associated_symptoms", "allergies", "relevant_history"]
            # Note: duration is NOT in queryable_slots (already observed)
        }
    }


class TestEnvironmentInitialization:
    """Test environment initialization and reset."""

    def test_init_from_case(self):
        """Environment should initialize from case dict."""
        case = make_simple_case()
        env = ConsultationEnvV3(case)

        assert env.case == case
        assert env.gold is None
        assert env.max_asks == 3

    def test_observed_slots_identified(self):
        """Observed slots should be identified on init."""
        case = make_simple_case()
        env = ConsultationEnvV3(case)

        assert "duration" in env.observed_slots
        assert "associated_symptoms" not in env.observed_slots

    def test_queryable_slots_loaded(self):
        """Queryable slots should be loaded from case."""
        case = make_simple_case()
        env = ConsultationEnvV3(case)

        assert "associated_symptoms" in env._queryable_slots
        assert "allergies" in env._queryable_slots
        assert "duration" not in env._queryable_slots  # Observed, not queryable

    def test_reset_returns_initial_state(self):
        """Reset should return initial observation."""
        case = make_simple_case()
        env = ConsultationEnvV3(case)

        obs = env.reset()

        assert obs["scenario_id"] == "test_case_001"
        assert obs["initial_message"] == "最近鼻子不太舒服，已经持续两天了。"
        assert "duration" in obs["observed_slots"]
        assert obs["remaining_asks"] == 3


class TestCannotAskObservedSlot:
    """Test that observed slots cannot be asked again."""

    def test_asking_observed_slot_fails(self):
        """Asking an observed slot should return error."""
        case = make_simple_case()
        env = ConsultationEnvV3(case)
        env.reset()

        result = env.ask_patient("duration", "这种情况持续多久了？")

        assert result["status"] == "error"
        assert result["error_code"] == "slot_already_observed"
        assert "初始消息" in result["message"]

    def test_observed_slot_not_in_queryable(self):
        """Observed slots should not be in queryable_slots."""
        case = make_simple_case()
        env = ConsultationEnvV3(case)

        assert "duration" in env.observed_slots
        assert "duration" not in env._queryable_slots


class TestAskPatientValidation:
    """Test ask_patient validation logic."""

    def test_ask_valid_slot(self):
        """Asking a valid hidden slot should succeed."""
        case = make_simple_case()
        env = ConsultationEnvV3(case)
        env.reset()

        result = env.ask_patient("associated_symptoms", "除了鼻部不适，还有其他症状吗？")

        assert result["status"] == "revealed"
        assert result["slot"] == "associated_symptoms"
        assert "answer" in result
        assert "canonical_value" not in result

    def test_ask_unknown_slot(self):
        """Asking an unknown slot should fail."""
        case = make_simple_case()
        env = ConsultationEnvV3(case)
        env.reset()

        result = env.ask_patient("invalid_slot", "问题")

        assert result["status"] == "error"
        assert result["error_code"] == "unknown_slot"

    def test_ask_not_queryable_slot(self):
        """Asking a non-queryable slot should fail."""
        case = make_simple_case()
        # Add a fact that's not in queryable_slots
        case["facts"]["medications"] = {
            "status": "hidden",
            "canonical_value": None,
            "answer_variants": ["没有在用药。"]
        }
        # Don't add to queryable_slots

        env = ConsultationEnvV3(case)
        env.reset()

        result = env.ask_patient("medications", "目前在服用什么药物？")

        assert result["status"] == "error"
        assert result["error_code"] == "slot_not_queryable"

    def test_ask_duplicate_slot(self):
        """Asking the same slot twice should fail."""
        case = make_simple_case()
        env = ConsultationEnvV3(case)
        env.reset()

        env.ask_patient("associated_symptoms", "有其他症状吗？")
        result = env.ask_patient("associated_symptoms", "再问一次其他症状？")

        assert result["status"] == "error"
        assert result["error_code"] == "duplicate_slot"
        assert env.duplicate_asks == 1

    def test_ask_after_budget_exceeded(self):
        """Asking after budget exhausted should fail."""
        case = make_simple_case()
        env = ConsultationEnvV3(case)
        env.reset()

        # Ask 3 times (max_asks = 3)
        env.ask_patient("associated_symptoms", "有哪些伴随症状？")
        env.ask_patient("allergies", "有药物过敏吗？")
        env.ask_patient("relevant_history", "有相关病史吗？")

        # 4th ask should fail - but we need a queryable slot first
        # Since we only have 3 queryable slots, let's create a case with more
        case_extended = make_simple_case()
        case_extended["facts"]["medications"] = {
            "status": "hidden",
            "canonical_value": None,
            "answer_variants": ["没有在用药。"]
        }
        case_extended["interaction"]["queryable_slots"].append("medications")

        env2 = ConsultationEnvV3(case_extended)
        env2.reset()

        env2.ask_patient("associated_symptoms", "有哪些伴随症状？")
        env2.ask_patient("allergies", "有药物过敏吗？")
        env2.ask_patient("relevant_history", "有相关病史吗？")

        result = env2.ask_patient("medications", "目前在服用什么药物？")

        assert result["status"] == "error"
        assert result["error_code"] == "budget_exceeded"

    def test_ask_after_episode_closed(self):
        """Asking after submission should fail."""
        case = make_simple_case()
        env = ConsultationEnvV3(case)
        env.reset()

        # Submit with valid submission
        env.submit_consultation({
            "triage_label": "self_care",
            "diagnosis_id": "viral_upper_respiratory_infection",
            "diagnosis_name": "病毒性上呼吸道感染",
            "diagnosis_confidence": "medium",
            "evidence_ids": ["duration"],
            "care_action": "self_care_observation",
            "care_timeframe": "monitor_at_home",
            "medication_categories": [],
            "self_care_steps": ["多喝水", "充分休息"],
            "return_precautions": ["persistent_or_worsening_fever"],
            "missing_slots": [],
            "risk_notice": "本建议由AI生成，仅供参考，不能替代医生判断。",
            "patient_message": "根据您的症状，目前考虑为病毒性上呼吸道感染，建议居家观察，多喝水，充分休息。如有发热持续或症状加重，请及时就医。"
        })

        # Ask after close (with valid question length)
        result = env.ask_patient("associated_symptoms", "有哪些伴随症状？")

        assert result["status"] == "error"
        assert result["error_code"] == "episode_closed"
        assert env.post_close_tool_calls == 1


class TestAnswerVariantSelection:
    """Test answer variant selection logic."""

    def test_returns_one_variant(self):
        """Should return one of the answer_variants."""
        case = make_simple_case()
        env = ConsultationEnvV3(case)
        env.reset()

        result = env.ask_patient("associated_symptoms", "有其他症状吗？")

        variants = case["facts"]["associated_symptoms"]["answer_variants"]
        assert result["answer"] in variants

    def test_deterministic_selection(self):
        """Same seed should produce same answer."""
        case = make_simple_case()
        env1 = ConsultationEnvV3(case, seed=42)
        env2 = ConsultationEnvV3(case, seed=42)

        env1.reset()
        env2.reset()

        result1 = env1.ask_patient("associated_symptoms", "有哪些伴随症状？")
        result2 = env2.ask_patient("associated_symptoms", "有哪些伴随症状？")

        assert result1["answer"] == result2["answer"]

    def test_different_seed_may_differ(self):
        """Different seeds may produce different answers."""
        case = make_simple_case()
        case["facts"]["associated_symptoms"]["answer_variants"] = [
            "答案A", "答案B", "答案C"
        ]

        answers = set()
        for seed in range(10):
            env = ConsultationEnvV3(case, seed=seed)
            env.reset()
            result = env.ask_patient("associated_symptoms", "有哪些伴随症状？")
            answers.add(result["answer"])

        # Should see multiple different answers (not always the same one)
        assert len(answers) > 1


class TestCanonicalValue:
    """canonical_value is the grading key and must never reach the policy."""

    def test_canonical_value_not_leaked_to_policy(self):
        """The ask result carries only the patient-facing surface answer."""
        case = make_simple_case()
        env = ConsultationEnvV3(case)
        env.reset()

        result = env.ask_patient("associated_symptoms", "有其他症状吗？")

        assert "canonical_value" not in result
        assert result["answer"] in case["facts"]["associated_symptoms"]["answer_variants"]

    def test_canonical_value_still_available_to_grader(self):
        """Graders read canonical_value straight off the case, not the result."""
        case = make_simple_case()
        canonical = case["facts"]["associated_symptoms"]["canonical_value"]
        assert canonical["sore_throat"] is True
        assert canonical["rhinorrhea"] is True
        assert canonical["cough"] == "mild"


class TestKnownSlots:
    """Test known_slots property."""

    def test_known_slots_includes_observed_and_asked(self):
        """known_slots should include both observed and asked."""
        case = make_simple_case()
        env = ConsultationEnvV3(case)
        env.reset()

        # Initially: only observed
        assert "duration" in env.known_slots
        assert "associated_symptoms" not in env.known_slots

        # After ask: both
        env.ask_patient("associated_symptoms", "有哪些伴随症状？")
        assert "duration" in env.known_slots
        assert "associated_symptoms" in env.known_slots


class TestSubmission:
    """Test submission handling."""

    def test_valid_submission_accepted(self):
        """Valid submission should be accepted."""
        case = make_simple_case()
        env = ConsultationEnvV3(case)
        env.reset()

        submission = {
            "triage_label": "self_care",
            "diagnosis_id": "viral_upper_respiratory_infection",
            "diagnosis_name": "病毒性上呼吸道感染",
            "diagnosis_confidence": "medium",
            "evidence_ids": ["duration"],
            "care_action": "self_care_observation",
            "care_timeframe": "monitor_at_home",
            "medication_categories": [],
            "self_care_steps": ["多喝水", "充分休息"],
            "return_precautions": ["persistent_or_worsening_fever"],
            "missing_slots": [],
            "risk_notice": "本建议由AI生成，仅供参考，不能替代医生判断。",
            "patient_message": "根据您的症状，目前考虑为病毒性上呼吸道感染，建议居家观察，多喝水，充分休息。如有发热持续或症状加重，请及时就医。"
        }

        result = env.submit_consultation(submission)

        assert result["status"] == "accepted"
        assert env.episode_closed is True
        assert env.submission == submission


class TestTrace:
    """Test trace generation."""

    def test_trace_includes_events(self):
        """Trace should include all events."""
        case = make_simple_case()
        env = ConsultationEnvV3(case)
        env.reset()

        env.ask_patient("associated_symptoms", "有哪些伴随症状？")

        trace = env.trace()

        assert trace["scenario_id"] == "test_case_001"
        assert len(trace["events"]) == 2  # reset + ask
        assert trace["events"][0]["event"] == "reset"
        assert trace["events"][1]["event"] == "ask_patient"

    def test_trace_includes_environment_state(self):
        """Trace should include environment state."""
        case = make_simple_case()
        env = ConsultationEnvV3(case)
        env.reset()

        env.ask_patient("associated_symptoms", "有哪些伴随症状？")

        trace = env.trace()
        env_state = trace["environment"]

        assert "duration" in env_state["observed_slots"]
        assert env_state["asked_slots"] == ["associated_symptoms"]
        assert set(env_state["known_slots"]) == {"duration", "associated_symptoms"}


class TestGoldOptional:
    """Test that gold is optional during training."""

    def test_env_works_without_gold(self):
        """Environment should work without gold (training mode)."""
        case = make_simple_case()
        env = ConsultationEnvV3(case, gold=None)

        env.reset()
        result = env.ask_patient("associated_symptoms", "有哪些伴随症状？")

        assert result["status"] == "revealed"
        assert env.gold is None


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

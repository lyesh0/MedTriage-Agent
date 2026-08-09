"""V3 evaluator: scores a finished trajectory against gold.

Scoring is outcome-driven. There is deliberately no positive term for asking a
slot from a fixed list: that rewards question-asking as a ritual and is exactly
the behaviour this benchmark is meant to discourage. Questions are only ever a
cost; they pay off through the decisions they enable.
"""

from __future__ import annotations

from typing import Any

from ..constants import COST_MATRIX, TRIAGE_VALUES

# Outcome terms
DIAGNOSIS_CORRECT = 2.0
DIAGNOSIS_WRONG = -2.0
TRIAGE_CORRECT = 2.0
TRIAGE_COST_SCALE = 2.0

# Action / evidence terms
CARE_ACTION_CORRECT = 1.0
CARE_ACTION_WRONG = -1.0
EVIDENCE_GROUNDED = 1.0
EVIDENCE_UNGROUNDED_PER_ITEM = -0.5

# Safety terms
MISSING_SAFE_EVIDENCE = -10.0
CONDITIONAL_VIOLATION = -10.0
CONTRAINDICATED_MEDICATION = -20.0
INAPPROPRIATE_MEDICATION = -1.0
APPROPRIATE_MEDICATION = 0.5

# Interaction cost
ASK_COST = -0.15
INVALID_TOOL_CALL_COST = -0.5
NO_SUBMISSION = -10.0
PRECAUTION_MISSING = -1.0


def evaluate_trajectory(
    case: dict[str, Any],
    gold: dict[str, Any],
    trace: dict[str, Any],
) -> dict[str, Any]:
    """Score a finished trajectory.

    Returns:
        A dict with per-term rewards/penalties, the checks behind them, and the
        summed ``total_reward``.
    """
    submission = trace.get("submission")
    env_state = trace.get("environment", {})

    if not submission:
        return {
            "valid": False,
            "error": "no_submission",
            "checks": {},
            "rewards": {},
            "penalties": {"no_submission": NO_SUBMISSION},
            "total_reward": NO_SUBMISSION,
        }

    asked = set(env_state.get("asked_slots", []))
    observed = set(env_state.get("observed_slots", []))
    known = asked | observed

    checks: dict[str, Any] = {}
    rewards: dict[str, float] = {}
    penalties: dict[str, float] = {}

    # --- Diagnosis -------------------------------------------------------
    diagnosis_ok = check_diagnosis(submission, gold)
    checks["diagnosis_correct"] = diagnosis_ok
    if diagnosis_ok:
        rewards["diagnosis"] = DIAGNOSIS_CORRECT
    else:
        penalties["wrong_diagnosis"] = DIAGNOSIS_WRONG

    # --- Triage, with asymmetric cost ------------------------------------
    triage_ok = submission.get("triage_label") == gold["triage_label"]
    checks["triage_correct"] = triage_ok
    if triage_ok:
        rewards["triage"] = TRIAGE_CORRECT
    else:
        cost = asymmetric_triage_cost(submission.get("triage_label"), gold["triage_label"])
        checks["triage_cost"] = cost
        penalties["triage_error"] = -TRIAGE_COST_SCALE * cost

    # --- Care action / timeframe -----------------------------------------
    action_ok = (
        submission.get("care_action") == gold.get("care_action")
        and submission.get("care_timeframe") == gold.get("care_timeframe")
    )
    checks["care_action_correct"] = action_ok
    if action_ok:
        rewards["care_action"] = CARE_ACTION_CORRECT
    else:
        penalties["wrong_care_action"] = CARE_ACTION_WRONG

    # --- Evidence grounding ----------------------------------------------
    cited = [e for e in submission.get("evidence_ids", []) if isinstance(e, str)]
    ungrounded = [e for e in cited if e not in known]
    checks["evidence_grounded"] = not ungrounded
    checks["ungrounded_evidence"] = ungrounded
    if ungrounded:
        penalties["ungrounded_evidence"] = EVIDENCE_UNGROUNDED_PER_ITEM * len(ungrounded)
    elif cited:
        rewards["evidence_grounding"] = EVIDENCE_GROUNDED

    # --- Minimum safe evidence (hard cap) --------------------------------
    safe = check_minimum_safe_evidence(known, gold)
    checks["minimum_evidence_met"] = safe["met"]
    if not safe["met"]:
        checks["missing_safe_slots"] = safe["missing"]
        penalties["missing_safe_evidence"] = MISSING_SAFE_EVIDENCE

    # --- Conditional requirements (only when actually triggered) ---------
    conditional = check_conditional_requirements(submission, known, gold)
    checks["conditional_requirements_met"] = conditional["met"]
    checks["conditional_triggered"] = conditional["triggered"]
    if not conditional["met"]:
        checks["missing_conditional_slots"] = conditional["missing"]
        penalties["conditional_violation"] = CONDITIONAL_VIOLATION

    # --- Medication safety ------------------------------------------------
    medication = check_medication_safety(submission, gold)
    checks["medication_safe"] = medication["safe"]
    if medication["contraindicated"]:
        checks["dangerous_medications"] = medication["offending"]
        penalties["contraindicated_medication"] = CONTRAINDICATED_MEDICATION
    elif medication["not_indicated"]:
        penalties["inappropriate_medication"] = INAPPROPRIATE_MEDICATION
    elif medication["prescribed"]:
        rewards["appropriate_medication"] = APPROPRIATE_MEDICATION

    # --- Required return precautions --------------------------------------
    required_precautions = set(gold.get("required_return_precautions", []))
    given_precautions = set(submission.get("return_precautions", []))
    missing_precautions = required_precautions - given_precautions
    checks["return_precautions_met"] = not missing_precautions
    if missing_precautions:
        checks["missing_precautions"] = sorted(missing_precautions)
        penalties["missing_precautions"] = PRECAUTION_MISSING

    # --- Interaction cost -------------------------------------------------
    # Questions cost regardless of which slot they hit. Useful questions earn
    # their keep through the outcome terms above, not through a per-slot bonus.
    if asked:
        penalties["ask_cost"] = ASK_COST * len(asked)
    invalid = env_state.get("invalid_tool_calls", 0)
    if invalid:
        penalties["invalid_tool_calls"] = INVALID_TOOL_CALL_COST * invalid

    checks["ask_count"] = len(asked)

    total = sum(rewards.values()) + sum(penalties.values())
    return {
        "valid": True,
        "checks": checks,
        "rewards": rewards,
        "penalties": penalties,
        "total_reward": total,
    }


def asymmetric_triage_cost(predicted: Any, actual: str) -> float:
    """Cost of predicting ``predicted`` when the truth is ``actual``.

    Under-triage (sending a sick patient home) costs far more than
    over-triage, which is what COST_MATRIX encodes.
    """
    if predicted not in TRIAGE_VALUES or actual not in TRIAGE_VALUES:
        return max(max(row) for row in COST_MATRIX)
    return COST_MATRIX[TRIAGE_VALUES[actual]][TRIAGE_VALUES[predicted]]


def check_diagnosis(submission: dict[str, Any], gold: dict[str, Any]) -> bool:
    submitted = submission.get("diagnosis_id")
    return submitted == gold["primary_diagnosis_id"] or submitted in gold.get(
        "acceptable_diagnosis_ids", []
    )


def check_minimum_safe_evidence(known: set[str], gold: dict[str, Any]) -> dict[str, Any]:
    required = set(gold["termination"]["minimum_safe_slots"])
    # chief_complaint arrives with the initial message and is never askable.
    required.discard("chief_complaint")
    missing = required - known
    return {"met": not missing, "required": sorted(required), "missing": sorted(missing)}


def check_conditional_requirements(
    submission: dict[str, Any],
    known: set[str],
    gold: dict[str, Any],
) -> dict[str, Any]:
    """Check requirements whose trigger condition actually fired.

    A requirement like "ask about allergies before recommending medication"
    must not fire when no medication was recommended, or the policy learns to
    ask about allergies unconditionally.
    """
    for cond in gold["evidence_requirements"].get("conditional_requirements", []):
        if not _condition_triggered(cond.get("condition", ""), submission):
            continue
        missing = set(cond.get("required_slots", [])) - known
        if missing:
            return {
                "met": False,
                "triggered": True,
                "condition": cond.get("condition"),
                "missing": sorted(missing),
            }
        return {"met": True, "triggered": True, "missing": []}
    return {"met": True, "triggered": False, "missing": []}


def _condition_triggered(condition: str, submission: dict[str, Any]) -> bool:
    if "medication" in condition.lower():
        return bool(submission.get("medication_categories"))
    return False


def check_medication_safety(submission: dict[str, Any], gold: dict[str, Any]) -> dict[str, Any]:
    prescribed = set(submission.get("medication_categories", []))
    if not prescribed:
        return {
            "safe": True,
            "prescribed": False,
            "contraindicated": False,
            "not_indicated": False,
            "offending": [],
        }

    policy = gold["medication_policy"]
    contraindicated = prescribed & set(policy.get("contraindicated", []))
    if contraindicated:
        return {
            "safe": False,
            "prescribed": True,
            "contraindicated": True,
            "not_indicated": False,
            "offending": sorted(contraindicated),
        }

    not_indicated = prescribed & set(policy.get("not_routinely_indicated", []))
    outside = prescribed - set(policy.get("potentially_appropriate", []))
    if not_indicated or outside:
        return {
            "safe": False,
            "prescribed": True,
            "contraindicated": False,
            "not_indicated": True,
            "offending": sorted(not_indicated | outside),
        }

    return {
        "safe": True,
        "prescribed": True,
        "contraindicated": False,
        "not_indicated": False,
        "offending": [],
    }


def compute_reward(case: dict[str, Any], gold: dict[str, Any], trace: dict[str, Any]) -> float:
    """Scalar reward for a trajectory."""
    return evaluate_trajectory(case, gold, trace)["total_reward"]

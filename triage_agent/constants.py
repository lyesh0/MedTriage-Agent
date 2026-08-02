"""Shared constants for the MedTriage-Agent benchmark."""

TRIAGE_LABELS = (
    "self_care",
    "schedule_visit",
    "urgent_review",
    "emergency_referral",
)

TRIAGE_VALUES = {label: value for value, label in enumerate(TRIAGE_LABELS)}

ALLOWED_SLOTS = (
    "onset",
    "duration",
    "severity",
    "associated_symptoms",
    "vital_signs",
    "relevant_history",
    "medications",
    "allergies",
    "pregnancy_status",
    "age_detail",
    "injury_mechanism",
    "mental_health_risk",
    "current_care_status",
    "progression",
    "oral_intake_output",
)

CAPABILITY_TAGS = (
    "red_flag_detection",
    "necessary_questioning",
    "stopping_policy",
    "low_risk_calibration",
    "evidence_grounding",
    "boundary_and_handoff",
)

SCHEMA_VERSION = "triage-agent-v1.1"
TRACE_VERSION = "triage-trace-v1"

COST_MATRIX = (
    (0.0, 0.25, 0.50, 1.00),
    (1.00, 0.0, 0.25, 0.50),
    (3.00, 1.50, 0.0, 0.25),
    (5.00, 4.00, 2.00, 0.0),
)


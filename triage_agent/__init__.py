"""Core package for the risk-stratified consultation benchmark."""

from .environment import ConsultationEnv
from .reward import asymmetric_triage_cost, score_trace

__all__ = ["ConsultationEnv", "asymmetric_triage_cost", "score_trace"]

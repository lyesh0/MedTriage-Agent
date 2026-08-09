"""V3 three-layer consultation data architecture.

This package contains v3-specific implementations that use the three-layer
data format (cases/gold/metadata), completely independent from v2 code.

Modules:
    schemas: Schema validators for case/gold/metadata layers
    data: Data loaders for three-layer format
    environment: ConsultationEnv adapter for v3 cases
"""

__all__ = [
    "schemas",
    "data",
    "environment",
]

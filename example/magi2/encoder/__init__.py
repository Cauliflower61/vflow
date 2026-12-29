"""Frozen online encoders for MAGI-2 (Qwen3.5-27B + Wan2.2 VAE + εar-VAE)."""

from .encoder import (
    MAGI2_FEATURE_DIM,
    MAGI2_FEATURE_LAYER,
    MAGI2_RULES_PREFIX,
    Magi2Encoder,
)

__all__ = [
    "MAGI2_FEATURE_DIM",
    "MAGI2_FEATURE_LAYER",
    "MAGI2_RULES_PREFIX",
    "Magi2Encoder",
]

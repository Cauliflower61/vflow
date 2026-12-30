"""Pure-PyTorch MAGI-2 (482B Multi-Head MoE audio-video generation) example for vflow."""

from .config import (
    Magi2DatasetConfig,
    Magi2EncoderConfig,
    Magi2ModelConfig,
    Magi2NoiseSchedulerConfig,
    Magi2SFTConfig,
    create_magi2_482b_config,
    create_magi2_debug_config,
)
from .noise_scheduler import Magi2NoiseScheduler

__all__ = [
    "Magi2DatasetConfig",
    "Magi2EncoderConfig",
    "Magi2ModelConfig",
    "Magi2NoiseScheduler",
    "Magi2NoiseSchedulerConfig",
    "Magi2SFTConfig",
    "create_magi2_482b_config",
    "create_magi2_debug_config",
]

"""Shifted Flow-Matching noise scheduler for MAGI-2 video and audio latents."""

from __future__ import annotations

import torch

from core.utils import shift_sigmas
from example.magi2.config import Magi2NoiseSchedulerConfig


def sample_logit_normal(
    batch_size: int,
    *,
    generator: torch.Generator | None,
    device: torch.device,
    mean: float,
    std: float,
) -> torch.Tensor:
    logit = torch.randn(
        (batch_size,), generator=generator, device=device, dtype=torch.float32
    )
    return (logit * std + mean).sigmoid()


class Magi2NoiseScheduler:
    """Shifted Flow-Matching scheduler aligned with MAGI-2 Euler denoising.

    MAGI-2 integrates ``x <- x - v(x, t) * (t - t_next)`` from ``t = 1`` (noise) to
    ``t = 0`` (clean), so ``x_t = (1 - t) * clean + t * noise`` and the velocity target
    is ``v_target = noise - clean``.
    """

    def __init__(self, config: Magi2NoiseSchedulerConfig) -> None:
        self.config = config

    def sample_sigmas(
        self,
        batch_size: int,
        *,
        generator: torch.Generator | None,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample shifted ``(video_sigmas, audio_sigmas)`` in ``(0, 1)``."""
        cfg = self.config
        if cfg.timestep_sampling == "uniform":
            progress = torch.rand(
                (batch_size,), generator=generator, device=device, dtype=torch.float32
            )
        elif cfg.timestep_sampling == "logit_normal":
            progress = sample_logit_normal(
                batch_size,
                generator=generator,
                device=device,
                mean=cfg.logit_mean,
                std=cfg.logit_std,
            )
        else:
            raise ValueError(f"Unsupported timestep_sampling: {cfg.timestep_sampling!r}")
        return (
            shift_sigmas(progress, cfg.video_shift),
            shift_sigmas(progress, cfg.audio_shift),
        )

    def inference_sigmas(
        self,
        num_steps: int,
        *,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(video_ts, audio_ts)`` of length ``num_steps + 1`` from 1.0 to 0.0."""
        schedule = torch.linspace(1.0, 0.0, num_steps + 1, dtype=torch.float32, device=device)
        return (
            shift_sigmas(schedule, self.config.video_shift),
            shift_sigmas(schedule, self.config.audio_shift),
        )

    @staticmethod
    def add_noise(
        clean: torch.Tensor,
        noise: torch.Tensor,
        sigmas: torch.Tensor,
    ) -> torch.Tensor:
        """Linear interpolation ``(1 - sigma) * clean + sigma * noise``."""
        scale = sigmas.float().reshape(sigmas.shape[0], *([1] * (clean.ndim - 1)))
        return (1.0 - scale) * clean.float() + scale * noise.float()

    @staticmethod
    def training_target(clean: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        """Velocity target ``dx/dt = noise - clean`` for MAGI-2."""
        return noise.float() - clean.float()


__all__ = ["Magi2NoiseScheduler", "sample_logit_normal", "shift_sigmas"]

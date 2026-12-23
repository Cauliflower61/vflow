"""Flow-Matching noise scheduler for LingBot-Video latents."""

from __future__ import annotations

import torch

from core.utils import shift_sigmas
from example.lingbot_video.config import LingBotNoiseSchedulerConfig


def sample_logit_normal(
    batch_size: int,
    *,
    generator: torch.Generator | None,
    device: torch.device,
    mean: float,
    std: float,
) -> torch.Tensor:
    logit = torch.randn((batch_size,), generator=generator, device=device, dtype=torch.float32)
    return (logit * std + mean).sigmoid()


class LingBotNoiseScheduler:
    """Shifted Flow-Matching scheduler with logit-normal or uniform sigma sampling."""

    def __init__(self, config: LingBotNoiseSchedulerConfig) -> None:
        self.config = config

    def sample_sigmas(
        self,
        batch_size: int,
        *,
        generator: torch.Generator | None,
        device: torch.device,
    ) -> torch.Tensor:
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
        return shift_sigmas(progress, cfg.shift)

    def timesteps(self, sigmas: torch.Tensor) -> torch.Tensor:
        return sigmas.float() * self.config.num_train_timesteps

    @staticmethod
    def add_noise(
        clean: torch.Tensor,
        noise: torch.Tensor,
        sigmas: torch.Tensor,
    ) -> torch.Tensor:
        s = sigmas.float().reshape(sigmas.shape[0], *([1] * (clean.ndim - 1)))
        return (1.0 - s) * clean.float() + s * noise.float()

    @staticmethod
    def training_target(clean: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        # Flow Matching velocity target dx/dsigma, with sigma going from clean (0) to noise (1).
        return noise.float() - clean.float()


__all__ = ["LingBotNoiseScheduler", "sample_logit_normal", "shift_sigmas"]

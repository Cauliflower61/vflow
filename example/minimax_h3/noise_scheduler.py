"""Flow-Matching noise scheduler for MiniMax-H3 video/audio latents."""

from __future__ import annotations

import torch

from example.minimax_h3.config import H3NoiseSchedulerConfig


def shift_sigmas(progress: torch.Tensor, shift: float) -> torch.Tensor:
    return (shift * progress) / (1.0 + (shift - 1.0) * progress)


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


class H3NoiseScheduler:
    """Shifted Flow-Matching scheduler with logit-normal or uniform sigma sampling."""

    def __init__(self, config: H3NoiseSchedulerConfig) -> None:
        self.config = config

    def sample_sigmas(
        self,
        batch_size: int,
        *,
        generator: torch.Generator | None,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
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
        return shift_sigmas(progress, cfg.video_shift), shift_sigmas(progress, cfg.audio_shift)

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
        # H3 predicts dx/dt for t = 1 - sigma.
        return clean.float() - noise.float()


__all__ = ["H3NoiseScheduler", "sample_logit_normal", "shift_sigmas"]

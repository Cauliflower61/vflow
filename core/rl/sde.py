"""Continuous-time reverse SDE and Gaussian policy math primitives for Flow-RL."""

from __future__ import annotations

import math

import torch


def sde_step_mean_std(
    velocity: torch.Tensor,
    x_t: torch.Tensor,
    sigma: float,
    dt: float,
    sigma_max: float,
    *,
    noise_level: float,
) -> tuple[torch.Tensor, float]:
    """Exact Flow-GRPO reverse SDE drift (with Tweedie score correction) and std.

    With linear flow ``x_t = (1 - t) x_0 + t eps`` and velocity ``v = eps - x_0``:
        ``score(x_t, t) = -(x_t + (1 - t) v) / t``
        ``mu = x_t + (v + (g(t)^2 / (2 t)) * (x_t + (1 - t) v)) * dt``
        ``std = g(t) * sqrt(|dt|)``, where ``g(t) = noise_level * sqrt(t / (1 - t))``.
    """
    v = velocity.float()
    x = x_t.float()
    denom = 1.0 - (sigma_max if sigma >= 1.0 else sigma)
    g_t = noise_level * math.sqrt(max(sigma, 0.0) / max(denom, 1e-4))
    score_coeff = (g_t * g_t) / (2.0 * max(sigma, 1e-4))
    drift = v + score_coeff * (x + (1.0 - sigma) * v)
    mean = x + dt * drift
    std = g_t * (abs(dt) ** 0.5)
    return mean, std


def gaussian_log_prob(
    x_next: torch.Tensor,
    mean: torch.Tensor,
    std: float,
) -> torch.Tensor:
    """Per-element Gaussian transition log-probability averaged over non-batch dims."""
    safe_std = max(std, 1e-4)
    log_prob = (
        -0.5 * (((x_next.float() - mean) / safe_std) ** 2)
        - math.log(safe_std)
        - 0.5 * math.log(2.0 * math.pi)
    )
    reduce_dims = tuple(range(1, log_prob.ndim))
    return log_prob.mean(dim=reduce_dims) if reduce_dims else log_prob


def closed_form_gaussian_kl(
    mean: torch.Tensor,
    ref_mean: torch.Tensor,
    std: float,
) -> torch.Tensor:
    """Exact closed-form Gaussian KL (Flow-GRPO Eq. 11): ``mean((mu - mu_ref)^2) / (2 std^2)``."""
    safe_std = max(std, 1e-4)
    return (((mean - ref_mean.detach()) ** 2) / (2.0 * safe_std * safe_std)).mean()


__all__ = [
    "closed_form_gaussian_kl",
    "gaussian_log_prob",
    "sde_step_mean_std",
]

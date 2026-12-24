"""RL sample structs and model-agnostic SDE/ODE rollout loops."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
from typing import Any

import torch

from core.utils import shift_sigmas

from .sde import gaussian_log_prob, sde_step_mean_std


@dataclass(slots=True)
class GRPOSample:
    """One stochastic reverse-SDE transition sampled during Flow-GRPO rollout."""

    batch: Any
    x_t: torch.Tensor
    x_next: torch.Tensor
    sigma: float
    dt: float
    sigma_max: float
    old_log_prob: torch.Tensor
    reward: torch.Tensor | None = None
    ref_velocity: torch.Tensor | None = None


@dataclass(slots=True)
class NFTSample:
    """One re-noised DiffusionNFT training sample with cached old/reference velocities."""

    batch: Any
    clean: torch.Tensor
    noisy: torch.Tensor
    sigma: torch.Tensor
    old_velocity: torch.Tensor
    reward: torch.Tensor | None = None
    ref_velocity: torch.Tensor | None = None


def rollout_flow_sde(
    *,
    batch: Any,
    shape: tuple[int, ...],
    predict_velocity_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    score_reward_fn: Callable[
        [torch.Tensor], tuple[torch.Tensor, Mapping[str, torch.Tensor | float | int]]
    ],
    group_size: int,
    num_steps: int,
    shift: float,
    noise_level: float,
    timestep_fraction: float,
    share_init_noise: bool,
    sde_only_selected: bool,
    device: torch.device,
    rng: torch.Generator | None,
    cache_ref_velocity: bool = False,
    reference_context_fn: Callable[[], AbstractContextManager[Any]] | None = None,
) -> tuple[list[GRPOSample], torch.Tensor, dict[str, torch.Tensor]]:
    """Run Flow-GRPO / MixGRPO reverse SDE-ODE rollout for a single prompt group."""
    if num_steps < 2:
        raise ValueError(f"rollout_flow_sde requires num_steps >= 2, got {num_steps}")
    sigmas = shift_sigmas(torch.linspace(1.0, 0.0, num_steps + 1, device=device), shift)
    sigma_max = float(sigmas[1].item())

    samples: list[GRPOSample] = []
    rewards: list[torch.Tensor] = []
    metric_lists: dict[str, list[torch.Tensor]] = {}

    num_stoch = num_steps - 1
    num_selected = max(1, min(num_stoch, round(num_stoch * timestep_fraction)))
    # Share sampled SDE timesteps across the group so sum(advantages) == 0 at every timestep.
    selected_indices = torch.randperm(
        num_stoch, generator=rng, device=device
    )[:num_selected].tolist()
    selected_set = set(selected_indices)
    shared_x0 = (
        torch.randn(shape, device=device, dtype=torch.float32, generator=rng)
        if share_init_noise
        else None
    )

    for _ in range(group_size):
        x = (
            shared_x0.clone()
            if shared_x0 is not None
            else torch.randn(shape, device=device, dtype=torch.float32, generator=rng)
        )
        group_samples: list[GRPOSample] = []
        for step_idx in range(num_steps):
            s_cur = float(sigmas[step_idx].item())
            s_next = float(sigmas[step_idx + 1].item())
            dt = s_next - s_cur
            sigma_tensor = sigmas[step_idx].expand(shape[0])
            vel = predict_velocity_fn(x, sigma_tensor)
            is_stochastic = (
                step_idx in selected_set if sde_only_selected else step_idx < num_steps - 1
            )
            if is_stochastic:
                mean, std = sde_step_mean_std(
                    vel, x, s_cur, dt, sigma_max, noise_level=noise_level
                )
                noise = torch.randn(shape, device=device, dtype=torch.float32, generator=rng)
                x_next = mean + std * noise
                if step_idx in selected_set:
                    old_lp = gaussian_log_prob(x_next, mean, std)
                    group_samples.append(
                        GRPOSample(
                            batch=batch,
                            x_t=x.detach(),
                            x_next=x_next.detach(),
                            sigma=s_cur,
                            dt=dt,
                            sigma_max=sigma_max,
                            old_log_prob=old_lp.detach(),
                        )
                    )
            else:
                # Deterministic ODE step (MixGRPO outside selected SDE steps, and final step).
                x_next = x + dt * vel.float()
            x = x_next

        reward, r_metrics = score_reward_fn(x)
        for key, value in r_metrics.items():
            metric_lists.setdefault(key, []).append(
                value if isinstance(value, torch.Tensor) else torch.tensor(value, device=device)
            )

        if cache_ref_velocity:
            ref_ctx = reference_context_fn() if reference_context_fn is not None else nullcontext()
            with ref_ctx:
                for sample in group_samples:
                    sigma_tensor = torch.full(
                        (sample.x_t.shape[0],), sample.sigma, device=device
                    )
                    ref_vel = predict_velocity_fn(sample.x_t, sigma_tensor)
                    sample.ref_velocity = ref_vel.detach().to(torch.bfloat16)

        reward_detached = reward.detach()
        for sample in group_samples:
            sample.reward = reward_detached
            samples.append(sample)
            rewards.append(reward)

    extras = {key: torch.stack(values).mean() for key, values in metric_lists.items()}
    return samples, torch.stack(rewards), extras


def rollout_flow_nft(
    *,
    batch: Any,
    shape: tuple[int, ...],
    predict_velocity_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    score_reward_fn: Callable[
        [torch.Tensor], tuple[torch.Tensor, Mapping[str, torch.Tensor | float | int]]
    ],
    sample_sigma_fn: Callable[[torch.Tensor], torch.Tensor],
    group_size: int,
    num_steps: int,
    num_timesteps: int,
    shift: float,
    device: torch.device,
    rng: torch.Generator | None,
    cache_ref_velocity: bool = False,
    reference_context_fn: Callable[[], AbstractContextManager[Any]] | None = None,
    train_velocity_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
) -> tuple[list[NFTSample], torch.Tensor, dict[str, torch.Tensor]]:
    """Run Euler ODE rollout + forward re-noising for a single DiffusionNFT prompt group."""
    sigmas = shift_sigmas(torch.linspace(1.0, 0.0, num_steps + 1, device=device), shift)
    target_velocity_fn = train_velocity_fn or predict_velocity_fn

    samples: list[NFTSample] = []
    rewards: list[torch.Tensor] = []
    metric_lists: dict[str, list[torch.Tensor]] = {}

    for _ in range(group_size):
        # Euler is deterministic, so each candidate needs independent initial noise.
        x = torch.randn(shape, device=device, dtype=torch.float32, generator=rng)
        for step_idx in range(num_steps):
            sigma_tensor = sigmas[step_idx].expand(shape[0])
            vel = predict_velocity_fn(x, sigma_tensor)
            dt = sigmas[step_idx + 1] - sigmas[step_idx]
            x = x + dt * vel.float()

        reward, r_metrics = score_reward_fn(x)
        for key, value in r_metrics.items():
            metric_lists.setdefault(key, []).append(
                value if isinstance(value, torch.Tensor) else torch.tensor(value, device=device)
            )

        clean = x.detach()
        reward_detached = reward.detach()
        group_samples: list[NFTSample] = []
        for _ in range(num_timesteps):
            sigma = sample_sigma_fn(clean).float()
            sigma_view = sigma.view(-1, *([1] * (clean.ndim - 1)))
            noise = torch.randn(
                clean.shape, device=clean.device, dtype=torch.float32, generator=rng
            )
            noisy = torch.lerp(clean.float(), noise, sigma_view)
            old_velocity = target_velocity_fn(noisy, sigma)
            group_samples.append(
                NFTSample(
                    batch=batch,
                    clean=clean,
                    noisy=noisy,
                    sigma=sigma,
                    old_velocity=old_velocity.detach(),
                    reward=reward_detached,
                )
            )

        if cache_ref_velocity:
            ref_ctx = reference_context_fn() if reference_context_fn is not None else nullcontext()
            with ref_ctx:
                for sample in group_samples:
                    sample.ref_velocity = target_velocity_fn(sample.noisy, sample.sigma).detach()

        for sample in group_samples:
            samples.append(sample)
            rewards.append(reward)

    extras = {key: torch.stack(values).mean() for key, values in metric_lists.items()}
    return samples, torch.stack(rewards), extras


__all__ = [
    "GRPOSample",
    "NFTSample",
    "rollout_flow_nft",
    "rollout_flow_sde",
]

"""Group-relative advantage normalization and cross-rank global std utilities."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import torch
import torch.distributed as dist


def compute_global_std(
    reward_groups: Sequence[torch.Tensor],
    *,
    device: torch.device,
    world_size: int = 1,
) -> torch.Tensor:
    """Compute cross-rank global within-group reward std across all accumulated groups."""
    sum_sq = 0.0
    count = 0.0
    for rewards in reward_groups:
        scores = rewards.detach().float()
        if scores.ndim == 1:
            scores = scores.unsqueeze(0)
        centered = scores - scores.mean(dim=-1, keepdim=True)
        sum_sq += float(centered.pow(2).sum().item())
        count += float(centered.numel())
    stats = torch.tensor([sum_sq, count], device=device, dtype=torch.float64)
    if dist.is_initialized() and world_size > 1:
        dist.all_reduce(stats, op=dist.ReduceOp.SUM)
    return (stats[0] / stats[1].clamp(min=1.0)).sqrt().float()


def compute_group_advantages(
    rewards: torch.Tensor,
    *,
    norm_mode: Literal["group", "global", "none"] = "group",
    global_std: torch.Tensor | None = None,
    eps: float = 1e-6,
    clip: float | None = None,
) -> torch.Tensor:
    """Normalize rewards within each prompt group (group std, global std, or unscaled)."""
    scores = rewards.detach().float()
    if scores.ndim == 1:
        scores = scores.unsqueeze(0)
    mean = scores.mean(dim=-1, keepdim=True)
    centered = scores - mean
    if norm_mode == "none":
        advantages = centered
    elif norm_mode == "global" and global_std is not None:
        advantages = centered / (global_std.to(scores.device) + eps)
    else:
        std = scores.std(dim=-1, unbiased=False, keepdim=True)
        advantages = centered / (std + eps)
    if clip is not None:
        advantages = advantages.clamp(-clip, clip)
    return advantages.reshape(-1)


__all__ = ["compute_global_std", "compute_group_advantages"]

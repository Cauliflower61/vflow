from __future__ import annotations

from abc import abstractmethod
from collections.abc import Mapping
from contextlib import AbstractContextManager, nullcontext
from typing import Any, Literal

import torch

from core.common import CheckpointComponent, disable_lora_adapter
from core.config import GRPOConfig
from core.distributed import reset_fsdp_forward_state
from core.rl import compute_global_std, compute_group_advantages
from core.utils import autocast_context

from .base import BaseTrainer, StepOutput


class GRPOTrainer(BaseTrainer):
    """Model-agnostic GRPO / Flow-GRPO reinforcement learning engine.

    Orchestrates two-phase RL steps on top of ``BaseTrainer`` atomic primitives:
      1. **Rollout phase** (``no_grad`` + ``eval`` + FSDP2 prefetch cleanup): sample a group
         of trajectories per prompt, evaluate rewards, and compute group-relative advantages.
      2. **Policy update phase**: execute ``ppo_epochs`` clipped surrogate + optional KL
         updates over the rollout buffer with zero-copy LoRA reference policy support.
    """

    def _grpo_config(self) -> GRPOConfig:
        cfg = getattr(self.config, "grpo", None)
        if cfg is None:
            raise AttributeError("GRPOTrainer requires config.grpo (GRPOConfig)")
        return cfg

    def _checkpoint_components(self) -> dict[str, CheckpointComponent]:
        lora = getattr(self.config, "lora", None)
        return {
            "generator": CheckpointComponent(
                model=self.generator,
                optimizer=self.optimizer,
                ema=self.ema,
                trainable_only=bool(lora and lora.enabled),
            )
        }

    @abstractmethod
    def _rollout_group(
        self,
        batch: Any,
    ) -> tuple[list[Any], torch.Tensor, Mapping[str, torch.Tensor | float | int]]:
        """Sample ``group_size`` trajectories for ``batch`` under ``no_grad``.

        Returns:
            trajectories: List of trajectory payloads (length ``G`` or ``B * G``).
            rewards: Scalar rewards shaped ``(G,)`` or ``(B, G)``.
            rollout_metrics: Optional scalar metrics (e.g. ``reward/aesthetic``).
        """
        raise NotImplementedError

    @abstractmethod
    def _compute_policy_loss(
        self,
        sample: Any,
        advantage: torch.Tensor,
    ) -> StepOutput:
        """Compute scalar policy loss (and optional metrics) for one rollout sample."""
        raise NotImplementedError

    @staticmethod
    def compute_group_advantages(
        rewards: torch.Tensor,
        *,
        norm_mode: Literal["group", "global", "none"] = "group",
        global_std: torch.Tensor | None = None,
        eps: float = 1e-6,
        clip: float | None = 5.0,
    ) -> torch.Tensor:
        """Normalize rewards within each prompt group (group std, global std, or unscaled)."""
        return compute_group_advantages(
            rewards,
            norm_mode=norm_mode,
            global_std=global_std,
            eps=eps,
            clip=clip,
        )

    def compute_grpo_loss(
        self,
        log_prob: torch.Tensor,
        old_log_prob: torch.Tensor,
        advantage: torch.Tensor,
        *,
        kl: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Compute PPO/GRPO clipped surrogate objective with optional precomputed KL penalty."""
        grpo = self._grpo_config()
        clip_low = grpo.clip_eps
        clip_high = grpo.clip_eps_high if grpo.clip_eps_high is not None else grpo.clip_eps

        log_ratio = (log_prob - old_log_prob.detach()).float().clamp(-20.0, 20.0)
        ratio = torch.exp(log_ratio)
        adv = advantage.detach().float()
        while adv.ndim < ratio.ndim:
            adv = adv.unsqueeze(-1)

        surr1 = ratio * adv
        surr2 = torch.clamp(ratio, 1.0 - clip_low, 1.0 + clip_high) * adv
        pg_loss = -torch.minimum(surr1, surr2).mean()
        clip_frac = ((ratio < 1.0 - clip_low) | (ratio > 1.0 + clip_high)).float().mean()

        loss = pg_loss
        metrics: dict[str, torch.Tensor] = {
            "rl/pg_loss": pg_loss.detach(),
            "rl/clip_frac": clip_frac.detach(),
            "rl/ratio_mean": ratio.detach().mean(),
        }

        if grpo.kl_coef > 0.0 and kl is not None:
            loss = loss + grpo.kl_coef * kl
            metrics["rl/kl"] = kl.detach()

        return loss, metrics

    def reference_policy_context(self) -> AbstractContextManager[Any]:
        """Zero-copy Reference Policy context via ``disable_lora_adapter`` when enabled."""
        grpo = self._grpo_config()
        if grpo.use_lora_reference and self.generator is not None:
            return disable_lora_adapter(self.generator)
        return nullcontext()

    def _train_step(self) -> dict[str, float]:
        if self.generator is None or self.optimizer is None:
            raise RuntimeError("GRPOTrainer requires self.generator and self.optimizer")

        grpo = self._grpo_config()
        grad_accum_steps = self.config.training.grad_accum_steps

        # 1. Rollout phase (no_grad + eval, followed by FSDP2 prefetch queue cleanup)
        group_trajectories: list[list[Any]] = []
        group_rewards: list[torch.Tensor] = []
        rollout_metrics: list[dict[str, Any]] = []
        self.generator.eval()
        try:
            with torch.no_grad():
                for _ in range(grad_accum_steps):
                    batch = self._prepare_batch(self.next_batch())
                    with autocast_context(
                        self.dist_mgr.device, self.config.training.autocast_dtype
                    ):
                        trajectories, rewards, extras = self._rollout_group(batch)
                    if len(trajectories) != rewards.numel():
                        raise ValueError(
                            f"rollout trajectory count ({len(trajectories)}) != "
                            f"reward count ({rewards.numel()})"
                        )
                    group_trajectories.append(trajectories)
                    group_rewards.append(rewards)
                    entry: dict[str, Any] = {
                        "rl/reward_mean": rewards.detach().float().mean(),
                        "rl/reward_std": rewards.detach().float().std(unbiased=False),
                    }
                    entry.update(extras)
                    rollout_metrics.append(entry)
        finally:
            reset_fsdp_forward_state(self.generator)
            self.generator.train()

        global_std = (
            compute_global_std(
                group_rewards,
                device=self.dist_mgr.device,
                world_size=self.dist_mgr.world_size,
            )
            if grpo.adv_norm == "global"
            else None
        )

        buffer: list[tuple[Any, torch.Tensor]] = []
        for trajectories, rewards in zip(group_trajectories, group_rewards, strict=True):
            advantages = self.compute_group_advantages(
                rewards,
                norm_mode=grpo.adv_norm,
                global_std=global_std,
                eps=grpo.adv_eps,
                clip=grpo.adv_clip,
            )
            for traj, adv in zip(trajectories, advantages, strict=True):
                buffer.append((traj, adv))

        # 2. Multi-epoch policy optimization over rollout buffer
        policy_metrics: list[dict[str, Any]] = []
        last_lr = 0.0
        last_grad_norm: torch.Tensor | None = None
        total_samples = len(buffer)
        if total_samples == 0:
            raise ValueError("GRPO rollout produced an empty sample buffer")

        for _ in range(grpo.ppo_epochs):
            self.optimizer.zero_grad(set_to_none=True)
            for idx, (sample, advantage) in enumerate(buffer):
                is_last = idx == total_samples - 1
                with autocast_context(self.dist_mgr.device, self.config.training.autocast_dtype):
                    loss, extras = self._unpack_step_output(
                        self._compute_policy_loss(sample, advantage)
                    )
                self.backward_microstep(
                    loss,
                    model=self.generator,
                    grad_accum_steps=total_samples,
                    sync_grad=is_last,
                )
                entry = {"loss": loss.detach().float()}
                entry.update(extras)
                policy_metrics.append(entry)

            last_lr, last_grad_norm = self.optimizer_step(
                self.generator,
                self.optimizer,
                self.lr_scheduler,
                None,
            )

        if self.ema is not None:
            self.ema.step(self.generator, step=self.global_step + 1)

        metrics = self.reduce_metrics(rollout_metrics)
        metrics.update(self.reduce_metrics(policy_metrics))
        metrics["lr"] = last_lr
        if last_grad_norm is not None:
            metrics["grad_norm"] = last_grad_norm.item()
        return metrics


__all__ = ["GRPOTrainer"]

from __future__ import annotations

from abc import abstractmethod
from collections.abc import Mapping
from contextlib import AbstractContextManager, nullcontext
from typing import Any, Literal

import torch

from core.common import CheckpointComponent, disable_lora_adapter
from core.config import NFTConfig
from core.distributed import reset_fsdp_forward_state
from core.rl import NFTSample, compute_global_std, compute_group_advantages
from core.utils import autocast_context

from .base import BaseTrainer, StepOutput


class NFTTrainer(BaseTrainer):
    """Model-agnostic DiffusionNFT reinforcement learning engine for linear flow paths.

    Orchestrates two-phase RL steps on top of ``BaseTrainer`` atomic primitives:
      1. **Rollout phase** (``no_grad`` + ``eval`` + EMA weights + FSDP2 prefetch cleanup):
         sample a group of re-noised ``NFTSample``s per prompt with cached old/reference
         velocities, evaluate rewards, and compute group-relative advantages.
      2. **Policy update phase**: backpropagate the adaptive positive/negative reconstruction
         objective across the rollout buffer, step the optimizer/scheduler, and update EMA.

    Initialize ``self.ema`` from the loaded generator before ``_load_resume()``, and keep
    policy dropout disabled so identical weights agree between ``eval`` and ``train``.
    """

    def _nft_config(self) -> NFTConfig:
        cfg = getattr(self.config, "nft", None)
        if cfg is None:
            raise AttributeError("NFTTrainer requires config.nft (NFTConfig)")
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
        """Sample ``NFTSample``s for ``batch`` under ``no_grad`` and EMA weights.

        Returns:
            samples: List of rollout samples (length ``G * num_timesteps`` or ``B * G``).
            rewards: Scalar rewards whose ``numel()`` matches ``len(samples)``.
            rollout_metrics: Optional scalar metrics (e.g. ``reward/vq``).
        """
        raise NotImplementedError

    @abstractmethod
    def _compute_policy_loss(
        self,
        sample: Any,
        advantage: torch.Tensor,
    ) -> StepOutput:
        """Compute scalar NFT policy loss (and optional metrics) for one rollout sample."""
        raise NotImplementedError

    @staticmethod
    def compute_group_advantages(
        rewards: torch.Tensor,
        *,
        norm_mode: Literal["group", "global", "none"] = "group",
        global_std: torch.Tensor | None = None,
        eps: float = 1e-6,
    ) -> torch.Tensor:
        """Normalize rewards within each prompt group (group std, global std, or unscaled)."""
        return compute_group_advantages(
            rewards,
            norm_mode=norm_mode,
            global_std=global_std,
            eps=eps,
            clip=None,
        )

    @staticmethod
    def _adaptive_x0_loss(
        velocity: torch.Tensor,
        sigma: torch.Tensor,
        residual: torch.Tensor,
    ) -> torch.Tensor:
        """Per-sample adaptive x0 reconstruction loss: ``mean((x0_pred - x0)^2) / |e|_detach``."""
        error = (residual - sigma * velocity).flatten(1)
        weight = error.detach().abs().mean(1).clamp_min(1e-5)
        return error.square().mean(1) / weight

    def compute_nft_loss(
        self,
        clean: torch.Tensor,
        noisy: torch.Tensor,
        sigma: torch.Tensor,
        velocity: torch.Tensor,
        old_velocity: torch.Tensor,
        advantage: torch.Tensor,
        reference: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Compute DiffusionNFT adaptive positive/negative objective with optional ref MSE."""
        if clean.ndim < 2 or sigma.shape != clean.shape[:1]:
            raise ValueError("NFT expects clean [B,...] and sigma [B]")
        for tensor in (noisy, velocity, old_velocity, reference):
            if tensor is not None and tensor.shape != clean.shape:
                raise ValueError("NFT samples and velocity predictions must have identical shapes")

        nft = self._nft_config()
        velocity = velocity.float()
        old_velocity = old_velocity.detach().float()

        # Mirror the current policy's change around the old velocity.
        delta = nft.beta * (velocity - old_velocity)
        positive_velocity = old_velocity + delta
        negative_velocity = old_velocity - delta

        sigma_view = sigma.detach().float().view(-1, *([1] * (clean.ndim - 1)))
        residual = noisy.detach().float() - clean.detach().float()
        positive_loss = self._adaptive_x0_loss(positive_velocity, sigma_view, residual)
        negative_loss = self._adaptive_x0_loss(negative_velocity, sigma_view, residual)

        # Map clipped advantages from [-adv_clip, adv_clip] to [0, 1].
        adv = advantage.detach().float().clamp(-nft.adv_clip, nft.adv_clip)
        positive_weight = 0.5 + 0.5 * adv / nft.adv_clip
        policy_loss = positive_weight * positive_loss + (1.0 - positive_weight) * negative_loss
        policy_loss = policy_loss.mean() * (nft.adv_clip / nft.beta)

        loss = policy_loss
        metrics: dict[str, torch.Tensor] = {
            "nft/policy_loss": policy_loss.detach(),
            "nft/positive_weight": positive_weight.mean(),
        }
        if nft.ref_coef > 0.0:
            if reference is None:
                raise ValueError("nft.ref_coef requires reference velocities")
            ref_mse = (velocity - reference.detach().float()).square().mean()
            loss = loss + nft.ref_coef * ref_mse
            metrics["nft/ref_mse"] = ref_mse.detach()
        return loss, metrics

    def reference_policy_context(self) -> AbstractContextManager[Any]:
        """Zero-copy Reference Policy context via ``disable_lora_adapter`` when enabled."""
        nft = self._nft_config()
        if nft.use_lora_reference and self.generator is not None:
            return disable_lora_adapter(self.generator)
        return nullcontext()

    def _train_step(self) -> dict[str, float]:
        if self.generator is None or self.optimizer is None or self.ema is None:
            raise RuntimeError("NFTTrainer requires self.generator, self.optimizer, and self.ema")

        nft = self._nft_config()
        grad_accum_steps = self.config.training.grad_accum_steps
        device = self.dist_mgr.device
        dtype = self.config.training.autocast_dtype

        # 1. Rollout phase (no_grad + eval + EMA weights, followed by FSDP2 prefetch cleanup)
        group_samples: list[list[Any]] = []
        group_rewards: list[torch.Tensor] = []
        rollout_metrics: list[dict[str, Any]] = []
        self.generator.eval()
        with self.ema.average_parameters(self.generator):
            try:
                with torch.no_grad():
                    for _ in range(grad_accum_steps):
                        batch = self._prepare_batch(self.next_batch())
                        with autocast_context(device, dtype):
                            samples, rewards, extras = self._rollout_group(batch)
                        if len(samples) != rewards.numel():
                            raise ValueError(
                                f"rollout sample count ({len(samples)}) != "
                                f"reward count ({rewards.numel()})"
                            )
                        if not torch.isfinite(rewards).all():
                            raise FloatingPointError(
                                f"non-finite NFT reward at step {self.global_step}"
                            )
                        group_samples.append(samples)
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
                device=device,
                world_size=self.dist_mgr.world_size,
            )
            if nft.adv_norm == "global"
            else None
        )

        buffer: list[tuple[Any, torch.Tensor]] = []
        for samples, rewards in zip(group_samples, group_rewards, strict=True):
            advantages = self.compute_group_advantages(
                rewards,
                norm_mode=nft.adv_norm,
                global_std=global_std,
                eps=nft.adv_eps,
            )
            for sample, advantage in zip(samples, advantages, strict=True):
                buffer.append((sample, advantage))

        # 2. Policy update over rollout buffer (pop in rollout order to free memory incrementally)
        total_samples = len(buffer)
        if total_samples == 0:
            raise ValueError("NFT rollout produced an empty sample buffer")

        policy_metrics: list[dict[str, Any]] = []
        self.optimizer.zero_grad(set_to_none=True)
        buffer.reverse()
        for idx in range(total_samples):
            is_last = idx == total_samples - 1
            sample, advantage = buffer.pop()
            with autocast_context(device, dtype):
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

        lr, grad_norm = self.optimizer_step(
            self.generator,
            self.optimizer,
            self.lr_scheduler,
            self.ema,
        )
        metrics = self.reduce_metrics(rollout_metrics)
        metrics.update(self.reduce_metrics(policy_metrics))
        metrics["lr"] = lr
        if grad_norm is not None:
            metrics["grad_norm"] = grad_norm.item()
        return metrics


__all__ = ["NFTSample", "NFTTrainer"]

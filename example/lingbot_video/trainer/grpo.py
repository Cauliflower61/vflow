"""Flow-GRPO reinforcement learning trainer for LingBot-Video."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
import tyro
from torch import nn
from torch.utils.data import Dataset

from core.common import EMA, LRSchedulerManager, OptimizerManager
from core.rl import (
    GRPOSample,
    closed_form_gaussian_kl,
    gaussian_log_prob,
    rollout_flow_sde,
    sde_step_mean_std,
)
from core.trainer import GRPOTrainer
from example.lingbot_video.config import LingBotGRPOConfig
from example.lingbot_video.dataset import LingBotVideoDataset
from example.lingbot_video.encoder import LingBotEncoder
from example.lingbot_video.model import LingBotVideoDiT
from example.lingbot_video.noise_scheduler import LingBotNoiseScheduler
from example.lingbot_video.reward import BaseRewardModel, VideoRewardModel


def _unwrap_dit(model: nn.Module) -> LingBotVideoDiT:
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    assert isinstance(base, LingBotVideoDiT)
    return base


class LingBotGRPOTrainer(GRPOTrainer):
    """Flow-GRPO trainer for LingBot-Video using SDE log-probs, CFG, VideoReward, & LoRA KL."""

    def __init__(
        self,
        config: LingBotGRPOConfig,
        dataset: Dataset | None = None,
        reward_model: BaseRewardModel | None = None,
    ) -> None:
        super().__init__(config)
        self._custom_dataset = dataset
        self._custom_reward_model = reward_model
        self.encoder: LingBotEncoder | None = None
        self.reward_model: BaseRewardModel | None = None
        self.noise_scheduler: LingBotNoiseScheduler | None = None
        self._neg_prompt_embeds: torch.Tensor | None = None
        self._neg_prompt_mask: torch.Tensor | None = None

    def _build_dataloader(self) -> None:
        dataset: Dataset = (
            self._custom_dataset
            if self._custom_dataset is not None
            else LingBotVideoDataset(self.config.dataset)
        )
        self.dataloader = self.data_mgr.build_train(dataset, self.config.dataloader)
        self.logger.log_data_info(self.dataloader)

    def _apply_model_expert_parallel(self, model: nn.Module) -> nn.Module:
        _unwrap_dit(model).enable_expert_parallel(self.expert_parallel)
        return model

    def _apply_model_tensor_parallel(self, model: nn.Module) -> nn.Module:
        _unwrap_dit(model).enable_tensor_parallel(self.tensor_parallel)
        return model

    def _apply_model_context_parallel(self, model: nn.Module) -> nn.Module:
        _unwrap_dit(model).enable_context_parallel(self.context_parallel)
        return model

    def _setup_components(self) -> None:
        has_pretrained = bool(self.config.generator.checkpoint_path)
        self.generator = self.model_mgr.build(
            lambda: LingBotVideoDiT(self.config.generator),
            name="lingbot_grpo_policy",
            meta_init=has_pretrained,
            seed=self.config.training.seed,
            dtype=self.config.generator.dtype,
            lora=self.config.lora,
            parallel=self.config.parallel,
            expert_parallel_fn=self._apply_model_expert_parallel,
            tensor_parallel_fn=self._apply_model_tensor_parallel,
            context_parallel_fn=self._apply_model_context_parallel,
            pretrained_path=self.config.generator.checkpoint_path or None,
            strict_load=False,
        )
        self.encoder = (
            LingBotEncoder(self.config.encoder, device=self.dist_mgr.device)
            if self.config.encoder.enabled
            else None
        )
        if self._custom_reward_model is not None:
            self.reward_model = self._custom_reward_model
        elif self.config.reward.enabled:
            self.reward_model = VideoRewardModel(self.config.reward, device=self.dist_mgr.device)
        if (
            self.config.guidance_scale > 1.0
            and self.encoder is not None
            and self.encoder.text_encoder is not None
        ):
            self._neg_prompt_embeds, self._neg_prompt_mask = self.encoder.encode_text(
                [self.config.negative_prompt]
            )
        self.noise_scheduler = LingBotNoiseScheduler(self.config.noise_scheduler)
        self.optimizer = OptimizerManager(self.config.optimizer).build(self.generator)
        self.lr_scheduler = LRSchedulerManager(self.config.lr_scheduler).build(
            self.optimizer,
            total_steps=self.config.training.steps * self.config.grpo.ppo_epochs,
        )
        self.ema = EMA(self.generator, config=self.config.ema) if self.config.ema.enabled else None
        self.logger.log_parameter_info(self.generator)
        self._load_resume()

    def _prepare_batch(self, batch: Any) -> dict[str, Any]:
        device = self.dist_mgr.device
        out: dict[str, Any] = {}

        if "latents" in batch:
            out["latents"] = batch["latents"].to(device, non_blocking=True)
        elif "video" in batch:
            if self.encoder is None:
                raise RuntimeError("Batch has raw `video` but `encoder` is not configured.")
            out["latents"] = self.encoder.encode_video(batch["video"])
        else:
            raise KeyError("Batch must contain either `latents` or `video`.")

        if "prompt_embeds" in batch:
            out["prompt_embeds"] = batch["prompt_embeds"].to(device, non_blocking=True)
            if "prompt_mask" in batch:
                out["prompt_mask"] = batch["prompt_mask"].to(device, non_blocking=True)
        elif "prompt" in batch:
            if self.encoder is None:
                raise RuntimeError("Batch has raw `prompt` but `encoder` is not configured.")
            prompt_embeds, prompt_mask = self.encoder.encode_text(batch["prompt"])
            out["prompt_embeds"] = prompt_embeds
            out["prompt_mask"] = prompt_mask
        else:
            raise KeyError("Batch must contain either `prompt_embeds` or `prompt`.")

        if "prompt" in batch:
            raw_prompt = batch["prompt"]
            out["prompts"] = [raw_prompt] if isinstance(raw_prompt, str) else list(raw_prompt)
        elif "prompts" in batch:
            out["prompts"] = list(batch["prompts"])

        if "neg_prompt_embeds" in batch:
            out["neg_prompt_embeds"] = batch["neg_prompt_embeds"].to(device, non_blocking=True)
            if "neg_prompt_mask" in batch:
                out["neg_prompt_mask"] = batch["neg_prompt_mask"].to(device, non_blocking=True)

        return out

    def _lingbot_velocity(
        self,
        x: torch.Tensor,
        t_tensor: torch.Tensor,
        prompt_embeds: torch.Tensor,
        prompt_mask: torch.Tensor | None,
        *,
        neg_prompt_embeds: torch.Tensor | None = None,
        neg_prompt_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        model_dtype = _unwrap_dit(self.generator).patch_embedder.weight.dtype
        x_in = x.to(model_dtype)
        v_cond = self.generator(
            x_in,
            t_tensor,
            prompt_embeds.to(model_dtype),
            encoder_attention_mask=prompt_mask,
        )
        scale = self.config.guidance_scale
        if scale <= 1.0:
            return v_cond

        neg_embeds = neg_prompt_embeds
        neg_mask = neg_prompt_mask
        if neg_embeds is None:
            if self._neg_prompt_embeds is not None:
                neg_embeds = self._neg_prompt_embeds.expand(x.shape[0], -1, -1)
                neg_mask = (
                    self._neg_prompt_mask.expand(x.shape[0], -1)
                    if self._neg_prompt_mask is not None
                    else None
                )
            else:
                neg_embeds = torch.zeros_like(prompt_embeds)
                neg_mask = None

        v_uncond = self.generator(
            x_in,
            t_tensor,
            neg_embeds.to(model_dtype),
            encoder_attention_mask=neg_mask,
        )
        return v_uncond + scale * (v_cond - v_uncond)

    def _predict_velocity(
        self,
        noisy: torch.Tensor,
        time: torch.Tensor,
        batch: dict[str, Any],
    ) -> torch.Tensor:
        assert self.noise_scheduler is not None
        return self._lingbot_velocity(
            noisy,
            self.noise_scheduler.timesteps(time),
            batch["prompt_embeds"],
            batch.get("prompt_mask"),
            neg_prompt_embeds=batch.get("neg_prompt_embeds"),
            neg_prompt_mask=batch.get("neg_prompt_mask"),
        )

    def _score_reward(
        self,
        generated_latents: torch.Tensor,
        batch: dict[str, Any],
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Score generated latents with ``VideoRewardModel`` (or fallback latent MSE)."""
        if self.reward_model is not None:
            if self.encoder is None or self.encoder.vae is None:
                raise RuntimeError("VideoRewardModel requires encoder.vae to decode latents.")
            prompts = batch.get("prompts")
            if not prompts:
                raise KeyError("Batch must include raw `prompt` strings when reward_model is set.")
            videos = self.encoder.decode_video(generated_latents)
            scores, metrics = self.reward_model.score(
                videos, prompts, source_fps=self.config.dataset.fps
            )
            return scores.mean(), metrics
        return -((generated_latents.float() - batch["latents"].float()) ** 2).mean(), {}

    def _rollout_group(
        self,
        batch: dict[str, Any],
    ) -> tuple[list[GRPOSample], torch.Tensor, Mapping[str, torch.Tensor]]:
        return rollout_flow_sde(
            batch=batch,
            shape=tuple(batch["latents"].shape),
            predict_velocity_fn=lambda x, sigma: self._predict_velocity(x, sigma, batch),
            score_reward_fn=lambda clean: self._score_reward(clean, batch),
            group_size=self.config.grpo.group_size,
            num_steps=self.config.num_inference_steps,
            shift=self.config.noise_scheduler.shift,
            noise_level=self.config.noise_level,
            timestep_fraction=self.config.timestep_fraction,
            share_init_noise=self.config.share_init_noise,
            sde_only_selected=self.config.sde_only_selected,
            device=self.dist_mgr.device,
            rng=self.rng,
            cache_ref_velocity=self.config.grpo.kl_coef > 0.0,
            reference_context_fn=self.reference_policy_context,
        )

    def _compute_policy_loss(
        self,
        sample: GRPOSample,
        advantage: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        sigma_tensor = torch.full(
            (sample.x_t.shape[0],), sample.sigma, device=self.dist_mgr.device
        )
        vel = self._predict_velocity(sample.x_t, sigma_tensor, sample.batch)
        mean, std = sde_step_mean_std(
            vel,
            sample.x_t,
            sample.sigma,
            sample.dt,
            sample.sigma_max,
            noise_level=self.config.noise_level,
        )
        log_prob = gaussian_log_prob(sample.x_next, mean, std)
        kl = None
        if self.config.grpo.kl_coef > 0.0 and sample.ref_velocity is not None:
            ref_mean, _ = sde_step_mean_std(
                sample.ref_velocity,
                sample.x_t,
                sample.sigma,
                sample.dt,
                sample.sigma_max,
                noise_level=self.config.noise_level,
            )
            kl = closed_form_gaussian_kl(mean, ref_mean, std)
        return self.compute_grpo_loss(log_prob, sample.old_log_prob, advantage, kl=kl)

    def _train_step(self) -> dict[str, Any]:
        metrics = super()._train_step()
        if self.config.generator.num_experts > 0:
            metrics.update(
                _unwrap_dit(self.generator).update_router_bias(
                    self.config.router_bias_update_speed
                )
            )
        return metrics


__all__ = ["LingBotGRPOTrainer"]


if __name__ == "__main__":
    LingBotGRPOTrainer(tyro.cli(LingBotGRPOConfig)).train()

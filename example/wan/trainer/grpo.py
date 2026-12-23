"""Flow-GRPO reinforcement learning trainer for Wan2.1-T2V (1.3B & 14B)."""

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
from example.lingbot_video.reward import BaseRewardModel, VideoRewardModel
from example.wan.config import WanGRPOConfig
from example.wan.dataset import VideoDataset
from example.wan.encoder import WanEncoder
from example.wan.model import WanDiT, build_wan_dit
from example.wan.noise_scheduler import WanNoiseScheduler


def _unwrap_dit(model: nn.Module) -> WanDiT:
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    assert isinstance(base, WanDiT)
    return base


class WanGRPOTrainer(GRPOTrainer):
    """Flow-GRPO trainer for Wan2.1-T2V using SDE log-probs, CFG, VideoReward, & LoRA KL."""

    def __init__(
        self,
        config: WanGRPOConfig,
        dataset: Dataset | None = None,
        reward_model: BaseRewardModel | None = None,
    ) -> None:
        super().__init__(config)
        self._custom_dataset = dataset
        self._custom_reward_model = reward_model
        self.encoder: WanEncoder | None = None
        self.reward_model: BaseRewardModel | None = None
        self.noise_scheduler: WanNoiseScheduler | None = None
        self._neg_prompt_embeds: torch.Tensor | None = None

    def _build_dataloader(self) -> None:
        dataset: Dataset = (
            self._custom_dataset
            if self._custom_dataset is not None
            else VideoDataset(self.config.dataset)
        )
        self.dataloader = self.data_mgr.build_train(dataset, self.config.dataloader)
        self.logger.log_data_info(self.dataloader)

    def _apply_model_tensor_parallel(self, model: nn.Module) -> nn.Module:
        _unwrap_dit(model).enable_tensor_parallel(self.tensor_parallel)
        return model

    def _apply_model_context_parallel(self, model: nn.Module) -> nn.Module:
        _unwrap_dit(model).enable_context_parallel(self.context_parallel)
        return model

    def _setup_components(self) -> None:
        has_pretrained = bool(self.config.generator.checkpoint_path)
        self.generator = self.model_mgr.build(
            lambda: build_wan_dit(self.config.generator.model_dir),
            name="wan_grpo_policy",
            meta_init=has_pretrained,
            seed=self.config.training.seed,
            dtype=None,
            lora=self.config.lora,
            parallel=self.config.parallel,
            tensor_parallel_fn=self._apply_model_tensor_parallel,
            context_parallel_fn=self._apply_model_context_parallel,
            pretrained_path=self.config.generator.checkpoint_path or None,
            strict_load=False,
        )
        self.encoder = (
            WanEncoder(self.config.encoder, device=self.dist_mgr.device)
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
            self._neg_prompt_embeds = self.encoder.encode_text([self.config.negative_prompt])
        self.noise_scheduler = WanNoiseScheduler(self.config.noise_scheduler)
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

        if "prompt_embeds" in batch:
            out["prompt_embeds"] = batch["prompt_embeds"].to(device, non_blocking=True)
        elif "prompt" in batch:
            if self.encoder is None:
                raise RuntimeError("Batch has raw `prompt` but `encoder` is not configured.")
            out["prompt_embeds"] = self.encoder.encode_text(batch["prompt"])
        else:
            raise KeyError("Batch must contain either `prompt_embeds` or `prompt`.")

        if "prompt" in batch:
            raw_prompt = batch["prompt"]
            out["prompts"] = [raw_prompt] if isinstance(raw_prompt, str) else list(raw_prompt)
        elif "prompts" in batch:
            out["prompts"] = list(batch["prompts"])

        if "latents" in batch:
            out["latents"] = batch["latents"].to(device, non_blocking=True)
            out["latent_shape"] = tuple(out["latents"].shape)
        elif self.reward_model is not None:
            bs = out["prompt_embeds"].shape[0]
            ds = self.config.dataset
            t_lat = (ds.num_frames - 1) // 4 + 1
            out["latent_shape"] = (bs, 16, t_lat, ds.height // 8, ds.width // 8)
        elif "video" in batch:
            if self.encoder is None:
                raise RuntimeError("Batch has raw `video` but `encoder` is not configured.")
            out["latents"] = self.encoder.encode_video(batch["video"])
            out["latent_shape"] = tuple(out["latents"].shape)
        else:
            raise KeyError("Batch must contain either `latents` or `video`.")

        if "neg_prompt_embeds" in batch:
            out["neg_prompt_embeds"] = batch["neg_prompt_embeds"].to(device, non_blocking=True)

        return out

    def _wan_velocity(
        self,
        x: torch.Tensor,
        t_tensor: torch.Tensor,
        prompt_embeds: torch.Tensor,
        *,
        neg_prompt_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        model_dtype = _unwrap_dit(self.generator).patch_embedding.weight.dtype
        x_in = x.to(model_dtype)
        t_2d = t_tensor[:, None].expand(-1, x.shape[2])
        scale = self.config.guidance_scale
        if scale <= 1.0:
            return self.generator(x_in, t_2d, prompt_embeds.to(model_dtype))

        neg_embeds = neg_prompt_embeds
        if neg_embeds is None:
            if self._neg_prompt_embeds is not None:
                neg_embeds = self._neg_prompt_embeds.expand(x.shape[0], -1, -1)
            else:
                neg_embeds = torch.zeros_like(prompt_embeds)

        x_cat = torch.cat([x_in, x_in], dim=0)
        t_cat = torch.cat([t_2d, t_2d], dim=0)
        p_cat = torch.cat([prompt_embeds.to(model_dtype), neg_embeds.to(model_dtype)], dim=0)
        v_cond, v_uncond = self.generator(x_cat, t_cat, p_cat).chunk(2, dim=0)
        return v_uncond + scale * (v_cond - v_uncond)

    def _predict_velocity(
        self,
        noisy: torch.Tensor,
        time: torch.Tensor,
        batch: dict[str, Any],
    ) -> torch.Tensor:
        assert self.noise_scheduler is not None
        return self._wan_velocity(
            noisy,
            self.noise_scheduler.timesteps(time),
            batch["prompt_embeds"],
            neg_prompt_embeds=batch.get("neg_prompt_embeds"),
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
            shape=batch["latent_shape"],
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


__all__ = ["WanGRPOTrainer"]


if __name__ == "__main__":
    WanGRPOTrainer(tyro.cli(WanGRPOConfig)).train()

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
import tyro
from torch import nn
from torch.utils.data import Dataset

from core.trainer import SFTTrainer
from example.lingbot_video.config import LingBotEncoderConfig, LingBotModelConfig, LingBotSFTConfig
from example.lingbot_video.dataset import LingBotVideoDataset
from example.lingbot_video.encoder import LingBotEncoder
from example.lingbot_video.model import LingBotVideoDiT
from example.lingbot_video.noise_scheduler import LingBotNoiseScheduler


def _unwrap_dit(model: nn.Module) -> LingBotVideoDiT:
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    assert isinstance(base, LingBotVideoDiT)
    return base


class LingBotSFTTrainer(SFTTrainer):
    """Flow-Matching SFT trainer for LingBot-Video (30B-A3B MoE & 1.3B Dense).

    Inherits ``core.trainer.SFTTrainer`` to compose 5D/6D parallelism
    (EP + EDP + FSDP2 + Ulysses CP + TP) cleanly via ``ModelManager``.
    """

    def __init__(self, config: LingBotSFTConfig, dataset: Dataset | None = None) -> None:
        super().__init__(config)
        self._custom_dataset = dataset

    def _build_dataloader(self) -> None:
        dataset: Dataset = (
            self._custom_dataset
            if self._custom_dataset is not None
            else LingBotVideoDataset(self.config.dataset)
        )
        self.dataloader = self.data_mgr.build_train(dataset, self.config.dataloader)
        self.logger.log_data_info(self.dataloader)

    def _build_dit(self, config: LingBotModelConfig) -> nn.Module:
        return LingBotVideoDiT(config)

    def _build_encoder(self, config: LingBotEncoderConfig | None) -> LingBotEncoder | None:
        if config is None or not config.enabled:
            return None
        return LingBotEncoder(config, device=self.dist_mgr.device)

    def _build_noise_scheduler(self) -> None:
        self.noise_scheduler = LingBotNoiseScheduler(self.config.noise_scheduler)

    def _apply_model_expert_parallel(self, model: nn.Module) -> nn.Module:
        _unwrap_dit(model).enable_expert_parallel(self.expert_parallel)
        return model

    def _apply_model_tensor_parallel(self, model: nn.Module) -> nn.Module:
        _unwrap_dit(model).enable_tensor_parallel(self.tensor_parallel)
        return model

    def _apply_model_context_parallel(self, model: nn.Module) -> nn.Module:
        _unwrap_dit(model).enable_context_parallel(self.context_parallel)
        return model

    def _prepare_batch(self, batch: Any) -> dict[str, torch.Tensor]:
        device = self.dist_mgr.device
        out: dict[str, torch.Tensor] = {}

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
            prompts = list(batch["prompt"])
            drop_prob = self.config.prompt_dropout_prob
            if drop_prob > 0.0 and self.generator.training:
                drops = torch.rand(
                    (len(prompts),), generator=self.rng, device=device
                ).tolist()
                prompts = [
                    self.config.negative_prompt if p < drop_prob else text
                    for text, p in zip(prompts, drops, strict=True)
                ]
            prompt_embeds, prompt_mask = self.encoder.encode_text(prompts)
            out["prompt_embeds"] = prompt_embeds
            out["prompt_mask"] = prompt_mask
        else:
            raise KeyError("Batch must contain either `prompt_embeds` or `prompt`.")

        return out

    def _train_one_step(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        assert self.noise_scheduler is not None
        latents = batch["latents"]
        noise = torch.randn(
            latents.shape,
            device=latents.device,
            dtype=torch.float32,
            generator=self.rng,
        )
        sigmas = self.noise_scheduler.sample_sigmas(
            latents.shape[0],
            generator=self.rng,
            device=latents.device,
        )
        noisy = self.noise_scheduler.add_noise(latents, noise, sigmas)
        target = self.noise_scheduler.training_target(latents, noise)
        timesteps = self.noise_scheduler.timesteps(sigmas)

        model_dtype = self.generator.patch_embedder.weight.dtype
        pred = self.generator(
            noisy.to(model_dtype),
            timesteps,
            batch["prompt_embeds"].to(model_dtype),
            encoder_attention_mask=batch.get("prompt_mask"),
        )
        return F.mse_loss(pred.float(), target.float())

    def _train_step(self) -> dict[str, Any]:
        metrics = super()._train_step()
        if self.config.generator.num_experts > 0:
            metrics.update(
                _unwrap_dit(self.generator).update_router_bias(
                    self.config.router_bias_update_speed
                )
            )
        return metrics


if __name__ == "__main__":
    LingBotSFTTrainer(tyro.cli(LingBotSFTConfig)).train()

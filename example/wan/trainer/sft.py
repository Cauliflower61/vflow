"""Text-to-video supervised fine-tuning for Wan2.1."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from core.trainer import SFTTrainer
from example.wan.config import WanEncoderConfig, WanModelConfig, WanSFTConfig
from example.wan.dataset import VideoDataset
from example.wan.encoder import WanEncoder
from example.wan.model import WanDiT, build_wan_dit
from example.wan.noise_scheduler import WanNoiseScheduler


def _unwrap_dit(model: nn.Module) -> WanDiT:
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    assert isinstance(base, WanDiT)
    return base


class WanSFTTrainer(SFTTrainer):
    """Flow-Matching SFT trainer for Wan2.1-T2V (1.3B & 14B)."""

    def __init__(self, config: WanSFTConfig) -> None:
        super().__init__(config)

    def _build_dataloader(self) -> None:
        self.dataloader = self.data_mgr.build_train(
            VideoDataset(self.config.dataset),
            self.config.dataloader,
        )
        self.logger.log_data_info(self.dataloader)

    def _build_encoder(self, config: WanEncoderConfig) -> WanEncoder | None:
        if not config.enabled:
            return None
        return WanEncoder(config, device=self.dist_mgr.device)

    def _build_dit(self, config: WanModelConfig) -> nn.Module:
        return build_wan_dit(config.model_dir)

    def _build_noise_scheduler(self) -> None:
        self.noise_scheduler = WanNoiseScheduler(self.config.noise_scheduler)

    def _apply_model_tensor_parallel(self, model: nn.Module) -> nn.Module:
        _unwrap_dit(model).enable_tensor_parallel(self.tensor_parallel)
        return model

    def _apply_model_context_parallel(self, model: nn.Module) -> nn.Module:
        _unwrap_dit(model).enable_context_parallel(self.context_parallel)
        return model

    @torch.no_grad()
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
            out["prompt_embeds"] = self.encoder.encode_text(prompts)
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
        timesteps = self.noise_scheduler.timesteps(sigmas)[:, None].expand(-1, latents.shape[2])

        model_dtype = _unwrap_dit(self.generator).patch_embedding.weight.dtype
        pred = self.generator(
            noisy.to(model_dtype),
            timesteps,
            batch["prompt_embeds"].to(model_dtype),
        )
        return F.mse_loss(pred.float(), target.float())


if __name__ == "__main__":
    import tyro

    WanSFTTrainer(tyro.cli(WanSFTConfig)).train()

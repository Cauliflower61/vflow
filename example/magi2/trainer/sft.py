"""Joint Audio-Video Flow-Matching SFT trainer for MAGI-2 (482B Multi-Head MoE)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import Dataset

from core.trainer import SFTTrainer
from example.magi2.config import Magi2EncoderConfig, Magi2ModelConfig, Magi2SFTConfig
from example.magi2.dataset import Magi2LatentDataset, Magi2VideoDataset
from example.magi2.encoder import Magi2Encoder
from example.magi2.model import Magi2Transformer, build_packed_sequence
from example.magi2.noise_scheduler import Magi2NoiseScheduler


def _unwrap_dit(model: nn.Module) -> Magi2Transformer:
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    assert isinstance(base, Magi2Transformer)
    return base


class Magi2SFTTrainer(SFTTrainer):
    """Joint Audio-Video Flow-Matching SFT trainer for MAGI-2.

    Composes EP + EDP + FSDP2 + Ulysses CP via ``ModelManager`` and updates MoE
    aux-loss-free router biases after each optimizer step.
    """

    def __init__(self, config: Magi2SFTConfig, dataset: Dataset | None = None) -> None:
        super().__init__(config)
        self._custom_dataset = dataset
        self._silence_latents: torch.Tensor | None = None

    def _build_dataloader(self) -> None:
        if self._custom_dataset is not None:
            dataset: Dataset = self._custom_dataset
        else:
            dataset_cfg = self.config.dataset
            fmt = dataset_cfg.format
            if fmt == "auto":
                data_path = Path(dataset_cfg.path)
                is_video_manifest = data_path.suffix in {".parquet", ".json", ".jsonl"} or (
                    data_path.is_dir() and any(data_path.glob("*.parquet"))
                )
                fmt = "video" if is_video_manifest else "latent"
            dataset = (
                Magi2LatentDataset(dataset_cfg)
                if fmt == "latent"
                else Magi2VideoDataset(dataset_cfg)
            )
        self.dataloader = self.data_mgr.build_train(dataset, self.config.dataloader)
        self.logger.log_data_info(self.dataloader)

    def _build_encoder(self, config: Magi2EncoderConfig | None) -> Magi2Encoder | None:
        if config is None or not config.enabled:
            return None
        return Magi2Encoder(config, device=self.dist_mgr.device)

    def _build_dit(self, config: Magi2ModelConfig) -> nn.Module:
        return Magi2Transformer(config)

    def _build_noise_scheduler(self) -> None:
        self.noise_scheduler = Magi2NoiseScheduler(self.config.noise_scheduler)

    def _apply_model_expert_parallel(self, model: nn.Module) -> nn.Module:
        _unwrap_dit(model).enable_expert_parallel(self.expert_parallel)
        return model

    def _apply_model_context_parallel(self, model: nn.Module) -> nn.Module:
        _unwrap_dit(model).enable_context_parallel(self.context_parallel)
        return model

    @torch.no_grad()
    def _get_silence_latents(self) -> torch.Tensor:
        if self._silence_latents is None:
            if self.encoder is None or self.encoder.audio_vae is None:
                raise RuntimeError("Audio VAE is required to encode fallback silence latents.")
            duration = self.config.dataset.num_frames / self.config.dataset.fps
            self._silence_latents = self.encoder.encode_silence(duration).to(
                self.dist_mgr.device
            )
        return self._silence_latents

    @torch.no_grad()
    def _prepare_batch(self, batch: Any) -> dict[str, torch.Tensor]:
        device = self.dist_mgr.device
        out: dict[str, torch.Tensor] = {}

        if "latents" in batch:
            latents = batch["latents"].to(device, non_blocking=True)
            out["latents"] = latents[0] if latents.ndim == 5 else latents
        elif "video" in batch:
            if self.encoder is None:
                raise RuntimeError("Batch has raw `video` but `encoder` is not configured.")
            out["latents"] = self.encoder.encode_video(batch["video"])[0]
        else:
            raise KeyError("Batch must contain either `latents` or `video`.")

        if "prompt_embeds" in batch:
            embeds = batch["prompt_embeds"].to(device, non_blocking=True)
            out["prompt_embeds"] = embeds[0] if embeds.ndim == 3 else embeds
        elif "prompt" in batch:
            if self.encoder is None:
                raise RuntimeError("Batch has raw `prompt` but `encoder` is not configured.")
            raw_prompt = batch["prompt"]
            prompt = (
                str(raw_prompt[0])
                if isinstance(raw_prompt, (list, tuple))
                else str(raw_prompt)
            )
            out["prompt_embeds"] = self.encoder.encode_text(prompt)
        else:
            raise KeyError("Batch must contain either `prompt_embeds` or `prompt`.")

        if "audio_latents" in batch:
            audio = batch["audio_latents"].to(device, non_blocking=True)
            out["audio_latents"] = audio[0] if audio.ndim == 3 else audio
        elif "audio" in batch:
            if self.encoder is None:
                raise RuntimeError("Batch has raw `audio` but `encoder` is not configured.")
            out["audio_latents"] = self.encoder.encode_audio(batch["audio"])
        elif self.encoder is not None and self.encoder.audio_vae is not None:
            out["audio_latents"] = self._get_silence_latents()

        return out

    def _train_one_step(
        self, batch: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, dict[str, float]]:
        assert self.noise_scheduler is not None
        clean_video = batch["latents"].float()  # [C, T, H, W]
        clean_audio = batch.get("audio_latents")
        if clean_audio is not None:
            clean_audio = clean_audio.float()  # [A, 64]

        device = clean_video.device
        video_noise = torch.randn(clean_video.shape, generator=self.rng, device=device)
        video_sigma, audio_sigma = self.noise_scheduler.sample_sigmas(
            1, generator=self.rng, device=device
        )
        noisy_video = self.noise_scheduler.add_noise(
            clean_video.unsqueeze(0), video_noise.unsqueeze(0), video_sigma
        )[0]

        audio_len = 0
        noisy_audio: torch.Tensor | None = None
        audio_noise: torch.Tensor | None = None
        if clean_audio is not None:
            audio_len = clean_audio.shape[0]
            audio_noise = torch.randn(clean_audio.shape, generator=self.rng, device=device)
            noisy_audio = self.noise_scheduler.add_noise(
                clean_audio.unsqueeze(0), audio_noise.unsqueeze(0), audio_sigma
            )[0]

        grid = (clean_video.shape[1], clean_video.shape[2], clean_video.shape[3])
        packed = build_packed_sequence(
            grid=grid,
            fps=self.config.dataset.fps,
            audio_len=audio_len,
            text=batch["prompt_embeds"],
            device=device,
            stride=self.config.vae_temporal_stride,
            audio_latent_fps=self.config.audio_latent_fps,
            time_pos_fps=self.config.time_pos_fps,
            time_channel_dim=self.config.generator.time_channel_dim,
            pad_multiple=self.context_parallel.size,
        )
        inputs = packed.build_inputs(
            noisy_video,
            video_sigma[0],
            audio=noisy_audio,
            audio_t=audio_sigma[0],
        )

        with torch.autocast(device_type=device.type, enabled=False):
            pred = self.generator(**inputs)
        pred_video, pred_audio = packed.split_outputs(pred, clean_video.shape[0])

        target_video = self.noise_scheduler.training_target(clean_video, video_noise)
        video_loss = F.mse_loss(pred_video.float(), target_video.float())
        metrics: dict[str, float] = {"loss/video": float(video_loss.detach().item())}

        total_loss = video_loss
        if (
            self.config.train_audio
            and self.config.audio_loss_weight > 0.0
            and clean_audio is not None
            and audio_noise is not None
        ):
            target_audio = self.noise_scheduler.training_target(clean_audio, audio_noise)
            audio_loss = F.mse_loss(pred_audio.float(), target_audio.float())
            metrics["loss/audio"] = float(audio_loss.detach().item())
            total_loss = total_loss + self.config.audio_loss_weight * audio_loss

        return total_loss, metrics

    def _train_step(self) -> dict[str, Any]:
        metrics = super()._train_step()
        if self.config.generator.moe_layers:
            metrics.update(
                _unwrap_dit(self.generator).update_router_bias(
                    self.config.router_bias_update_speed
                )
            )
        return metrics


if __name__ == "__main__":
    import tyro

    Magi2SFTTrainer(tyro.cli(Magi2SFTConfig)).train()

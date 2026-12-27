"""Text-to-video Flow-Matching SFT trainer for MiniMax-H3 (silent audio)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from core.trainer import SFTTrainer
from example.minimax_h3.config import H3EncoderConfig, H3ModelConfig, H3SFTConfig
from example.minimax_h3.dataset import LatentDataset, VideoDataset
from example.minimax_h3.encoder import MiniMaxH3Encoder
from example.minimax_h3.model import MiniMaxH3DiT
from example.minimax_h3.model.packing import build_t2v_inputs, patchify_video_latents
from example.minimax_h3.noise_scheduler import H3NoiseScheduler


def _unwrap_dit(model: nn.Module) -> MiniMaxH3DiT:
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    assert isinstance(base, MiniMaxH3DiT)
    return base


class MiniMaxH3SFTTrainer(SFTTrainer):
    """Pure T2V Flow-Matching SFT trainer for MiniMax-H3 (31B DiT, silent audio)."""

    def __init__(self, config: H3SFTConfig) -> None:
        super().__init__(config)
        self._silence_latents: torch.Tensor | None = None
        self._uncond_text: tuple[torch.Tensor, torch.Tensor] | None = None

    def _build_dataloader(self) -> None:
        dataset_cfg = self.config.dataset
        fmt = dataset_cfg.format
        if fmt == "auto":
            data_path = Path(dataset_cfg.path)
            is_video_manifest = (
                data_path.suffix in {".parquet", ".json", ".jsonl"}
                or (data_path.is_dir() and any(data_path.glob("*.parquet")))
            )
            fmt = "video" if is_video_manifest else "latent"
        dataset = LatentDataset(dataset_cfg) if fmt == "latent" else VideoDataset(dataset_cfg)
        self.dataloader = self.data_mgr.build_train(dataset, self.config.dataloader)
        self.logger.log_data_info(self.dataloader)

    def _build_encoder(self, config: H3EncoderConfig) -> MiniMaxH3Encoder | None:
        if not config.enabled:
            return None
        return MiniMaxH3Encoder(config, device=self.dist_mgr.device)

    def _build_dit(self, config: H3ModelConfig) -> nn.Module:
        model_dir = Path(config.path) / "transformer"
        if not (model_dir / "config.json").is_file():
            model_dir = Path(config.path)
        model = MiniMaxH3DiT.from_config_dir(model_dir)
        model.set_attention_backend(config.attention_backend)
        return model

    def _build_noise_scheduler(self) -> None:
        self.noise_scheduler = H3NoiseScheduler(self.config.noise_scheduler)

    def _apply_model_tensor_parallel(self, model: nn.Module) -> nn.Module:
        _unwrap_dit(model).enable_tensor_parallel(self.tensor_parallel)
        return model

    def _apply_model_context_parallel(self, model: nn.Module) -> nn.Module:
        _unwrap_dit(model).enable_context_parallel(self.context_parallel)
        return model

    @torch.no_grad()
    def _get_silence_latents(self) -> torch.Tensor:
        if self._silence_latents is None:
            if self.encoder is None:
                raise RuntimeError("Audio VAE is required to encode silence latents.")
            duration = self.config.dataset.num_frames / self.config.dataset.fps
            self._silence_latents = self.encoder.encode_silence(duration).to(
                self.dist_mgr.device
            )
        return self._silence_latents

    @torch.no_grad()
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

        if "prompt_embeds" in batch and "text_token_tags" in batch:
            embeds = batch["prompt_embeds"].to(device, non_blocking=True)
            tags = batch["text_token_tags"].to(device, non_blocking=True)
            out["prompt_embeds"] = embeds[0] if embeds.ndim == 3 else embeds
            out["text_token_tags"] = tags[0] if tags.ndim == 2 else tags
        elif "prompt" in batch:
            if self.encoder is None:
                raise RuntimeError("Batch has raw `prompt` but `encoder` is not configured.")
            prompt = str(batch["prompt"][0])
            drop_prob = self.config.prompt_dropout_prob
            if (
                drop_prob > 0.0
                and self.generator.training
                and float(torch.rand((), generator=self.rng, device=device)) < drop_prob
            ):
                prompt = self.config.negative_prompt
            embeds, tags = self.encoder.encode_text(prompt)
            out["prompt_embeds"] = embeds
            out["text_token_tags"] = tags
        else:
            raise KeyError("Batch must contain either `prompt_embeds` or `prompt`.")

        out["audio_latents"] = self._get_silence_latents()
        return out

    @torch.no_grad()
    def _get_uncond_text(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self._uncond_text is None:
            if self.encoder is None:
                raise RuntimeError(
                    "Text encoder is required for training_cfg_scale > 1.0."
                )
            embeds, tags = self.encoder.encode_text(self.config.negative_prompt)
            self._uncond_text = (embeds.to(self.dist_mgr.device), tags.to(self.dist_mgr.device))
        return self._uncond_text

    def _train_one_step(self, batch: dict[str, Any]) -> torch.Tensor:
        assert self.noise_scheduler is not None
        latents = batch["latents"]
        clean_video = patchify_video_latents(latents, (1, 2, 2))[None].float()
        silence = batch["audio_latents"][None].float()

        video_noise = torch.randn(
            clean_video.shape, generator=self.rng, device=clean_video.device
        )
        audio_noise = torch.randn(
            silence.shape, generator=self.rng, device=silence.device
        )
        vs, aus = self.noise_scheduler.sample_sigmas(
            clean_video.shape[0],
            generator=self.rng,
            device=clean_video.device,
        )
        noisy_video = self.noise_scheduler.add_noise(clean_video, video_noise, vs)
        noisy_audio = self.noise_scheduler.add_noise(silence, audio_noise, aus)

        latent_shape = tuple(latents.shape[2:])
        scale = self.config.training_cfg_scale
        with torch.autocast(device_type=self.dist_mgr.device.type, enabled=False):
            if scale > 1.0:
                uncond_embeds, uncond_tags = self._get_uncond_text()
                uncond_inputs = build_t2v_inputs(
                    noisy_video,
                    noisy_audio,
                    uncond_embeds[None],
                    uncond_tags,
                    latent_shape=latent_shape,
                    fps=self.config.dataset.fps,
                    video_sigma=vs[0],
                    audio_sigma=aus[0],
                )
                with torch.no_grad():
                    unconditional, _ = self.generator(**uncond_inputs)
            inputs = build_t2v_inputs(
                noisy_video,
                noisy_audio,
                batch["prompt_embeds"][None],
                batch["text_token_tags"],
                latent_shape=latent_shape,
                fps=self.config.dataset.fps,
                video_sigma=vs[0],
                audio_sigma=aus[0],
            )
            pred_video, _ = self.generator(**inputs)
        pred_video = pred_video.float()
        if scale > 1.0:
            pred_video = (pred_video + (scale - 1.0) * unconditional.float()) / scale
        target_video = self.noise_scheduler.training_target(clean_video, video_noise)
        return F.mse_loss(pred_video, target_video.float())


if __name__ == "__main__":
    import tyro

    MiniMaxH3SFTTrainer(tyro.cli(H3SFTConfig)).train()

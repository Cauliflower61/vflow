"""Frozen MiniMax-H3 T2V encoders (Qwen3-VL + pure-PyTorch Video/Audio VAE, zero diffusers)."""

from __future__ import annotations

import os

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import DeviceMesh, init_device_mesh
from transformers import (
    Qwen2TokenizerFast,
    Qwen3VLForConditionalGeneration,
    Qwen3VLProcessor,
)

from core.config import FSDPConfig
from core.distributed import FSDP
from core.utils import resolve_dtype
from example.minimax_h3.config import H3EncoderConfig
from example.minimax_h3.model.audio_vae import MiniMaxH3AudioVAE
from example.minimax_h3.model.packing import (
    MINIMAX_H3_PIXEL_MEAN,
    MINIMAX_H3_PIXEL_STD,
    MINIMAX_H3_TEXT_ENCODER_LAYER,
    MINIMAX_H3_TEXT_TAG,
)
from example.minimax_h3.model.vae import MiniMaxH3VideoVAE


def _build_text_encoder_mesh(device: torch.device, shard_size: int) -> DeviceMesh | None:
    """Fold the full world into a decoupled 1D/2D ``(dp_replicate, dp_shard)`` mesh."""
    if not dist.is_initialized():
        return None
    world_size = dist.get_world_size()
    if world_size <= 1 or shard_size == 1:
        return None

    if shard_size == -1:
        effective_shard = world_size
    elif shard_size == 0:
        local_world_size = int(os.environ.get("LOCAL_WORLD_SIZE", str(world_size)))
        effective_shard = min(local_world_size, world_size)
    elif shard_size > 1:
        effective_shard = shard_size
    else:
        raise ValueError(f"text_fsdp_shard_size must be -1, 0, or >= 1, got {shard_size}")

    if world_size % effective_shard != 0:
        raise ValueError(
            f"world_size ({world_size}) must be divisible by text_fsdp_shard_size "
            f"({effective_shard})"
        )

    dp_replicate = world_size // effective_shard
    if dp_replicate == 1:
        return init_device_mesh(device.type, (effective_shard,), mesh_dim_names=("dp_shard",))
    return init_device_mesh(
        device.type,
        (dp_replicate, effective_shard),
        mesh_dim_names=("dp_replicate", "dp_shard"),
    )


class MiniMaxH3Encoder:
    """Frozen Qwen3-VL text encoder and pure-PyTorch MiniMax-H3 Video/Audio VAEs."""

    def __init__(
        self,
        config: H3EncoderConfig,
        *,
        device: torch.device,
    ) -> None:
        self.config = config
        self.device = device
        self.tokenizer = None
        self.processor = None
        self.text_encoder: torch.nn.Module | None = None
        self.text_encoder_mesh: DeviceMesh | None = None
        self.vae: MiniMaxH3VideoVAE | None = None
        self.latents_mean: torch.Tensor | None = None
        self.latents_std: torch.Tensor | None = None
        self.audio_vae: MiniMaxH3AudioVAE | None = None
        self.audio_latents_mean: torch.Tensor | None = None
        self.audio_latents_std: torch.Tensor | None = None

        if config.load_text_encoder and config.resolved_text_encoder_path:
            self.tokenizer = Qwen2TokenizerFast.from_pretrained(
                config.resolved_tokenizer_path, local_files_only=True
            )
            self.processor = Qwen3VLProcessor.from_pretrained(
                config.resolved_processor_path, local_files_only=True
            )
            text_encoder = (
                Qwen3VLForConditionalGeneration.from_pretrained(
                    config.resolved_text_encoder_path,
                    dtype=resolve_dtype(config.text_dtype),
                    device_map="cpu",
                    local_files_only=True,
                )
                .eval()
                .requires_grad_(False)
            )
            self.text_encoder_mesh = _build_text_encoder_mesh(device, config.text_fsdp_shard_size)
            if self.text_encoder_mesh is not None:
                FSDP(self.text_encoder_mesh).apply(
                    text_encoder.model,
                    FSDPConfig(
                        module_names=("language_model.layers", "visual.blocks"),
                        param_dtype=None,
                    ),
                )
            else:
                # H3 only calls .model; the unused LM head stays on CPU.
                text_encoder.model.to(device)
            self.text_encoder = text_encoder

        if config.load_video_vae and config.resolved_vae_path:
            self.vae = MiniMaxH3VideoVAE.from_dir(
                config.resolved_vae_path,
                dtype=torch.float32,
                device=device,
                compile_encoder=config.compile_vae,
            )
            self.latents_mean = torch.tensor(
                self.vae.config.latents_mean, device=device, dtype=torch.float32
            ).view(1, -1, 1, 1, 1)
            self.latents_std = torch.tensor(
                self.vae.config.latents_std, device=device, dtype=torch.float32
            ).view(1, -1, 1, 1, 1)

        if config.load_audio_vae and config.resolved_audio_vae_path:
            self.audio_vae = MiniMaxH3AudioVAE.from_dir(
                config.resolved_audio_vae_path,
                dtype=torch.float32,
                device=device,
            )
            self.audio_latents_mean = torch.tensor(
                self.audio_vae.config.latents_mean, device=device, dtype=torch.float32
            ).view(1, 1, -1)
            self.audio_latents_std = torch.tensor(
                self.audio_vae.config.latents_std, device=device, dtype=torch.float32
            ).view(1, 1, -1)

    @torch.no_grad()
    def encode_text(self, text: str) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode a T2V prompt into ``(prompt_embeds[L, D], text_token_tags[L])``."""
        if self.text_encoder is None or self.tokenizer is None or self.processor is None:
            raise RuntimeError(
                "Text encoder is not loaded; set encoder.model_dir / text_encoder_path."
            )
        token_ids = self.tokenizer(text, add_special_tokens=False)["input_ids"]
        input_ids = torch.tensor([token_ids], dtype=torch.long, device=self.device)
        mm_types = torch.tensor(
            self.processor.create_mm_token_type_ids([token_ids]),
            dtype=torch.long,
            device=self.device,
        )
        outputs = self.text_encoder.model(
            input_ids=input_ids,
            attention_mask=torch.ones_like(input_ids),
            mm_token_type_ids=mm_types,
            use_cache=False,
            output_hidden_states=True,
        )
        embeds = (
            outputs.hidden_states[MINIMAX_H3_TEXT_ENCODER_LAYER][0]
            .to(resolve_dtype(self.config.text_dtype))
            .contiguous()
        )
        tags = torch.full(
            (len(token_ids),), MINIMAX_H3_TEXT_TAG, dtype=torch.long, device=self.device
        )
        return embeds, tags

    @torch.no_grad()
    def encode_video(self, frames: torch.Tensor) -> torch.Tensor:
        """Encode ``[B, 3, T, H, W]`` video (uint8 or float ``[0, 1]``) to DiT latents."""
        if self.vae is None or self.latents_mean is None or self.latents_std is None:
            raise RuntimeError("VAE is not loaded; set encoder.model_dir / vae_path.")

        if frames.dtype == torch.uint8:
            pixels = frames.to(self.device, dtype=torch.float32, non_blocking=True).div_(255.0)
        else:
            pixels = frames.to(self.device, dtype=torch.float32, non_blocking=True)

        mean = pixels.new_tensor(MINIMAX_H3_PIXEL_MEAN).view(1, 3, 1, 1, 1)
        std = pixels.new_tensor(MINIMAX_H3_PIXEL_STD).view(1, 3, 1, 1, 1)
        latents = self.vae.encode((pixels - mean) / std, tile_batch_size=self.config.tile_batch_size)
        return ((latents - self.latents_mean) / self.latents_std).contiguous()

    @torch.no_grad()
    def decode_video(self, latents: torch.Tensor) -> torch.Tensor:
        """Decode normalized DiT latents ``[B, 24, T, H, W]`` to ``[0, 1]`` RGB video."""
        if self.vae is None or self.latents_mean is None or self.latents_std is None:
            raise RuntimeError("VAE is not loaded; set encoder.model_dir / vae_path.")

        vae_latents = (
            latents.to(self.device, dtype=torch.float32, non_blocking=True) * self.latents_std
            + self.latents_mean
        )
        frames = self.vae.decode(vae_latents).float()
        mean = frames.new_tensor(MINIMAX_H3_PIXEL_MEAN).view(1, 3, 1, 1, 1)
        std = frames.new_tensor(MINIMAX_H3_PIXEL_STD).view(1, 3, 1, 1, 1)
        return (frames * std + mean).clamp_(0.0, 1.0)

    @torch.no_grad()
    def encode_audio(self, waveform: torch.Tensor) -> torch.Tensor:
        """Encode stereo ``[2, samples]`` waveform to normalized ``[2 * T_aud, 32]`` features."""
        if (
            self.audio_vae is None
            or self.audio_latents_mean is None
            or self.audio_latents_std is None
        ):
            raise RuntimeError("Audio VAE is not loaded; set encoder.model_dir / audio_vae_path.")
        with torch.autocast(device_type=self.device.type, enabled=False):
            latent = self.audio_vae.encode(
                waveform[:, None].to(self.device, torch.float32)
            ).float()
        latent = latent.transpose(1, 2)
        return (
            ((latent - self.audio_latents_mean) / self.audio_latents_std)
            .reshape(-1, 32)
            .contiguous()
        )

    @torch.no_grad()
    def encode_silence(self, duration: float) -> torch.Tensor:
        """Encode silence for ``duration`` seconds, aligned to audio latent frames."""
        if self.audio_vae is None:
            raise RuntimeError("Audio VAE is not loaded; set encoder.model_dir / audio_vae_path.")
        num_latents = round(duration * self.audio_vae.config.sampling_rate / 800)
        return self.encode_audio(torch.zeros(2, num_latents * 800))


__all__ = ["MiniMaxH3Encoder"]

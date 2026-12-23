"""Frozen Wan video VAE and UMT5 text encoder (zero diffusers)."""

from __future__ import annotations

from collections.abc import Sequence
import html
import os
from pathlib import Path
import re

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import DeviceMesh, init_device_mesh
from transformers import AutoTokenizer, UMT5EncoderModel

from core.config import FSDPConfig
from core.distributed import FSDP
from core.utils import resolve_dtype
from example.wan.config import WanEncoderConfig
from example.wan.model.vae import WanVAE


def _clean_prompt(text: str) -> str:
    text = html.unescape(html.unescape(text))
    return re.sub(r"\s+", " ", text).strip()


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


class WanEncoder:
    """Frozen UMT5 text encoder and pure-PyTorch Wan 3D Causal VAE."""

    def __init__(
        self,
        config: WanEncoderConfig,
        *,
        device: torch.device,
    ) -> None:
        self.config = config
        self.device = device
        self.tokenizer = None
        self.text_encoder: torch.nn.Module | None = None
        self.text_encoder_mesh: DeviceMesh | None = None
        self.vae: WanVAE | None = None
        self.latents_mean: torch.Tensor | None = None
        self.latents_std: torch.Tensor | None = None

        if config.load_text_encoder and config.resolved_text_encoder_path:
            self.tokenizer = AutoTokenizer.from_pretrained(
                config.resolved_tokenizer_path, local_files_only=True
            )
            text_encoder = (
                UMT5EncoderModel.from_pretrained(
                    config.resolved_text_encoder_path,
                    dtype=resolve_dtype(config.text_dtype),
                    local_files_only=True,
                )
                .eval()
                .requires_grad_(False)
            )
            self.text_encoder_mesh = _build_text_encoder_mesh(device, config.text_fsdp_shard_size)
            if self.text_encoder_mesh is not None:
                self.text_encoder = FSDP(self.text_encoder_mesh).apply(
                    text_encoder,
                    FSDPConfig(module_names=("encoder.block",), param_dtype=None),
                )
            else:
                self.text_encoder = text_encoder.to(device)

        if config.load_vae and config.resolved_vae_path:
            self.vae = WanVAE.from_dir(
                Path(config.resolved_vae_path),
                dtype=resolve_dtype(config.vae_dtype),
                device=device,
            )
            self.latents_mean = torch.tensor(
                self.vae.config.latents_mean, device=device, dtype=torch.float32
            ).view(1, -1, 1, 1, 1)
            self.latents_std = torch.tensor(
                self.vae.config.latents_std, device=device, dtype=torch.float32
            ).view(1, -1, 1, 1, 1)

    @torch.no_grad()
    def encode_text(self, prompts: Sequence[str]) -> torch.Tensor:
        if self.text_encoder is None or self.tokenizer is None:
            raise RuntimeError("Text encoder is not loaded (set encoder.load_text_encoder=True).")
        tokens = self.tokenizer(
            [_clean_prompt(prompt) for prompt in prompts],
            max_length=self.config.max_sequence_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        ).to(self.device)
        embeds = self.text_encoder(**tokens).last_hidden_state
        return embeds.masked_fill(~tokens.attention_mask.bool().unsqueeze(-1), 0)

    @torch.no_grad()
    def encode_video(self, frames: torch.Tensor) -> torch.Tensor:
        """Encode ``[B, 3, T, H, W]`` video (uint8 or float ``[0, 1]``) to DiT latents."""
        if self.vae is None or self.latents_mean is None or self.latents_std is None:
            raise RuntimeError("VAE is not loaded; set encoder.model_dir / vae_path.")

        if frames.dtype == torch.uint8:
            video = frames.to(self.device, dtype=torch.float32, non_blocking=True)
            video = video.div_(127.5).sub_(1.0)
        else:
            video = frames.to(self.device, dtype=torch.float32, non_blocking=True)
            video = video.mul_(2.0).sub_(1.0)

        latents = self.vae.encode(video.to(dtype=self.vae.dtype)).float()
        return (latents - self.latents_mean) / self.latents_std

    @torch.no_grad()
    def decode_video(self, latents: torch.Tensor) -> torch.Tensor:
        """Decode normalized DiT latents ``[B, 16, T, H, W]`` to ``[0, 1]`` RGB video."""
        if self.vae is None or self.latents_mean is None or self.latents_std is None:
            raise RuntimeError("VAE is not loaded; set encoder.model_dir / vae_path.")

        vae_latents = (
            latents.to(self.device, dtype=torch.float32, non_blocking=True) * self.latents_std
            + self.latents_mean
        ).to(dtype=self.vae.dtype)
        frames = self.vae.decode(vae_latents).float()
        return (frames + 1.0) * 0.5


__all__ = ["WanEncoder"]

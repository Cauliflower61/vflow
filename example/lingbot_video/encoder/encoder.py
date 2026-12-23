"""Frozen online encoders for LingBot-Video: Qwen3-VL text encoder + zero-diffusers WanVAE."""

from __future__ import annotations

from collections.abc import Sequence
import os

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import DeviceMesh, init_device_mesh
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

from core.config import FSDPConfig
from core.distributed import FSDP
from core.utils import resolve_dtype
from example.lingbot_video.config import LingBotEncoderConfig
from example.wan.model.vae import WanVAE

PROMPT_TEMPLATE = (
    "<|im_start|>system\nGiven a user input that may include a text prompt alone, "
    "a text prompt with an image reference, or a text prompt with a video reference "
    'or a video reference alone, generate an "Enhanced prompt" that provides detailed '
    "visual descriptions suitable for video generation. Evaluate the level of detail "
    "in the user's input: if it is simple, enrich it by adding specifics about colors, "
    "shapes, sizes, textures, lighting, motion dynamics, camera movement, temporal "
    "progression, and spatial relationships to create vivid, concrete, and temporally "
    "coherent scenes to create vivid and concrete scenes. Please generate only the "
    "enhanced description for the prompt below and avoid including any additional "
    "commentary or evaluations:<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n"
    "<|im_start|>assistant\n"
)


def _build_text_encoder_mesh(device: torch.device, shard_size: int) -> DeviceMesh | None:
    """Fold the full world into a decoupled 1D/2D ``(dp_replicate, dp_shard)`` mesh.

    Decouples the frozen text encoder from DiT's 5D ``(pp, dp_replicate, dp_shard, cp, tp)``
    topology so sharding stays intra-node over NVLink regardless of DiT's TP/CP/PP layout.
    """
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


class LingBotEncoder:
    """Frozen Qwen3-VL text encoder and pure-PyTorch Wan 3D Causal VAE for LingBot-Video.

    Supports loading the text encoder, the VAE, or both independently via
    ``LingBotEncoderConfig.load_text_encoder`` and ``LingBotEncoderConfig.load_vae``.
    """

    def __init__(
        self,
        config: LingBotEncoderConfig,
        *,
        device: torch.device,
    ) -> None:
        self.config = config
        self.device = device
        self.processor = None
        self.text_encoder: torch.nn.Module | None = None
        self.text_encoder_mesh: DeviceMesh | None = None
        self.vae: WanVAE | None = None
        self.latents_mean: torch.Tensor | None = None
        self.latents_std: torch.Tensor | None = None
        self._crop_start: int | None = None

        if config.load_text_encoder and config.resolved_text_encoder_path:
            processor_path = config.resolved_processor_path or config.resolved_text_encoder_path
            self.processor = AutoProcessor.from_pretrained(processor_path, local_files_only=True)
            text_encoder = (
                Qwen3VLForConditionalGeneration.from_pretrained(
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
                    FSDPConfig(module_names=("model.language_model.layers",), param_dtype=None),
                )
            else:
                self.text_encoder = text_encoder.to(device)

        if config.load_vae and config.resolved_vae_path:
            self.vae = WanVAE.from_dir(
                config.resolved_vae_path,
                dtype=resolve_dtype(config.vae_dtype),
                device=device,
            )
            self.latents_mean = torch.tensor(
                self.vae.config.latents_mean, device=device, dtype=torch.float32
            ).view(1, -1, 1, 1, 1)
            self.latents_std = torch.tensor(
                self.vae.config.latents_std, device=device, dtype=torch.float32
            ).view(1, -1, 1, 1, 1)

    def _compute_crop_start(self) -> int:
        if self._crop_start is None:
            assert self.processor is not None
            marker = "<|USER_INPUT_MARKER|>"
            marked = PROMPT_TEMPLATE.format(marker)
            marker_pos = marked.find(marker)
            if marker_pos < 0:
                self._crop_start = 0
            else:
                prefix = self.processor(
                    text=marked[:marker_pos],
                    images=None,
                    videos=None,
                    return_tensors="pt",
                )
                self._crop_start = int(prefix["input_ids"].shape[1])
        return self._crop_start

    @torch.no_grad()
    def encode_text(self, prompts: str | Sequence[str]) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode raw prompt string(s) into ``(prompt_embeds, prompt_mask)``."""
        if self.text_encoder is None or self.processor is None:
            raise RuntimeError(
                "Text encoder is not loaded; set encoder.model_dir / text_encoder_path."
            )

        prompt_list = [prompts] if isinstance(prompts, str) else list(prompts)
        texts = [PROMPT_TEMPLATE.format(p) for p in prompt_list]
        inputs = self.processor(
            text=texts,
            images=None,
            videos=None,
            do_resize=False,
            truncation=True,
            max_length=self.config.max_sequence_length,
            padding="longest",
            return_tensors="pt",
        ).to(self.device)

        outputs = self.text_encoder(**inputs, output_hidden_states=True)
        prompt_embeds = outputs.hidden_states[-(self.config.hidden_state_skip_layer + 1)]
        prompt_mask = inputs["attention_mask"]

        crop_start = self._compute_crop_start()
        if crop_start > 0:
            prompt_embeds = prompt_embeds[:, crop_start:]
            prompt_mask = prompt_mask[:, crop_start:]

        return prompt_embeds, prompt_mask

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


__all__ = ["LingBotEncoder", "PROMPT_TEMPLATE"]

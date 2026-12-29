"""Frozen MAGI-2 online encoders (Qwen3.5-27B + pure-PyTorch Wan2.2 VAE + εar-VAE)."""

from __future__ import annotations

import math
import os
from typing import Any

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import DeviceMesh, init_device_mesh

from core.config import FSDPConfig
from core.distributed import FSDP
from core.utils import resolve_dtype
from example.magi2.config import Magi2EncoderConfig
from example.magi2.model.audio_vae import Magi2AudioVAE
from example.magi2.model.vae import Magi2VideoVAE, get_vae2_2

# Verbatim MAGI-2 conditioning text prompt prefix (changing/translating shifts features).
MAGI2_RULES_PREFIX = (
    "以下是本次请求的参考素材。ref_N 是全局槽位编号；figure_N、video_N、\n"
    "audio_N 是各模态内的槽位编号。同一行两个编号指同一个参考槽位。\n"
    "请结合参考素材理解后面的 User Prompt。\n\n"
)
_USER_PROMPT_LABEL = "User Prompt:"
_USER_PROMPT_MARKER = "User Prompt:\n"
_MAX_PROMPT_TOKENS = 16384
MAGI2_FEATURE_LAYER = 61  # hidden_states[-3] of Qwen3.5-27B (64 decoder layers)
MAGI2_FEATURE_DIM = 5120


def _build_text_encoder_mesh(device: torch.device, shard_size: int) -> DeviceMesh | None:
    """Fold world ranks into a decoupled 1D/2D ``(dp_replicate, dp_shard)`` mesh."""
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


def _find_subsequence(ids: list[int], needle: list[int], after: int = 0) -> int:
    for idx in range(after, len(ids) - len(needle) + 1):
        if ids[idx : idx + len(needle)] == needle:
            return idx
    raise ValueError(f"missing Qwen marker {needle}")


class Magi2Encoder:
    """Frozen Qwen3.5-27B text encoder + Wan2.2 48-ch Video VAE + εar-VAE Audio VAE."""

    def __init__(
        self,
        config: Magi2EncoderConfig,
        *,
        device: torch.device,
    ) -> None:
        self.config = config
        self.device = device
        self.processor: Any = None
        self.text_encoder: torch.nn.Module | None = None
        self.text_encoder_mesh: DeviceMesh | None = None
        self.vae: Magi2VideoVAE | None = None
        self.audio_vae: Magi2AudioVAE | None = None

        if config.load_text_encoder and config.resolved_text_encoder_path:
            from transformers import AutoProcessor, Qwen3_5Model

            self.processor = AutoProcessor.from_pretrained(
                config.resolved_text_encoder_path, local_files_only=True
            )
            text_encoder = (
                Qwen3_5Model.from_pretrained(
                    config.resolved_text_encoder_path,
                    dtype=resolve_dtype(config.text_dtype),
                    attn_implementation="sdpa",
                    local_files_only=True,
                )
                .eval()
                .requires_grad_(False)
            )
            self.text_encoder_mesh = _build_text_encoder_mesh(
                device, config.text_fsdp_shard_size
            )
            if self.text_encoder_mesh is not None:
                FSDP(self.text_encoder_mesh).apply(
                    text_encoder,
                    FSDPConfig(
                        module_names=("language_model.layers", "visual.blocks"),
                        param_dtype=None,
                        cpu_offload=config.offload_text_encoder,
                    ),
                )
            elif not config.offload_text_encoder:
                text_encoder.to(device)
            self.text_encoder = text_encoder

        if config.load_video_vae and config.resolved_vae_path:
            self.vae = get_vae2_2(
                config.resolved_vae_path,
                device=device,
                weight_dtype=resolve_dtype(config.vae_dtype),
            )

        if (
            config.load_audio_vae
            and config.resolved_audio_vae_path
            and config.resolved_audio_latent_stats_path
        ):
            self.audio_vae = Magi2AudioVAE(
                config.resolved_audio_vae_path,
                config.resolved_audio_latent_stats_path,
                device=device,
            )

    @torch.no_grad()
    def encode_text(self, prompt: str) -> torch.Tensor:
        """Encode a text prompt into ``[L, 5120]`` bf16 features from Qwen3.5 layer 61."""
        if self.text_encoder is None or self.processor is None:
            raise RuntimeError("Text encoder is not loaded in Magi2Encoder.")

        content = [
            {"type": "text", "text": MAGI2_RULES_PREFIX},
            {"type": "text", "text": _USER_PROMPT_MARKER + prompt},
        ]
        inputs = self.processor.apply_chat_template(
            [{"role": "user", "content": content}],
            tokenize=True,
            add_generation_prompt=False,
            return_dict=True,
            return_tensors="pt",
            processor_kwargs={"cap_pixels_per_frame": False},
        )

        # Rebuild the suffix after "User Prompt:" so "\n" and prompt are tokenized separately.
        tokenizer = self.processor.tokenizer
        ids = inputs["input_ids"][0].tolist()
        label = tokenizer.encode(_USER_PROMPT_LABEL, add_special_tokens=False)
        separator = _find_subsequence(ids, label) + len(label)
        end_marker = tokenizer.convert_tokens_to_ids("<|im_end|>")
        prompt_end = max(
            (i for i in range(separator, len(ids)) if ids[i] == end_marker),
            default=len(ids),
        )
        delimiter = tokenizer.encode("\n", add_special_tokens=False)
        prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
        if len(prompt_ids) > _MAX_PROMPT_TOKENS:
            raise ValueError(
                f"at most {_MAX_PROMPT_TOKENS} prompt tokens supported, got {len(prompt_ids)}"
            )
        tail = delimiter + prompt_ids
        for key in ("input_ids", "attention_mask", "mm_token_type_ids"):
            if key in inputs:
                old = inputs[key][0].tolist()
                fill = tail if key == "input_ids" else [int(key == "attention_mask")] * len(tail)
                inputs[key] = torch.tensor(
                    [old[:separator] + fill + old[prompt_end:]], dtype=inputs[key].dtype
                )
        prompt_start = separator + len(delimiter)

        device_inputs = {
            k: v.to(self.device)
            for k, v in inputs.items()
            if isinstance(v, torch.Tensor)
        }
        single_rank_offload = (
            self.config.offload_text_encoder and self.text_encoder_mesh is None
        )
        if single_rank_offload:
            self.text_encoder.to(self.device)
        try:
            forward_kwargs: dict[str, Any] = {
                "input_ids": device_inputs["input_ids"],
                "attention_mask": device_inputs["attention_mask"],
                "use_cache": False,
                "output_hidden_states": [MAGI2_FEATURE_LAYER],
            }
            if "mm_token_type_ids" in device_inputs:
                forward_kwargs["mm_token_type_ids"] = device_inputs["mm_token_type_ids"]
            result = self.text_encoder(**forward_kwargs)
            features = result.hidden_states[-3][0, prompt_start:].to(
                device=self.device, dtype=torch.bfloat16
            )
        finally:
            if single_rank_offload:
                self.text_encoder.to("cpu")
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        if not torch.isfinite(features).all():
            raise ValueError("Qwen3.5 text encoder produced non-finite features.")
        return features

    @torch.no_grad()
    def encode_video(self, video: torch.Tensor) -> torch.Tensor:
        """Encode ``[B, 3, T, H, W]`` (uint8 [0, 255] or float [0, 1]) to 48-ch latents."""
        if self.vae is None:
            raise RuntimeError("Video VAE is not loaded in Magi2Encoder.")
        if video.dtype == torch.uint8:
            pixels = video.to(device=self.device, dtype=torch.float32).div_(127.5).sub_(1.0)
        else:
            pixels = video.to(device=self.device, dtype=torch.float32).mul(2.0).sub_(1.0)
        return self.vae.encode(pixels.to(self.vae.dtype))

    @torch.no_grad()
    def decode_video(self, latents: torch.Tensor) -> torch.Tensor:
        """Decode ``[B, 48, T', H', W']`` latents -> ``[B, 3, T, H, W]`` float32 in ``[0, 1]``."""
        if self.vae is None:
            raise RuntimeError("Video VAE is not loaded in Magi2Encoder.")
        decoded = self.vae.decode(latents.to(device=self.device, dtype=self.vae.dtype))
        return decoded.float().mul(0.5).add(0.5).clamp(0.0, 1.0)

    @torch.no_grad()
    def encode_audio(self, waveform: torch.Tensor) -> torch.Tensor:
        """Encode ``[2, S]`` or ``[1, 2, S]`` stereo 44.1 kHz waveform -> ``[A, 64]`` latents."""
        if self.audio_vae is None:
            raise RuntimeError("Audio VAE is not loaded in Magi2Encoder.")
        if waveform.ndim == 3:
            waveform = waveform[0]
        return self.audio_vae.encode(waveform)

    @torch.no_grad()
    def encode_silence(self, duration_seconds: float) -> torch.Tensor:
        """Encode stereo silence of ``duration_seconds`` -> ``[A, 64]`` normalized latents."""
        if self.audio_vae is None:
            raise RuntimeError("Audio VAE is not loaded in Magi2Encoder.")
        hop = self.audio_vae.hop_length
        num_samples = max(
            hop,
            math.ceil(duration_seconds * self.audio_vae.sample_rate / hop) * hop,
        )
        silence = torch.zeros(2, num_samples, dtype=torch.float32, device=self.device)
        return self.audio_vae.encode(silence)

    @torch.no_grad()
    def decode_audio(self, latents: torch.Tensor) -> torch.Tensor:
        """Decode ``[A, 64]`` audio latents -> ``[2, S]`` stereo 44.1 kHz float32 waveform."""
        if self.audio_vae is None:
            raise RuntimeError("Audio VAE is not loaded in Magi2Encoder.")
        return self.audio_vae.decode(latents)


__all__ = [
    "MAGI2_FEATURE_DIM",
    "MAGI2_FEATURE_LAYER",
    "MAGI2_RULES_PREFIX",
    "Magi2Encoder",
]

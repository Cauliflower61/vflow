"""Pure-PyTorch T2V packed-sequence geometry for MiniMax-H3 (zero diffusers)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

# Per-row modality tags (checkpoint AdaLN table contract).
MINIMAX_H3_VIDEO_TAG = 0
MINIMAX_H3_TEXT_TAG = 1
MINIMAX_H3_AUDIO_TAG = 2

# Video VAE pixel normalization (ImageNet RGB over [0, 1]).
MINIMAX_H3_PIXEL_MEAN = (0.485, 0.456, 0.406)
MINIMAX_H3_PIXEL_STD = (0.229, 0.224, 0.225)

# Qwen3-VL unnormalized hidden state layer index.
MINIMAX_H3_TEXT_ENCODER_LAYER = 50

# Audio VAE geometry: 40 latents/s at 32 kHz (hop=800), stereo channels.
MINIMAX_H3_AUDIO_LATENTS_PER_SECOND = 40
MINIMAX_H3_AUDIO_CHANNELS = 2

_ROPE_FRAME_RESCALE = 5.0 / 3.0
_ROPE_FRAMES_PER_LATENT = (1, 4, 4, 4, 4)
_ROPE_SPATIAL_SCALE = 32


@dataclass
class MiniMaxH3PackedSequence:
    sequence_length: int
    position_ids: torch.Tensor
    token_tags: torch.Tensor
    video_indices: torch.Tensor
    audio_indices: torch.Tensor
    text_indices: torch.Tensor


def patchify_video_latents(
    latents: torch.Tensor, patch_size: tuple[int, int, int]
) -> torch.Tensor:
    """Pack ``[B, C, T, H, W]`` video latents into ``[B*N, C*pt*ph*pw]`` rows."""
    patch_t, patch_h, patch_w = patch_size
    batch_size, channels, num_frames, height, width = latents.shape
    if num_frames % patch_t or height % patch_h or width % patch_w:
        raise ValueError(
            f"Latents of shape {tuple(latents.shape)} are not divisible by patch {patch_size}."
        )
    latents = latents.reshape(
        batch_size,
        channels,
        num_frames // patch_t,
        patch_t,
        height // patch_h,
        patch_h,
        width // patch_w,
        patch_w,
    )
    latents = latents.permute(0, 2, 4, 6, 1, 3, 5, 7)
    return latents.reshape(-1, channels * patch_t * patch_h * patch_w).contiguous()


def unpatchify_video_tokens(
    tokens: torch.Tensor,
    num_frames: int,
    height: int,
    width: int,
    channels: int = 24,
    patch_size: tuple[int, int, int] = (1, 2, 2),
) -> torch.Tensor:
    """Unpack ``[B, N, C*pt*ph*pw]`` (or ``[N, D]``) tokens back to ``[B, C, T, H, W]``."""
    patch_t, patch_h, patch_w = patch_size
    if tokens.ndim == 2:
        tokens = tokens.unsqueeze(0)
    batch_size = tokens.shape[0]
    grid_t, grid_h, grid_w = num_frames // patch_t, height // patch_h, width // patch_w
    x = tokens.reshape(
        batch_size, grid_t, grid_h, grid_w, channels, patch_t, patch_h, patch_w
    )
    x = x.permute(0, 4, 1, 5, 2, 6, 3, 7)
    return x.reshape(batch_size, channels, num_frames, height, width).contiguous()


def _spatial_position_grid(dim: int, patch: int, sqrt_area: float) -> torch.Tensor:
    ratio = dim / sqrt_area
    left = (1.0 - ratio) / 2.0
    grid = np.linspace(left, left + ratio, dim // patch, endpoint=False) * _ROPE_SPATIAL_SCALE
    return torch.from_numpy(grid).to(torch.float64)


def _temporal_position_grid(num_latent_frames: int, origin: float) -> torch.Tensor:
    spans = torch.tensor(
        [
            _ROPE_FRAME_RESCALE * _ROPE_FRAMES_PER_LATENT[index % len(_ROPE_FRAMES_PER_LATENT)]
            for index in range(num_latent_frames)
        ],
        dtype=torch.float64,
    )
    return origin + torch.cat([torch.zeros(1, dtype=torch.float64), spans[:-1].cumsum(0)])


def build_packed_sequence(
    text_token_tags: torch.Tensor,
    num_latent_frames: int,
    latent_height: int,
    latent_width: int,
    num_audio_latents: int,
    patch_size: tuple[int, int, int] = (1, 2, 2),
) -> MiniMaxH3PackedSequence:
    """Build ``[text | target audio | target video]`` packed T2V layout."""
    _, patch_h, patch_w = patch_size
    rows_per_frame = (latent_height // patch_h) * (latent_width // patch_w)
    num_text_tokens = text_token_tags.shape[0]
    num_audio_rows = num_audio_latents * MINIMAX_H3_AUDIO_CHANNELS
    num_video_rows = num_latent_frames * rows_per_frame
    sequence_length = num_text_tokens + num_audio_rows + num_video_rows

    audio_start = num_text_tokens
    video_start = audio_start + num_audio_rows

    position_ids = torch.zeros(sequence_length, 3, dtype=torch.float64)
    position_ids[:num_text_tokens, 0] = torch.arange(num_text_tokens, dtype=torch.float64)

    sqrt_area = float(np.sqrt(latent_height * latent_width))
    height_grid = _spatial_position_grid(latent_height, patch_h, sqrt_area)
    width_grid = _spatial_position_grid(latent_width, patch_w, sqrt_area)
    frame_grid = torch.stack(
        [grid.reshape(-1) for grid in torch.meshgrid(height_grid, width_grid, indexing="ij")],
        dim=-1,
    )

    audio_time = float(num_text_tokens) + torch.arange(num_audio_latents, dtype=torch.float64)
    position_ids[audio_start:video_start, 0] = audio_time.repeat(MINIMAX_H3_AUDIO_CHANNELS)
    position_ids[audio_start:video_start, 2] = torch.cat(
        [
            torch.full((num_audio_latents,), float(width_grid[0]), dtype=torch.float64),
            torch.full(
                (num_audio_rows - num_audio_latents,), float(width_grid[-1]), dtype=torch.float64
            ),
        ]
    )

    video_position_ids = torch.empty(num_latent_frames, rows_per_frame, 3, dtype=torch.float64)
    video_position_ids[:, :, 0] = _temporal_position_grid(
        num_latent_frames, float(num_text_tokens)
    )[:, None]
    video_position_ids[:, :, 1:] = frame_grid[None]
    position_ids[video_start:] = video_position_ids.reshape(-1, 3)

    text_indices = torch.arange(num_text_tokens)
    audio_indices = torch.arange(audio_start, video_start)
    video_indices = torch.arange(video_start, sequence_length)

    token_tags = torch.empty(sequence_length, dtype=torch.long)
    token_tags[text_indices] = text_token_tags.to(torch.long)
    token_tags[audio_indices] = MINIMAX_H3_AUDIO_TAG
    token_tags[video_indices] = MINIMAX_H3_VIDEO_TAG

    return MiniMaxH3PackedSequence(
        sequence_length=sequence_length,
        position_ids=position_ids,
        token_tags=token_tags,
        video_indices=video_indices,
        audio_indices=audio_indices,
        text_indices=text_indices,
    )


def build_t2v_inputs(
    video: torch.Tensor,
    audio: torch.Tensor,
    text: torch.Tensor,
    text_tags: torch.Tensor,
    *,
    latent_shape: tuple[int, int, int],
    fps: float,
    video_sigma: torch.Tensor,
    audio_sigma: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Pack text, target video, and silent audio into ``MiniMaxH3DiT.forward`` kwargs."""
    frames, height, width = latent_shape
    layout = build_packed_sequence(
        text_token_tags=text_tags.cpu(),
        num_latent_frames=frames,
        latent_height=height,
        latent_width=width,
        num_audio_latents=audio.shape[1] // 2,
        patch_size=(1, 2, 2),
    )
    origin = text.shape[1]
    layout.position_ids[layout.video_indices, 0] = origin + (
        layout.position_ids[layout.video_indices, 0] - origin
    ) * (24.0 / fps)

    row_timesteps = torch.full(
        (layout.sequence_length,), float(1.0 - video_sigma), dtype=torch.float32
    )
    row_timesteps[layout.audio_indices] = float(1.0 - audio_sigma)
    times, time_indices = torch.unique(row_timesteps, sorted=True, return_inverse=True)

    device = video.device
    return {
        "hidden_states": video,
        "audio_hidden_states": audio,
        "encoder_hidden_states": text,
        "timestep": times.to(device),
        "timestep_indices": time_indices.to(device),
        "token_tags": layout.token_tags.to(device),
        "position_ids": layout.position_ids.to(device),
        "video_indices": layout.video_indices.to(device),
        "audio_indices": layout.audio_indices.to(device),
        "text_indices": layout.text_indices.to(device),
    }


__all__ = [
    "MINIMAX_H3_AUDIO_CHANNELS",
    "MINIMAX_H3_AUDIO_LATENTS_PER_SECOND",
    "MINIMAX_H3_AUDIO_TAG",
    "MINIMAX_H3_PIXEL_MEAN",
    "MINIMAX_H3_PIXEL_STD",
    "MINIMAX_H3_TEXT_ENCODER_LAYER",
    "MINIMAX_H3_TEXT_TAG",
    "MINIMAX_H3_VIDEO_TAG",
    "MiniMaxH3PackedSequence",
    "build_packed_sequence",
    "build_t2v_inputs",
    "patchify_video_latents",
    "unpatchify_video_tokens",
]

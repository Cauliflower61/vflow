"""Multimodal sequence packing and 4-axis RoPE coordinates for MAGI-2.

Token row layout (patch size 1):
    ``[video] [audio] [text] [ref audios] [ref images] [ref videos] [pad]``
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch

from .dit import AUDIO, TEXT, VIDEO

REFERENCE_VIDEO_FPS = 12.5


@dataclass(slots=True)
class Magi2References:
    """Optional reference latents for I2V / R2V conditioning."""

    audios: list[torch.Tensor] = field(default_factory=list)  # [A, 64]
    images: list[torch.Tensor] = field(default_factory=list)  # [C, 1, h, w]
    videos: list[torch.Tensor] = field(default_factory=list)  # [C, t, h, w]
    audio_parents: list[int] = field(default_factory=list)


@dataclass(slots=True)
class Magi2PackedSequence:
    """Packed token sequence ready for ``Magi2Transformer.forward``."""

    static_x: torch.Tensor  # [total, 64]
    text: torch.Tensor  # [text_len + pad, text_dim]
    coords: torch.Tensor  # [total, 10]
    modality: torch.Tensor  # [total]
    grid: tuple[int, int, int]
    num_video_tokens: int
    num_audio_tokens: int
    valid: int
    total: int
    time_channel_dim: int

    def build_inputs(
        self,
        video: torch.Tensor,
        video_t: torch.Tensor,
        audio: torch.Tensor | None = None,
        audio_t: float | torch.Tensor = 0.0,
    ) -> dict[str, torch.Tensor | int]:
        """Assemble model kwargs for noisy ``video [C, T, H, W]`` and ``audio [A, 64]``."""
        device = self.static_x.device
        x = self.static_x.clone()
        x[: self.num_video_tokens, : video.shape[0]] = patchify_video_latents(video).float()

        raw_t = torch.zeros(self.total, device=device, dtype=torch.float32)
        video_t_1d = video_t.float().to(device).reshape(-1)
        if video_t_1d.numel() == 1:
            raw_t[: self.num_video_tokens] = video_t_1d.expand(self.num_video_tokens)
        else:
            raw_t[: self.num_video_tokens] = video_t_1d.repeat_interleave(
                self.num_video_tokens // video_t_1d.numel()
            )

        if self.num_audio_tokens > 0 and audio is not None:
            end_a = self.num_video_tokens + self.num_audio_tokens
            x[self.num_video_tokens : end_a, : audio.shape[1]] = audio.float()
            raw_t[self.num_video_tokens : end_a] = (
                audio_t.float().to(device)
                if isinstance(audio_t, torch.Tensor)
                else float(audio_t)
            )

        time_features = sinusoidal_embedding_1d(self.time_channel_dim, raw_t)
        if self.valid < self.total:
            pad_zeros = torch.zeros(
                self.total - self.valid,
                self.time_channel_dim,
                device=device,
                dtype=time_features.dtype,
            )
            time_features = torch.cat([time_features[: self.valid], pad_zeros], dim=0)

        return {
            "x": x,
            "text": self.text,
            "coords": self.coords,
            "modality": self.modality,
            "time_features": time_features,
            "valid": self.valid,
        }

    def split_outputs(
        self, out: torch.Tensor, video_channels: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Unpack ``[total, 64]`` velocity output into ``(video [C, T, H, W], audio [A, 64])``."""
        video_v = unpatchify_video_latents(
            out[: self.num_video_tokens, :video_channels], self.grid
        )
        audio_v = out[self.num_video_tokens : self.num_video_tokens + self.num_audio_tokens]
        return video_v, audio_v


def patchify_video_latents(latent: torch.Tensor) -> torch.Tensor:
    """``[C, T, H, W] -> [T * H * W, C]``."""
    return latent.flatten(1).transpose(0, 1)


def unpatchify_video_latents(
    rows: torch.Tensor, grid: tuple[int, int, int]
) -> torch.Tensor:
    """``[T * H * W, C] -> [C, T, H, W]``."""
    num_t, height, width = grid
    return rows.reshape(num_t, height, width, -1).permute(3, 0, 1, 2)


def sinusoidal_embedding_1d(dim: int, position: torch.Tensor) -> torch.Tensor:
    position = position.float() * 1000.0
    half = dim // 2
    freqs = torch.exp(
        -math.log(10000.0)
        * torch.arange(half, dtype=torch.float32, device=position.device)
        / half
    )
    args = position[:, None] * freqs[None]
    return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)


def _make_coords(
    shape: tuple[int, int, int],
    group: int,
    *,
    device: torch.device,
    ref_shape: tuple[int, int, int] | None = None,
    time_positions: torch.Tensor | None = None,
    is_text: bool = False,
    zero_thw: bool | None = None,
) -> torch.Tensor:
    """Build 4-axis multimodal coords ``[T*H*W, 10]``: ``(text_pos, t, h, w, T, H, W, ref_*)``."""
    num_t, height, width = shape
    count = num_t * height * width
    clear_thw = is_text if zero_thw is None else zero_thw
    if clear_thw:
        thw = torch.zeros(count, 3, device=device, dtype=torch.float32)
    else:
        t_axis = (
            torch.arange(num_t, device=device, dtype=torch.float32)
            if time_positions is None
            else time_positions.float()
        )
        grid = torch.meshgrid(
            t_axis,
            torch.arange(height, device=device, dtype=torch.float32),
            torch.arange(width, device=device, dtype=torch.float32),
            indexing="ij",
        )
        thw = torch.stack(grid, dim=-1).reshape(-1, 3)

    text_pos = (
        torch.arange(group, group + count, device=device, dtype=torch.float32)
        if is_text
        else torch.full((count,), float(group), device=device, dtype=torch.float32)
    )
    meta = torch.tensor(
        [num_t, height, width, *(ref_shape or shape)], device=device, dtype=torch.float32
    ).expand(count, -1)
    return torch.cat([text_pos[:, None], thw, meta], dim=-1)


class _SharedClock:
    """Shared time-axis coordinate generator for video and audio tokens."""

    def __init__(
        self,
        *,
        stride: int,
        audio_latent_fps: float,
        time_pos_fps: float,
        device: torch.device,
    ) -> None:
        self.stride = stride
        self.audio_latent_fps = audio_latent_fps
        self.time_pos_fps = time_pos_fps
        self.device = device

    def video_seconds(self, latent_t: int, fps: float) -> float:
        return (1.0 + (latent_t - 1) * self.stride) / fps if latent_t > 0 else 0.0

    def audio_seconds(self, num_audio: int) -> float:
        return num_audio / self.audio_latent_fps if num_audio > 0 else 0.0

    def video_positions(
        self,
        latent_t: int,
        fps: float,
        *,
        start: float = 0.0,
        seconds: float | None = None,
    ) -> torch.Tensor:
        total_seconds = self.video_seconds(latent_t, fps) if seconds is None else seconds
        zero = torch.zeros(1, device=self.device, dtype=torch.float32)
        if latent_t == 1:
            return start + zero
        chunk = (total_seconds - 1.0 / fps) / (latent_t - 1)
        idx = torch.arange(latent_t - 1, device=self.device, dtype=torch.float32)
        return start + torch.cat([zero, 1.0 / fps + chunk * (idx + 0.5)]) * self.time_pos_fps

    def audio_positions(
        self,
        num_audio: int,
        *,
        start: float = 0.0,
        seconds: float | None = None,
    ) -> torch.Tensor:
        idx = torch.arange(num_audio, device=self.device, dtype=torch.float32)
        step = 1.0 / self.audio_latent_fps if seconds is None else seconds / num_audio
        return start + (idx + 0.5) * step * self.time_pos_fps


def build_packed_sequence(
    *,
    grid: tuple[int, int, int],
    fps: float,
    audio_len: int,
    text: torch.Tensor,
    device: torch.device,
    stride: int = 4,
    audio_latent_fps: float = 44100.0 / 1024.0,
    time_pos_fps: float = 5.0,
    time_channel_dim: int = 64,
    pad_multiple: int = 1,
    refs: Magi2References | None = None,
) -> Magi2PackedSequence:
    """Build a MAGI-2 packed token sequence with 4-axis multimodal RoPE coordinates."""
    refs = refs or Magi2References()
    num_t, height, width = grid
    num_video, text_len = math.prod(grid), text.shape[0]

    chunks: list[tuple[int, torch.Tensor]] = [(AUDIO, a) for a in refs.audios]
    chunks += [(VIDEO, patchify_video_latents(img)) for img in refs.images]
    chunks += [(VIDEO, patchify_video_latents(vid)) for vid in refs.videos]

    sizes = [num_video, audio_len, text_len] + [rows.shape[0] for _, rows in chunks]
    valid = sum(sizes)
    multiple = max(1, pad_multiple)
    total = math.ceil(valid / multiple) * multiple
    pad = total - valid

    modality = torch.repeat_interleave(
        torch.tensor(
            [VIDEO, AUDIO, TEXT] + [m for m, _ in chunks] + [TEXT],
            device=device,
            dtype=torch.int64,
        ),
        torch.tensor(sizes + [pad], device=device, dtype=torch.int64),
    )

    clock = _SharedClock(
        stride=stride,
        audio_latent_fps=audio_latent_fps,
        time_pos_fps=time_pos_fps,
        device=device,
    )
    seconds = max(clock.video_seconds(num_t, fps), clock.audio_seconds(audio_len))
    coord_parts: list[torch.Tensor] = [
        _make_coords(
            (num_t, height, width),
            0,
            device=device,
            time_positions=clock.video_positions(num_t, fps, seconds=seconds),
        )
    ]
    cursor = 1
    if audio_len > 0:
        coord_parts.append(
            _make_coords(
                (audio_len, 1, 1),
                cursor,
                device=device,
                time_positions=clock.audio_positions(audio_len, seconds=seconds),
            )
        )
        cursor += 1
    if text_len > 0:
        coord_parts.append(
            _make_coords(
                (text_len, 1, 1), cursor, device=device, ref_shape=(1, 1, 1), is_text=True
            )
        )
        cursor += text_len + 1

    paired = {p: k for k, p in enumerate(refs.audio_parents) if p != -1}
    slots: list[tuple[tuple[str, int], float]] = [
        (("audio", k), clock.audio_seconds(audio.shape[0]))
        for k, (audio, parent) in enumerate(zip(refs.audios, refs.audio_parents, strict=True))
        if parent == -1
    ]
    slots += [(("image", k), 0.0) for k in range(len(refs.images))]
    for k, video in enumerate(refs.videos):
        span = clock.video_seconds(video.shape[1], REFERENCE_VIDEO_FPS)
        if k in paired:
            span = max(span, clock.audio_seconds(refs.audios[paired[k]].shape[0]))
        slots.append((("video", k), span))

    where: dict[tuple[str, int], tuple[int, float]] = {}
    start_pos = (seconds + 1.0) * time_pos_fps
    for key, span in slots:
        where[key] = (cursor, start_pos)
        cursor += 1
        start_pos += (span + 1.0) * time_pos_fps

    for k, (audio, parent) in enumerate(zip(refs.audios, refs.audio_parents, strict=True)):
        group, t0 = where[("audio", k) if parent == -1 else ("video", parent)]
        num_a = audio.shape[0]
        coord_parts.append(
            _make_coords(
                (num_a, 1, 1),
                group,
                device=device,
                time_positions=clock.audio_positions(num_a, start=t0),
            )
        )
    for k, image in enumerate(refs.images):
        group, t0 = where[("image", k)]
        img_h, img_w = image.shape[-2:]
        coord_parts.append(
            _make_coords(
                (1, img_h, img_w),
                group,
                device=device,
                time_positions=torch.tensor([t0], device=device, dtype=torch.float32),
            )
        )
    for k, video in enumerate(refs.videos):
        group, t0 = where[("video", k)]
        vid_t, vid_h, vid_w = video.shape[1:]
        coord_parts.append(
            _make_coords(
                (vid_t, vid_h, vid_w),
                group,
                device=device,
                time_positions=clock.video_positions(vid_t, REFERENCE_VIDEO_FPS, start=t0),
            )
        )
    if pad > 0:
        coord_parts.append(_make_coords((pad, 1, 1), 0, device=device, zero_thw=True))

    static_x = torch.zeros(total, 64, device=device, dtype=torch.float32)
    offset = num_video + audio_len + text_len
    for _, rows in chunks:
        static_x[offset : offset + rows.shape[0], : rows.shape[1]] = rows.float()
        offset += rows.shape[0]

    padded_text = (
        torch.cat([text.to(device), text.new_zeros(pad, text.shape[1], device=device)], dim=0)
        if pad > 0
        else text.to(device)
    )
    return Magi2PackedSequence(
        static_x=static_x,
        text=padded_text,
        coords=torch.cat(coord_parts, dim=0),
        modality=modality,
        grid=grid,
        num_video_tokens=num_video,
        num_audio_tokens=audio_len,
        valid=valid,
        total=total,
        time_channel_dim=time_channel_dim,
    )


__all__ = [
    "Magi2PackedSequence",
    "Magi2References",
    "REFERENCE_VIDEO_FPS",
    "build_packed_sequence",
    "patchify_video_latents",
    "sinusoidal_embedding_1d",
    "unpatchify_video_latents",
]

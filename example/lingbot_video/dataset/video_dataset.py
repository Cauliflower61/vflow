"""Online raw video + prompt dataset for LingBot-Video SFT / GRPO training."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from example.lingbot_video.config import LingBotDatasetConfig

_PARQUET_COLUMNS = (
    "video_path",
    "prompt",
    "text",
    "caption",
    "src_fps",
    "caption_start",
    "caption_end",
)


class ShortVideoError(ValueError):
    """Raised when a video clip cannot supply the requested training window."""


def _load_manifest(path: Path) -> list[dict[str, Any]]:
    if path.is_dir() or path.suffix == ".parquet":
        from pyarrow import parquet

        files = sorted(path.rglob("*.parquet")) if path.is_dir() else [path]
        if not files:
            raise FileNotFoundError(f"No parquet files found under {path}")
        schema_names = set(parquet.read_schema(files[0]).names)
        cols = [c for c in _PARQUET_COLUMNS if c in schema_names]
        return parquet.read_table(files, columns=cols or None).to_pylist()
    if path.suffix == ".jsonl":
        return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return json.loads(path.read_text())


class LingBotVideoDataset(Dataset):
    """Decodes raw video clips and prompts for online VAE + Qwen3-VL encoding.

    Each manifest row must provide ``video_path`` and ``prompt`` (or ``text`` / ``caption``),
    with optional ``caption_start``, ``caption_end``, and ``src_fps`` clip bounds.
    Returns ``{"video": uint8[3, T, H, W], "prompt": str}``.
    """

    def __init__(self, config: LingBotDatasetConfig) -> None:
        self.config = config
        if not config.path:
            raise ValueError("dataset.path is required for LingBotVideoDataset")
        self.path = Path(config.path).resolve()
        self.rows = _load_manifest(self.path)
        if not self.rows:
            raise ValueError(f"Empty dataset manifest: {self.path}")
        self.root = self.path if self.path.is_dir() else self.path.parent

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        last_err: Exception | None = None
        for attempt in range(min(self.config.max_skip_attempts, len(self))):
            try:
                return self._read_sample((index + attempt) % len(self))
            except (ShortVideoError, RuntimeError, OSError, ValueError, IndexError) as exc:
                last_err = exc
                continue
        raise ShortVideoError(
            f"No sufficiently long/valid clip starting at sample {index}: {last_err}"
        )

    def _read_sample(self, index: int) -> dict[str, Any]:
        from decord import VideoReader, cpu

        row, config = self.rows[index], self.config
        video_path = Path(row["video_path"])
        if not video_path.is_absolute():
            video_path = self.root / video_path

        reader = VideoReader(str(video_path), num_threads=2, ctx=cpu(0))
        source_fps = float(reader.get_avg_fps())
        if source_fps <= 0:
            raise ShortVideoError(f"Invalid fps ({source_fps}) for {video_path}")

        caption_fps = float(row.get("src_fps") or source_fps)
        start_time = float(row.get("caption_start") or 0.0) / caption_fps
        end_time = len(reader) / source_fps
        if row.get("caption_end") is not None:
            end_time = min(end_time, float(row["caption_end"]) / caption_fps)

        frame_times = start_time + np.arange(config.num_frames, dtype=np.float64) / config.fps
        indices = np.rint(frame_times * source_fps).astype(np.int64)
        if indices[-1] >= len(reader) or indices[-1] / source_fps >= end_time:
            raise ShortVideoError(
                f"{video_path} is too short for {config.num_frames} frames at {config.fps} fps."
            )

        # Decode [T, H, W, 3] uint8 -> [T, 3, H, W] -> aspect-preserving resize + center crop.
        frames = torch.from_numpy(reader.get_batch(indices.tolist()).asnumpy())
        frames = frames.permute(0, 3, 1, 2).float()
        src_h, src_w = frames.shape[-2:]
        scale = max(config.height / src_h, config.width / src_w)
        resized = (round(src_h * scale), round(src_w * scale))
        frames = F.interpolate(
            frames, size=resized, mode="bilinear", align_corners=False, antialias=True
        )
        top = (resized[0] - config.height) // 2
        left = (resized[1] - config.width) // 2
        frames = frames[..., top : top + config.height, left : left + config.width]
        frames_u8 = frames.clamp_(0.0, 255.0).round_().to(torch.uint8)

        prompt = row.get("prompt")
        if prompt is None:
            prompt = row.get("text", row.get("caption", ""))

        return {
            "video": frames_u8.permute(1, 0, 2, 3).contiguous(),
            "prompt": str(prompt),
        }


__all__ = ["LingBotVideoDataset", "ShortVideoError"]

"""Pre-extracted video latent + prompt dataset for MiniMax-H3 SFT training."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset

from example.minimax_h3.config import H3DatasetConfig


def _scan_latent_files(root: Path) -> list[Path]:
    """Discover numeric ``*.pt`` files in flat or nested shard directories."""
    paths = [
        Path(dirpath, name)
        for dirpath, _, filenames in os.walk(root)
        for name in filenames
        if name.endswith(".pt") and name[:-3].isdecimal()
    ]
    paths.sort(key=lambda path: (int(path.stem), str(path)))
    return paths


class LatentDataset(Dataset):
    """Loads pre-extracted MiniMax-H3 ``*.pt`` latent caches for fast SFT without Video VAE.

    Each ``.pt`` file must contain ``video_latents`` (or ``latents``) and ``text`` (or ``prompt``).
    Returns ``{"latents": Tensor[C, T, H, W], "prompt": str}``.
    """

    def __init__(self, config: H3DatasetConfig) -> None:
        self.config = config
        if not config.path:
            raise ValueError("dataset.path is required for LatentDataset")
        self.path = Path(config.path).resolve()
        if not self.path.is_dir():
            raise FileNotFoundError(f"Latent dataset directory not found: {self.path}")
        self.paths = _scan_latent_files(self.path)
        if not self.paths:
            raise FileNotFoundError(f"No numeric *.pt files found under {self.path}")

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> dict[str, Any]:
        sample = torch.load(self.paths[index], map_location="cpu", weights_only=True)
        latents = sample["video_latents"] if "video_latents" in sample else sample["latents"]
        prompt = str(sample.get("text") or sample.get("prompt") or "")
        out: dict[str, Any] = {"latents": latents, "prompt": prompt}
        if "prompt_embeds" in sample and "text_token_tags" in sample:
            out["prompt_embeds"] = sample["prompt_embeds"]
            out["text_token_tags"] = sample["text_token_tags"]
        return out


__all__ = ["LatentDataset"]

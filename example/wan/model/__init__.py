import json
from pathlib import Path

from .dit import WanDiT
from .vae import WanVAE, WanVAEConfig


def build_wan_dit(model_dir: Path) -> WanDiT:
    params = json.loads((model_dir / "config.json").read_text())
    return WanDiT(
        dim=params["dim"],
        in_dim=params["in_dim"],
        ffn_dim=params["ffn_dim"],
        out_dim=params["out_dim"],
        text_dim=params.get("text_dim", 4096),
        freq_dim=params["freq_dim"],
        eps=params["eps"],
        patch_size=tuple(params.get("patch_size", (1, 2, 2))),
        num_heads=params["num_heads"],
        num_layers=params["num_layers"],
        has_image_input=params.get("model_type") == "i2v",
        has_image_pos_emb=False,
    )


__all__ = [
    "WanDiT",
    "WanVAE",
    "WanVAEConfig",
    "build_wan_dit",
]

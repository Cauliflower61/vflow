"""Load trainers on demand so python -m executes each entry point only once."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .grpo import WanGRPOTrainer
    from .nft import WanNFTTrainer
    from .sft import WanSFTTrainer

__all__ = ["WanGRPOTrainer", "WanNFTTrainer", "WanSFTTrainer"]


def __getattr__(name: str):
    if name == "WanNFTTrainer":
        from .nft import WanNFTTrainer

        return WanNFTTrainer
    if name == "WanGRPOTrainer":
        from .grpo import WanGRPOTrainer

        return WanGRPOTrainer
    if name == "WanSFTTrainer":
        from .sft import WanSFTTrainer

        return WanSFTTrainer
    raise AttributeError(name)

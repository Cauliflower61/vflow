from __future__ import annotations

from collections.abc import Sequence

import torch.nn as nn
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
    checkpoint_wrapper,
)

from core.config import ActivationCheckpointConfig


def _names(module_names: str | Sequence[str]) -> tuple[str, ...]:
    return (module_names,) if isinstance(module_names, str) else tuple(module_names)


class ActivationCheckpointer:
    """Wrap configured submodules or ModuleList children with activation checkpointing."""

    def __init__(self, config: ActivationCheckpointConfig) -> None:
        self.config = config

    def apply(self, model: nn.Module) -> nn.Module:
        if not self.config.enabled:
            return model
        target = model.get_base_model() if hasattr(model, "get_base_model") else model
        for name in _names(self.config.module_names):
            module = target.get_submodule(name)
            if isinstance(module, nn.ModuleList):
                for index, child in enumerate(module):
                    module[index] = checkpoint_wrapper(
                        child,
                        preserve_rng_state=self.config.preserve_rng_state,
                    )
            else:
                target.set_submodule(
                    name,
                    checkpoint_wrapper(
                        module,
                        preserve_rng_state=self.config.preserve_rng_state,
                    ),
                )
        return model


__all__ = ["ActivationCheckpointer"]

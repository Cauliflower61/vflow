from __future__ import annotations

from collections.abc import Sequence

import torch.nn as nn

from core.config import CompilationConfig


def _names(module_names: str | Sequence[str]) -> tuple[str, ...]:
    return (module_names,) if isinstance(module_names, str) else tuple(module_names)


class ModuleCompiler:
    """Block/submodule-level ``torch.compile`` applier (runs after FSDP2 ``fully_shard``)."""

    def __init__(self, config: CompilationConfig) -> None:
        self.config = config

    def apply(self, model: nn.Module) -> nn.Module:
        if not self.config.enabled:
            return model
        for name in _names(self.config.module_names):
            module = model.get_submodule(name)
            children = module if isinstance(module, nn.ModuleList) else [module]
            for child in children:
                child.compile(
                    backend=self.config.backend,
                    fullgraph=self.config.fullgraph,
                )
        return model


__all__ = ["ModuleCompiler"]

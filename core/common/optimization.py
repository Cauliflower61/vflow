from __future__ import annotations

import math
import re
from collections.abc import Iterable
from typing import Any

import torch
from torch import nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LambdaLR, LRScheduler

from core.config import LRSchedulerConfig, OptimizerConfig

from .ema import _clean_name


class OptimizerManager:
    """Build optimizers with declarative norm/bias weight-decay rules and regex LR scaling."""

    def __init__(self, config: OptimizerConfig) -> None:
        self.config = config
        self._compiled_scales = [
            (re.compile(pattern), float(scale)) for pattern, scale in config.lr_scales
        ]

    def build(
        self,
        model_or_params: nn.Module | Iterable[Any],
    ) -> torch.optim.Optimizer:
        parameters = (
            self.build_param_groups(model_or_params)
            if isinstance(model_or_params, nn.Module)
            else model_or_params
        )
        if self.config.type == "adamw":
            return torch.optim.AdamW(
                parameters,
                lr=self.config.lr,
                betas=self.config.betas,
                eps=self.config.eps,
                weight_decay=self.config.weight_decay,
            )
        raise ValueError(f"unsupported optimizer type: {self.config.type}")

    def build_param_groups(self, model: nn.Module) -> list[dict[str, Any]]:
        buckets: dict[tuple[float, float], list[nn.Parameter]] = {}
        norm_module_prefixes = self._collect_norm_prefixes(model)

        for raw_name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            clean = _clean_name(raw_name).removeprefix("base_model.model.")
            lr_scale = self._match_lr_scale(clean)
            use_no_decay = self.config.no_decay_norm_and_bias and self._is_no_decay_param(
                clean, param, norm_module_prefixes
            )
            wd = 0.0 if use_no_decay else self.config.weight_decay
            key = (lr_scale, wd)
            buckets.setdefault(key, []).append(param)

        # Keep base LR (scale == 1.0) groups first so param_groups[0]["lr"] reports base LR.
        ordered_keys = sorted(
            buckets.keys(),
            key=lambda item: (0 if item[0] == 1.0 else 1, item[0], -item[1]),
        )
        return [
            {
                "params": buckets[key],
                "lr": self.config.lr * key[0],
                "weight_decay": key[1],
            }
            for key in ordered_keys
        ]

    def _match_lr_scale(self, clean_name: str) -> float:
        for regex, scale in self._compiled_scales:
            if regex.search(clean_name):
                return scale
        return 1.0

    @staticmethod
    def _collect_norm_prefixes(model: nn.Module) -> set[str]:
        norm_types = (
            nn.LayerNorm,
            nn.RMSNorm,
            nn.GroupNorm,
            nn.BatchNorm1d,
            nn.BatchNorm2d,
            nn.BatchNorm3d,
        )
        prefixes: set[str] = set()
        for raw_name, module in model.named_modules():
            clean = _clean_name(raw_name).removeprefix("base_model.model.")
            if isinstance(module, norm_types) or "rmsnorm" in type(module).__name__.lower():
                prefixes.add(clean)
        return prefixes

    @staticmethod
    def _is_no_decay_param(
        clean_name: str,
        param: nn.Parameter,
        norm_prefixes: set[str],
    ) -> bool:
        if param.ndim < 2 or clean_name.endswith(".bias") or clean_name == "bias":
            return True
        parent = clean_name.rsplit(".", 1)[0] if "." in clean_name else ""
        if parent in norm_prefixes:
            return True
        lowered = clean_name.lower()
        return ".norm" in lowered or lowered.startswith("norm")


class LRSchedulerManager:
    """Build warmup-stable-decay schedules measured in optimizer update steps."""

    def __init__(self, config: LRSchedulerConfig) -> None:
        self.config = config

    def build(self, optimizer: Optimizer, *, total_steps: int) -> LRScheduler:
        config = self.config
        if config.warmup_steps + config.decay_steps > total_steps:
            raise ValueError("warmup_steps + decay_steps must not exceed total_steps")
        if not 0.0 <= config.min_lr_ratio <= 1.0:
            raise ValueError("min_lr_ratio must be between 0 and 1")

        decay_start = total_steps - config.decay_steps

        def lr_lambda(step: int) -> float:
            if step < config.warmup_steps:
                return step / config.warmup_steps
            if config.decay_steps == 0 or step < decay_start:
                return 1.0

            progress = min(1.0, (step - decay_start) / config.decay_steps)
            if config.decay_type == "linear":
                factor = 1.0 - progress
            elif config.decay_type == "cosine":
                factor = 0.5 * (1.0 + math.cos(math.pi * progress))
            else:
                raise ValueError(f"unsupported decay type: {config.decay_type}")
            return config.min_lr_ratio + (1.0 - config.min_lr_ratio) * factor

        return LambdaLR(optimizer, lr_lambda=lr_lambda)


__all__ = ["LRSchedulerManager", "OptimizerManager"]

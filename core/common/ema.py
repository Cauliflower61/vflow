from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Literal

import torch
import torch.nn as nn
from torch.distributed.tensor import DTensor

from core.config import EMAConfig


def _clean_name(name: str) -> str:
    return name.replace("_checkpoint_wrapped_module.", "").replace("_orig_mod.", "")


def _local(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.to_local() if isinstance(tensor, DTensor) else tensor


class EMA:
    """Exponential moving average over trainable parameters with warmup and optional CPU offload."""

    def __init__(
        self,
        model: nn.Module,
        decay: float = 0.9999,
        *,
        config: EMAConfig | None = None,
        warmup: Literal["none", "power", "linear_rational"] = "none",
        power_gamma: float = 7.0,
        cpu_offload: bool = False,
    ) -> None:
        if config is not None:
            decay = config.decay
            warmup = config.warmup
            power_gamma = config.power_gamma
            cpu_offload = config.cpu_offload

        if not 0.0 <= decay < 1.0:
            raise ValueError("EMA decay must be in [0, 1)")

        self.decay = decay
        self.warmup = warmup
        self.power_gamma = power_gamma
        self.cpu_offload = cpu_offload
        self.num_updates = 0

        self.ema_params: dict[str, torch.Tensor] = {}
        self._dtensor_specs: dict[str, tuple[object, object, torch.device]] = {}
        for name, parameter in model.named_parameters():
            if not parameter.requires_grad:
                continue
            detached = parameter.detach()
            if cpu_offload:
                if isinstance(detached, DTensor):
                    self._dtensor_specs[name] = (
                        detached.device_mesh,
                        detached.placements,
                        detached.to_local().device,
                    )
                    self.ema_params[name] = detached.to_local().to(device="cpu").clone()
                else:
                    self._dtensor_specs[name] = (None, None, detached.device)
                    self.ema_params[name] = detached.to(device="cpu").clone()
            else:
                self.ema_params[name] = detached.clone()

        self.temp_params: dict[str, torch.Tensor] | None = None

    def effective_decay(self, step: int | None = None) -> float:
        current_step = self.num_updates if step is None else step
        if self.warmup == "none" or current_step <= 0:
            return self.decay
        if self.warmup == "power":
            beta = ((current_step - 1) / current_step) ** (self.power_gamma + 1.0)
            return min(self.decay, beta)
        if self.warmup == "linear_rational":
            return min(self.decay, (1.0 + current_step) / (10.0 + current_step))
        raise ValueError(f"unsupported EMA warmup mode: {self.warmup}")

    @torch.no_grad()
    def copy_from(self, model: nn.Module) -> None:
        for name, parameter in model.named_parameters():
            if name not in self.ema_params:
                continue
            target = self.ema_params[name]
            source = _local(parameter.detach()) if self.cpu_offload else parameter.detach()
            target.copy_(source.to(device=target.device, dtype=target.dtype))

    @torch.no_grad()
    def step(self, model: nn.Module, *, step: int | None = None) -> float:
        self.num_updates = (self.num_updates + 1) if step is None else step
        decay = self.effective_decay(self.num_updates)
        weight = 1.0 - decay
        for name, parameter in model.named_parameters():
            if name not in self.ema_params:
                continue
            shadow = self.ema_params[name]
            if self.cpu_offload:
                src = _local(parameter.detach()).to(device="cpu", dtype=shadow.dtype)
                shadow.lerp_(src, weight=weight)
            else:
                shadow.lerp_(parameter.detach(), weight=weight)
        return decay

    update = step

    def state_dict(self) -> dict[str, torch.Tensor]:
        if not self.cpu_offload:
            return {
                _clean_name(name): parameter.detach()
                for name, parameter in self.ema_params.items()
            }
        output: dict[str, torch.Tensor] = {}
        for name, shadow in self.ema_params.items():
            mesh, placements, orig_device = self._dtensor_specs[name]
            clean = _clean_name(name)
            if mesh is not None:
                output[clean] = DTensor.from_local(
                    shadow.to(device=orig_device),
                    device_mesh=mesh,
                    placements=placements,
                    run_check=False,
                )
            else:
                output[clean] = shadow.detach()
        return output

    @torch.no_grad()
    def load_state_dict(self, state_dict: dict[str, torch.Tensor]) -> None:
        for name, shadow in self.ema_params.items():
            clean_name = _clean_name(name)
            if clean_name not in state_dict:
                continue
            incoming = state_dict[clean_name]
            if self.cpu_offload:
                shadow.copy_(_local(incoming).to(device="cpu", dtype=shadow.dtype))
            else:
                shadow.copy_(incoming)

    @torch.no_grad()
    def store(self, model: nn.Module) -> None:
        self.temp_params = {}
        for name, parameter in model.named_parameters():
            if name not in self.ema_params:
                continue
            if self.cpu_offload:
                self.temp_params[name] = _local(parameter.detach()).to(device="cpu").clone()
            else:
                self.temp_params[name] = parameter.detach().clone()

    @torch.no_grad()
    def restore(self, model: nn.Module) -> None:
        if self.temp_params is None:
            return
        for name, parameter in model.named_parameters():
            if name not in self.temp_params:
                continue
            saved = self.temp_params[name]
            if self.cpu_offload:
                dst = _local(parameter)
                if dst.shape == saved.shape:
                    dst.copy_(saved.to(device=dst.device, dtype=dst.dtype))
            elif (
                isinstance(parameter, DTensor) == isinstance(saved, DTensor)
                and parameter.shape == saved.shape
            ):
                parameter.copy_(saved)
        self.temp_params = None

    @torch.no_grad()
    def copy_to(self, model: nn.Module) -> None:
        for name, parameter in model.named_parameters():
            if name not in self.ema_params:
                continue
            shadow = self.ema_params[name]
            if self.cpu_offload:
                dst = _local(parameter)
                dst.copy_(shadow.to(device=dst.device, dtype=dst.dtype))
            else:
                parameter.copy_(shadow)

    @contextmanager
    def average_parameters(self, model: nn.Module) -> Iterator[None]:
        """Temporarily swap EMA shadow parameters into ``model`` and restore on exit."""
        self.store(model)
        self.copy_to(model)
        try:
            yield
        finally:
            self.restore(model)


__all__ = ["EMA"]

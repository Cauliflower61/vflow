from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.fsdp import CPUOffloadPolicy, FSDPModule, MixedPrecisionPolicy, fully_shard

from core.config import FSDPConfig


def _names(module_names: str | Sequence[str]) -> tuple[str, ...]:
    return (module_names,) if isinstance(module_names, str) else tuple(module_names)


class FSDP:
    """Bottom-up FSDP2 sharding supporting heterogeneous expert/dense DeviceMeshes."""

    def __init__(
        self,
        mesh: DeviceMesh | None,
        *,
        expert_mesh: DeviceMesh | None = None,
    ) -> None:
        self.mesh = mesh
        self.expert_mesh = expert_mesh

    def apply(self, model: nn.Module, config: FSDPConfig) -> nn.Module:
        if not config.enabled or self.mesh is None:
            return model

        # When routed experts are sharded purely on ep_mesh (expert_mesh is None),
        # exclude their parameters so outer dense FSDP2 blocks do not claim them.
        ignored_params: set[nn.Parameter] = set()
        if config.expert_module_names:
            if self.expert_mesh is not None:
                expert_options = self._build_options(
                    self.expert_mesh,
                    config,
                    param_dtype=config.param_dtype,
                )
                for name in _names(config.expert_module_names):
                    self._shard_target(model.get_submodule(name), expert_options)
            else:
                for name in _names(config.expert_module_names):
                    ignored_params.update(model.get_submodule(name).parameters())

        options = self._build_options(
            self.mesh,
            config,
            param_dtype=config.param_dtype,
            ignored_params=ignored_params or None,
        )
        fp32_options = self._build_options(
            self.mesh,
            config,
            param_dtype="float32",
            cast_forward_inputs=True,
            ignored_params=ignored_params or None,
        )

        # 2. Precision-sensitive FP32 submodules claim their own FP32 MixedPrecisionPolicy.
        for name in _names(config.keep_in_fp32_modules):
            self._shard_target(model.get_submodule(name), fp32_options)

        # 3. Outer transformer blocks and root module shard remaining dense parameters.
        for name in _names(config.module_names):
            self._shard_target(model.get_submodule(name), options)

        fully_shard(model, **options)
        return model

    @staticmethod
    def _shard_target(module: nn.Module, options: dict[str, object]) -> None:
        children = module if isinstance(module, nn.ModuleList) else [module]
        for child in children:
            fully_shard(child, **options)

    @staticmethod
    def _build_options(
        mesh: DeviceMesh,
        config: FSDPConfig,
        *,
        param_dtype: str | None,
        cast_forward_inputs: bool | None = None,
        ignored_params: set[nn.Parameter] | None = None,
    ) -> dict[str, object]:
        options: dict[str, object] = {
            "mesh": mesh,
            "mp_policy": MixedPrecisionPolicy(
                param_dtype=getattr(torch, param_dtype) if param_dtype else None,
                reduce_dtype=getattr(torch, config.reduce_dtype),
                cast_forward_inputs=(
                    config.cast_forward_inputs
                    if cast_forward_inputs is None
                    else cast_forward_inputs
                ),
            ),
            "reshard_after_forward": config.reshard_after_forward,
        }
        if config.cpu_offload:
            options["offload_policy"] = CPUOffloadPolicy()
        if ignored_params:
            options["ignored_params"] = ignored_params
        return options


def reset_fsdp_forward_state(model: nn.Module) -> None:
    """Clear stale FSDP2 post-forward prefetch queues left by ``no_grad`` validation passes.

    PyTorch FSDP2 appends to ``comm_ctx.post_forward_order`` and ``_post_forward_indices`` on
    every forward pass—even under ``torch.no_grad()``—and only clears them on ``is_last_backward``.
    Without resetting after ``no_grad`` evaluation, the next ``grad_accum`` step prefetches stale
    validation indices on ``all_gather_stream`` and races with forward unshard buffers.
    """
    for module in model.modules():
        if not isinstance(module, FSDPModule):
            continue
        module.reshard()
        get_state = getattr(module, "_get_fsdp_state", None)
        if get_state is None:
            continue
        state = get_state()
        if hasattr(state, "_comm_ctx") and hasattr(state._comm_ctx, "post_forward_order"):
            state._comm_ctx.post_forward_order.clear()
        if hasattr(state, "_modules_to_run_forward"):
            state._modules_to_run_forward.clear()
        param_group = getattr(state, "_fsdp_param_group", None)
        if param_group is not None:
            param_group.finalize_backward()


__all__ = ["FSDP", "reset_fsdp_forward_state"]

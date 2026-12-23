from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable

import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import DTensor, Replicate


def _shard_dims(tensor: DTensor) -> tuple[int, ...]:
    """Return mesh dims where placement is sharded (including FSDP2+TP _StridedShard)."""
    return tuple(
        idx for idx, placement in enumerate(tensor.placements) if not placement.is_replicate()
    )


class GradNormClipper:
    """L2 gradient norm clipper supporting mixed DTensor meshes (PP + Dense FSDP + MoE EP)."""

    def __init__(
        self,
        max_norm: float | None = 1.0,
        *,
        eps: float = 1e-6,
        pp_mesh: DeviceMesh | None = None,
    ) -> None:
        self.max_norm = max_norm
        self.eps = eps
        self.pp_mesh = pp_mesh

    @torch.no_grad()
    def clip(
        self,
        model_or_params: nn.Module | Iterable[nn.Parameter],
        max_norm: float | None = ...,
    ) -> torch.Tensor | None:
        effective_max_norm = self.max_norm if max_norm is ... else max_norm
        if effective_max_norm is None:
            return None

        params = (
            model_or_params.parameters()
            if isinstance(model_or_params, nn.Module)
            else model_or_params
        )

        dtensor_groups: dict[
            tuple[int, tuple[int, ...]],
            tuple[DeviceMesh, tuple[int, ...], list[torch.Tensor]],
        ] = {}
        plain_grads: list[torch.Tensor] = []
        local_grads: list[torch.Tensor] = []

        for param in params:
            grad = param.grad
            if isinstance(grad, DTensor):
                if any(p.is_partial() for p in grad.placements):
                    grad = grad.redistribute(
                        placements=[Replicate() if p.is_partial() else p for p in grad.placements]
                    )
                    param.grad = grad
                dims = _shard_dims(grad)
                local_g = grad.to_local()
                key = (id(grad.device_mesh), dims)
                dtensor_groups.setdefault(key, (grad.device_mesh, dims, []))[2].append(local_g)
                local_grads.append(local_g)
            elif grad is not None:
                plain_grads.append(grad)
                local_grads.append(grad)
            elif param.requires_grad and isinstance(param, DTensor):
                # Keep all_reduce collectives in sync even if local grad is None.
                dims = _shard_dims(param)
                key = (id(param.device_mesh), dims)
                dtensor_groups.setdefault(key, (param.device_mesh, dims, []))

        has_pp = self.pp_mesh is not None and self.pp_mesh.size() > 1
        if not local_grads and not dtensor_groups and not has_pp:
            return None

        if dist.is_initialized() and dist.get_backend() == "nccl":
            comm_device = torch.device("cuda", torch.cuda.current_device())
        else:
            comm_device = local_grads[0].device if local_grads else torch.device("cpu")

        total_sq = torch.zeros((), device=comm_device, dtype=torch.float32)

        for mesh, shard_dims, group_grads in dtensor_groups.values():
            group_sq = self._local_squared_norm(group_grads, comm_device)
            if dist.is_initialized():
                for dim in shard_dims:
                    dist.all_reduce(group_sq, op=dist.ReduceOp.SUM, group=mesh.get_group(dim))
            total_sq = total_sq + group_sq

        if plain_grads:
            total_sq = total_sq + self._local_squared_norm(plain_grads, comm_device)

        if has_pp and dist.is_initialized():
            dist.all_reduce(total_sq, op=dist.ReduceOp.SUM, group=self.pp_mesh.get_group())

        total_norm = total_sq.sqrt()
        if local_grads:
            clip_coef = (effective_max_norm / (total_norm + self.eps)).clamp(max=1.0)
            by_device_dtype: dict[
                tuple[torch.device, torch.dtype], list[torch.Tensor]
            ] = defaultdict(list)
            for local_g in local_grads:
                if local_g.numel() > 0:
                    by_device_dtype[(local_g.device, local_g.dtype)].append(local_g)
            for (device, dtype), bucket in by_device_dtype.items():
                torch._foreach_mul_(bucket, clip_coef.to(device=device, dtype=dtype))

        return total_norm.detach().float()

    @staticmethod
    def _local_squared_norm(grads: list[torch.Tensor], device: torch.device) -> torch.Tensor:
        non_empty = [g.detach() for g in grads if g.numel() > 0]
        if not non_empty:
            return torch.zeros((), device=device, dtype=torch.float32)
        by_device_dtype: dict[
            tuple[torch.device, torch.dtype], list[torch.Tensor]
        ] = defaultdict(list)
        for g in non_empty:
            by_device_dtype[(g.device, g.dtype)].append(g)
        acc = torch.zeros((), device=device, dtype=torch.float32)
        for bucket in by_device_dtype.values():
            norms = torch._foreach_norm(bucket, 2.0)
            stacked = torch.stack([n.float() for n in norms])
            acc = acc + torch.sum(stacked * stacked).to(device=device)
        return acc


__all__ = ["GradNormClipper"]

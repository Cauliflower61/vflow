from __future__ import annotations

import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import DTensor, Shard


class ExpertParallel:
    """DTensor-native Expert Parallelism primitives for MoE layers.

    Routed expert weights stay represented as ``DTensor(..., placements=[Shard(expert_dim)])``
    on ``ep_mesh`` so PyTorch DCP checkpoints and elastic resharding remain zero-copy compatible.
    """

    def __init__(self, mesh: DeviceMesh | None) -> None:
        self.mesh = mesh

    @property
    def enabled(self) -> bool:
        return self.mesh is not None and self.mesh.size() > 1

    @property
    def size(self) -> int:
        return self.mesh.size() if self.mesh is not None else 1

    def shard_expert_parameter(
        self,
        weight: torch.Tensor,
        *,
        expert_dim: int = 0,
        requires_grad: bool = True,
    ) -> nn.Parameter:
        """Distribute or wrap a global expert parameter along ``expert_dim`` on ``ep_mesh``."""
        if not self.enabled:
            return nn.Parameter(weight, requires_grad=requires_grad)

        if weight.shape[expert_dim] % self.size != 0:
            raise ValueError(
                f"num_experts ({weight.shape[expert_dim]}) must be divisible by ep ({self.size})"
            )
        local_rank = self.mesh.get_local_rank()
        local_shard = weight.chunk(self.size, dim=expert_dim)[local_rank].contiguous()
        sharded = DTensor.from_local(
            local_shard,
            device_mesh=self.mesh,
            placements=[Shard(expert_dim)],
            run_check=False,
        )
        return nn.Parameter(sharded, requires_grad=requires_grad)

    def all_to_all_equal(self, tokens: torch.Tensor) -> torch.Tensor:
        """Equal-split token dispatch/combine along dim 0 across ``ep_mesh``."""
        if not self.enabled:
            return tokens
        if tokens.shape[0] % self.size != 0:
            raise ValueError(
                f"tokens.shape[0] ({tokens.shape[0]}) must be divisible by ep ({self.size})"
            )
        tokens = tokens.contiguous()
        return dist.nn.functional.all_to_all_single(
            torch.empty_like(tokens),
            tokens,
            group=self.mesh.get_group(),
        )

    def all_to_all_varlen(
        self,
        tokens: torch.Tensor,
        *,
        output_splits: list[int],
        input_splits: list[int],
    ) -> torch.Tensor:
        """Variable-length token dispatch/combine across ``ep_mesh``."""
        if not self.enabled:
            return tokens
        group = self.mesh.get_group()
        return dist.nn.functional.all_to_all_single(
            tokens.new_empty((sum(output_splits), *tokens.shape[1:])),
            tokens.contiguous(),
            output_split_sizes=output_splits,
            input_split_sizes=input_splits,
            group=group,
        )


__all__ = ["ExpertParallel"]

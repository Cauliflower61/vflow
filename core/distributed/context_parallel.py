from __future__ import annotations

from collections.abc import Sequence

import torch
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import DTensor, Replicate, Shard


class ContextParallel:
    """Ulysses-style context parallel tensor transformations.

    Model activations stay sharded on the sequence dimension between
    transformer blocks. Self-attention temporarily changes the DTensor
    placement from sequence sharding to hidden/head sharding, computes
    attention over the full sequence, then changes back to sequence sharding.
    """

    def __init__(self, mesh: DeviceMesh | None) -> None:
        self.mesh = mesh

    @property
    def enabled(self) -> bool:
        return self.mesh is not None and self.mesh.size() > 1

    @property
    def size(self) -> int:
        return self.mesh.size() if self.mesh is not None else 1

    def shard(
        self,
        *tensors: torch.Tensor,
        dims: int | Sequence[int] = 1,
    ) -> tuple[torch.Tensor, ...]:
        """Shard replicated tensors along their sequence dimensions."""
        if not tensors or not self.enabled:
            return tensors

        tensor_dims = (dims,) * len(tensors) if isinstance(dims, int) else dims
        outputs: list[torch.Tensor] = []
        for tensor, dim in zip(tensors, tensor_dims, strict=True):
            distributed = DTensor.from_local(
                tensor,
                device_mesh=self.mesh,
                placements=[Replicate()],
                run_check=False,
            )
            local = distributed.redistribute(
                device_mesh=self.mesh,
                placements=[Shard(dim)],
            ).to_local()
            if local.requires_grad:
                local.register_hook(lambda grad: grad / self.size)
            outputs.append(local)
        return tuple(outputs)

    def gather(
        self,
        *tensors: torch.Tensor,
        dims: int | Sequence[int] = 1,
    ) -> tuple[torch.Tensor, ...]:
        """Gather sequence shards into replicated tensors."""
        if not tensors or not self.enabled:
            return tensors

        tensor_dims = (dims,) * len(tensors) if isinstance(dims, int) else dims
        outputs: list[torch.Tensor] = []
        for tensor, dim in zip(tensors, tensor_dims, strict=True):
            distributed = DTensor.from_local(
                tensor,
                device_mesh=self.mesh,
                placements=[Shard(dim)],
                run_check=False,
            )
            replicated = distributed.redistribute(
                device_mesh=self.mesh,
                placements=[Replicate()],
            ).to_local()
            if replicated.requires_grad:
                replicated.register_hook(lambda grad: grad * self.size)
            outputs.append(replicated)
        return tuple(outputs)

    def seq_all_to_all(
        self,
        tensor: torch.Tensor,
        *,
        scatter_dim: int,
        gather_dim: int,
    ) -> torch.Tensor:
        """Change a local tensor from ``Shard(gather_dim)`` to
        ``Shard(scatter_dim)`` using an all-to-all collective.
        """
        if not self.enabled:
            return tensor

        distributed = DTensor.from_local(
            tensor,
            device_mesh=self.mesh,
            placements=[Shard(gather_dim)],
            run_check=False,
        )
        return distributed.redistribute(
            device_mesh=self.mesh,
            placements=[Shard(scatter_dim)],
        ).to_local()

    def sequence_to_head(self, tensor: torch.Tensor) -> torch.Tensor:
        """Gather sequence and shard flattened heads/hidden dimension."""
        return self.seq_all_to_all(
            tensor,
            scatter_dim=2,
            gather_dim=1,
        )

    def head_to_sequence(self, tensor: torch.Tensor) -> torch.Tensor:
        """Gather flattened heads/hidden dimension and shard sequence."""
        return self.seq_all_to_all(
            tensor,
            scatter_dim=1,
            gather_dim=2,
        )


__all__ = ["ContextParallel"]

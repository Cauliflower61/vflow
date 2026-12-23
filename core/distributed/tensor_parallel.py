from __future__ import annotations

from collections.abc import Mapping, Sequence
from contextlib import AbstractContextManager, nullcontext
from typing import Any

import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import DTensor, Replicate, Shard, distribute_tensor
from torch.distributed.tensor.parallel import (
    ColwiseParallel,
    ParallelStyle,
    RowwiseParallel,
    SequenceParallel,
    loss_parallel,
    parallelize_module,
)

from core.config import TPConfig


class TensorParallel:
    """PyTorch-native DTensor Tensor Parallelism (TP) manager bound to ``tp_mesh``.

    Wraps ``torch.distributed.tensor.parallel.parallelize_module`` with clean helpers
    for standard Colwise/Rowwise linear pairs, Sequence Parallelism on norms, and
    optional async TP. Composes orthogonally with FSDP2, PP, CP, and EP.
    """

    def __init__(
        self,
        mesh: DeviceMesh | None,
        config: TPConfig | None = None,
    ) -> None:
        self.mesh = mesh
        self.config = config
        self._async_tp_enabled = False

    @property
    def enabled(self) -> bool:
        return self.mesh is not None and self.mesh.size() > 1

    @property
    def size(self) -> int:
        return self.mesh.size() if self.mesh is not None else 1

    @property
    def rank(self) -> int:
        return self.mesh.get_local_rank() if self.mesh is not None else 0

    @property
    def group(self) -> dist.ProcessGroup | None:
        return self.mesh.get_group() if self.enabled else None

    @property
    def sequence_parallel_enabled(self) -> bool:
        return self.enabled and bool(
            self.config is not None and self.config.enable_sequence_parallel
        )

    def apply(
        self,
        model: nn.Module,
        plan: ParallelStyle | Mapping[str, ParallelStyle],
    ) -> nn.Module:
        """Apply a PyTorch ``ParallelStyle`` or submodule plan onto ``model``."""
        if not self.enabled:
            return model

        if self.config is not None and self.config.enable_async_tp:
            self._enable_async_tp()
        return parallelize_module(model, self.mesh, plan)

    def apply_linear_pair(
        self,
        module: nn.Module,
        *,
        colwise_names: Sequence[str] = (),
        rowwise_names: Sequence[str] = (),
        sequence_parallel_names: Sequence[str] = (),
        sequence_parallel: bool | None = None,
        sequence_dim: int = 1,
        use_local_output: bool = True,
        colwise_use_local_output: bool | None = None,
        rowwise_use_local_output: bool | None = None,
    ) -> nn.Module:
        """Apply standard Megatron-style Colwise -> Rowwise TP (and optional SP) to a block.

        By default ``use_local_output=True`` keeps inputs/outputs as plain local tensors
        even when Sequence Parallelism is enabled, so FlashAttention, RoPE, and DiT adaLN
        work without hand-writing a ``ParallelStyle`` plan. Override
        ``colwise_use_local_output`` / ``rowwise_use_local_output`` when DTensor outputs
        are desired.
        """
        if not self.enabled:
            return module

        use_sp = self.sequence_parallel_enabled if sequence_parallel is None else sequence_parallel
        col_local = (
            use_local_output if colwise_use_local_output is None else colwise_use_local_output
        )
        row_local = (
            use_local_output if rowwise_use_local_output is None else rowwise_use_local_output
        )

        plan: dict[str, ParallelStyle] = {}
        if use_sp:
            for name in sequence_parallel_names:
                plan[name] = SequenceParallel(
                    sequence_dim=sequence_dim,
                    use_local_output=row_local,
                )
        for name in colwise_names:
            plan[name] = ColwiseParallel(
                input_layouts=Shard(sequence_dim) if use_sp else Replicate(),
                use_local_output=col_local,
            )
        for name in rowwise_names:
            plan[name] = RowwiseParallel(
                output_layouts=Shard(sequence_dim) if use_sp else Replicate(),
                use_local_output=row_local,
            )
        if not plan:
            return module
        return self.apply(module, plan)

    def shard_parameter(
        self,
        weight: torch.Tensor,
        *,
        dim: int = 0,
        requires_grad: bool = True,
    ) -> nn.Parameter:
        """Shard a tensor along ``dim`` on ``tp_mesh`` as a DTensor ``nn.Parameter``."""
        if not self.enabled or self.mesh is None:
            return nn.Parameter(weight, requires_grad=requires_grad)
        if weight.shape[dim] % self.size != 0:
            raise ValueError(
                f"weight.shape[{dim}] ({weight.shape[dim]}) must be divisible by tp ({self.size})"
            )
        return nn.Parameter(
            distribute_tensor(weight, self.mesh, [Shard(dim)]),
            requires_grad=requires_grad,
        )

    def all_reduce(
        self,
        tensor: torch.Tensor,
        op: dist.ReduceOp.RedOpType = dist.ReduceOp.AVG,
    ) -> torch.Tensor:
        """Differentiable all-reduce across ``tp_mesh`` (no-op when TP is disabled)."""
        if not self.enabled or self.group is None:
            return tensor
        return dist.nn.functional.all_reduce(tensor, op=op, group=self.group)

    def shard_sequence(
        self,
        tensor: torch.Tensor,
        dim: int = 1,
        *,
        as_dtensor: bool = False,
    ) -> torch.Tensor:
        """Differentiably shard a replicated tensor along ``dim`` on ``tp_mesh`` for SP entry."""
        if not self.sequence_parallel_enabled or self.mesh is None:
            return tensor
        dtensor = (
            tensor
            if isinstance(tensor, DTensor)
            else DTensor.from_local(tensor, self.mesh, [Replicate()])
        )
        sharded = dtensor.redistribute(self.mesh, [Shard(dim)])
        return sharded if as_dtensor else sharded.to_local()

    def gather_sequence(
        self,
        tensor: torch.Tensor,
        dim: int = 1,
        *,
        as_dtensor: bool = False,
    ) -> torch.Tensor:
        """Differentiably gather a sequence-sharded tensor along ``dim`` on ``tp_mesh``."""
        if not self.sequence_parallel_enabled or self.mesh is None:
            return tensor
        dtensor = (
            tensor
            if isinstance(tensor, DTensor)
            else DTensor.from_local(tensor, self.mesh, [Shard(dim)])
        )
        gathered = dtensor.redistribute(self.mesh, [Replicate()])
        return gathered if as_dtensor else gathered.to_local()

    def loss_parallel_context(self) -> AbstractContextManager[Any]:
        """Return PyTorch ``loss_parallel()`` context when TP is enabled, else ``nullcontext``."""
        if not self.enabled:
            return nullcontext()
        return loss_parallel()

    def _enable_async_tp(self) -> None:
        if self._async_tp_enabled or self.mesh is None:
            return
        import torch._inductor.config as inductor_config
        from torch.distributed._symmetric_memory import enable_symm_mem_for_group

        enable_symm_mem_for_group(self.mesh.get_group().group_name)
        inductor_config._micro_pipeline_tp = True
        self._async_tp_enabled = True


__all__ = ["TensorParallel"]

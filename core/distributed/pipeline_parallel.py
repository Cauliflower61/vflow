from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any, Literal

import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.pipelining import (
    PipelineStage,
    Schedule1F1B,
    ScheduleDualPipeV,
    ScheduleGPipe,
    ScheduleInterleaved1F1B,
    ScheduleLoopedBFS,
    ScheduleZBVZeroBubble,
)
from torch.distributed.pipelining.schedules import _PipelineSchedule

from core.config import PPConfig

_SINGLE_STAGE_SCHEDULES = {
    "1f1b": Schedule1F1B,
    "gpipe": ScheduleGPipe,
}

_MULTI_STAGE_SCHEDULES = {
    "interleaved_1f1b": ScheduleInterleaved1F1B,
    "looped_bfs": ScheduleLoopedBFS,
    "zbv_zero_bubble": ScheduleZBVZeroBubble,
    "dualpipe_v": ScheduleDualPipeV,
}

_V_STYLE_SCHEDULES = frozenset({"zbv_zero_bubble", "dualpipe_v"})


class PipelineParallel:
    """PyTorch-native Pipeline Parallelism (PP) manager bound to ``pp_mesh``.

    Wraps ``torch.distributed.pipelining.PipelineStage`` and native schedules
    (1F1B, GPipe, Interleaved 1F1B, Looped BFS, ZBV Zero-Bubble, DualPipeV)
    for composable 4D/5D parallelism alongside FSDP2, Ulysses CP, and MoE EP.
    """

    def __init__(
        self,
        mesh: DeviceMesh | None,
        config: PPConfig | None = None,
    ) -> None:
        self.mesh = mesh
        self.config = config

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
    def is_first_stage(self) -> bool:
        return self.rank == 0

    @property
    def is_last_stage(self) -> bool:
        return self.rank == self.size - 1

    @property
    def group(self) -> dist.ProcessGroup | None:
        return self.mesh.get_group() if self.enabled else None

    def stage_indices(
        self,
        stages_per_rank: int | None = None,
        *,
        style: Literal["loop", "v"] | None = None,
    ) -> tuple[int, ...]:
        """Return the global pipeline stage indices owned by this PP rank."""
        effective_stages = (
            stages_per_rank
            if stages_per_rank is not None
            else (self.config.stages_per_rank if self.config is not None else 1)
        )
        if effective_stages <= 0:
            raise ValueError("stages_per_rank must be positive")
        if effective_stages == 1:
            return (self.rank,)

        resolved_style = style
        if resolved_style is None:
            schedule_name = self.config.schedule if self.config is not None else "interleaved_1f1b"
            resolved_style = "v" if schedule_name in _V_STYLE_SCHEDULES else "loop"

        if resolved_style == "v":
            if effective_stages != 2:
                raise ValueError("V-style stage assignment requires stages_per_rank == 2")
            return (self.rank, 2 * self.size - 1 - self.rank)
        return tuple(self.rank + v * self.size for v in range(effective_stages))

    def split_layer_range(
        self,
        num_layers: int,
        stage_index: int,
        num_stages: int | None = None,
    ) -> tuple[int, int]:
        """Return balanced ``[start, end)`` layer indices for ``stage_index``."""
        total_stages = num_stages if num_stages is not None else self.size
        if num_layers < total_stages:
            raise ValueError(
                f"num_layers ({num_layers}) must be >= num_stages ({total_stages})"
            )
        if not 0 <= stage_index < total_stages:
            raise ValueError(
                f"stage_index ({stage_index}) must be in [0, {total_stages})"
            )
        base, remainder = divmod(num_layers, total_stages)
        start = stage_index * base + min(stage_index, remainder)
        end = start + base + (1 if stage_index < remainder else 0)
        return start, end

    def build_stage(
        self,
        module: nn.Module,
        *,
        device: torch.device,
        stage_index: int | None = None,
        num_stages: int | None = None,
        input_args: torch.Tensor | tuple[torch.Tensor, ...] | None = None,
        output_args: torch.Tensor | tuple[torch.Tensor, ...] | None = None,
    ) -> PipelineStage:
        """Wrap a local stage module into ``torch.distributed.pipelining.PipelineStage``."""
        resolved_stage_index = self.rank if stage_index is None else stage_index
        resolved_num_stages = self.size if num_stages is None else num_stages
        return PipelineStage(
            module,
            stage_index=resolved_stage_index,
            num_stages=resolved_num_stages,
            device=device,
            input_args=input_args,
            output_args=output_args,
            group=self.group,
        )

    def build_schedule(
        self,
        stages: PipelineStage | Sequence[PipelineStage],
        *,
        config: PPConfig | None = None,
        n_microbatches: int | None = None,
        loss_fn: Callable[..., torch.Tensor] | None = None,
        args_chunk_spec: Any = None,
        kwargs_chunk_spec: Any = None,
        output_merge_spec: Any = None,
        scale_grads: bool | None = None,
    ) -> _PipelineSchedule:
        """Instantiate a PyTorch native pipeline schedule for single- or multi-stage PP."""
        cfg = config or self.config or PPConfig(enabled=self.enabled)
        microbatches = n_microbatches if n_microbatches is not None else cfg.num_microbatches
        effective_scale_grads = cfg.scale_grads if scale_grads is None else scale_grads

        if cfg.schedule in _SINGLE_STAGE_SCHEDULES:
            if isinstance(stages, Sequence):
                if len(stages) != 1:
                    raise ValueError(
                        f"schedule {cfg.schedule!r} expects 1 stage, got {len(stages)}"
                    )
                stage = stages[0]
            else:
                stage = stages
            schedule_cls = _SINGLE_STAGE_SCHEDULES[cfg.schedule]
            return schedule_cls(
                stage,
                n_microbatches=microbatches,
                loss_fn=loss_fn,
                args_chunk_spec=args_chunk_spec,
                kwargs_chunk_spec=kwargs_chunk_spec,
                output_merge_spec=output_merge_spec,
                scale_grads=effective_scale_grads,
            )

        if cfg.schedule in _MULTI_STAGE_SCHEDULES:
            stage_list = [stages] if isinstance(stages, PipelineStage) else list(stages)
            schedule_cls = _MULTI_STAGE_SCHEDULES[cfg.schedule]
            if cfg.schedule == "looped_bfs":
                return schedule_cls(
                    stage_list,
                    n_microbatches=microbatches,
                    loss_fn=loss_fn,
                    output_merge_spec=output_merge_spec,
                    scale_grads=effective_scale_grads,
                )
            return schedule_cls(
                stage_list,
                n_microbatches=microbatches,
                loss_fn=loss_fn,
                args_chunk_spec=args_chunk_spec,
                kwargs_chunk_spec=kwargs_chunk_spec,
                output_merge_spec=output_merge_spec,
                scale_grads=effective_scale_grads,
            )

        raise ValueError(f"unsupported pipeline schedule: {cfg.schedule!r}")

    def broadcast_from_last_stage(self, tensor: torch.Tensor) -> torch.Tensor:
        """Broadcast a tensor (e.g. scalar loss) from the last PP stage to all PP ranks."""
        if not self.enabled or not dist.is_initialized():
            return tensor
        last_global_rank = dist.get_global_rank(self.group, self.size - 1)
        dist.broadcast(tensor, src=last_global_rank, group=self.group)
        return tensor


__all__ = ["PipelineParallel"]

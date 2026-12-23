from __future__ import annotations

import os
from collections.abc import Sequence
from dataclasses import dataclass

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import DeviceMesh, init_device_mesh

from core.config import DistributedConfig


@dataclass(frozen=True, kw_only=True, slots=True)
class DistributedManager:
    # Process & device identity
    device: torch.device
    rank: int
    local_rank: int
    world_size: int

    # Parallelism sizes & local ranks
    pp_size: int = 1
    pp_rank: int = 0
    dp_size: int = 1
    dp_rank: int = 0
    dp_replicate_size: int = 1
    dp_shard_size: int = 1
    cp_size: int = 1
    tp_size: int = 1
    tp_rank: int = 0
    ep_size: int = 1
    expert_dp_shard_size: int = 1

    # Orthogonal DeviceMeshes
    world_mesh: DeviceMesh | None = None
    pp_mesh: DeviceMesh | None = None
    fsdp_mesh: DeviceMesh | None = None
    cp_mesh: DeviceMesh | None = None
    tp_mesh: DeviceMesh | None = None
    ep_mesh: DeviceMesh | None = None
    expert_fsdp_mesh: DeviceMesh | None = None

    @property
    def is_master(self) -> bool:
        return self.rank == 0

    @property
    def is_first_pp_stage(self) -> bool:
        return self.pp_rank == 0

    @property
    def is_last_pp_stage(self) -> bool:
        return self.pp_rank == self.pp_size - 1

    def barrier(self) -> None:
        if self.world_size > 1:
            dist.barrier()

    def destroy(self) -> None:
        if self.world_size > 1 and dist.is_initialized():
            dist.destroy_process_group()

    @classmethod
    def init(cls, config: DistributedConfig) -> DistributedManager:
        world_size = int(os.environ.get("WORLD_SIZE", "1"))
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        device_type = "cuda" if torch.cuda.is_available() else "cpu"
        device = (
            torch.device(device_type, local_rank)
            if device_type == "cuda"
            else torch.device("cpu")
        )
        if device_type == "cuda":
            torch.cuda.set_device(device)

        dp_shard = config.resolve_dp_shard(world_size)
        expert_dp_shard = (dp_shard * config.cp) // config.ep

        if not dist.is_initialized() and world_size > 1:
            dist.init_process_group(
                backend="nccl" if device_type == "cuda" else "gloo",
                device_id=device if device_type == "cuda" else None,
            )

        if not dist.is_initialized():
            return cls(device=device, rank=0, local_rank=0, world_size=1)

        meshes = build_parallel_meshes(
            device_type=device_type,
            world_size=world_size,
            dp_replicate=config.dp_replicate,
            dp_shard=dp_shard,
            cp=config.cp,
            tp=config.tp,
            ep=config.ep,
            pp=config.pp,
        )
        return cls(
            device=device,
            rank=dist.get_rank(),
            local_rank=local_rank,
            world_size=dist.get_world_size(),
            dp_rank=(
                _dim_rank(meshes.logical, "dp_replicate") * dp_shard
                + _dim_rank(meshes.logical, "dp_shard")
            ),
            dp_size=config.dp_replicate * dp_shard,
            dp_replicate_size=config.dp_replicate,
            dp_shard_size=dp_shard,
            cp_size=config.cp,
            tp_size=config.tp,
            tp_rank=_dim_rank(meshes.logical, "tp"),
            ep_size=config.ep,
            expert_dp_shard_size=expert_dp_shard,
            pp_size=config.pp,
            pp_rank=_dim_rank(meshes.logical, "pp"),
            world_mesh=meshes.logical,
            fsdp_mesh=meshes.fsdp,
            cp_mesh=meshes.cp,
            tp_mesh=meshes.tp,
            ep_mesh=meshes.ep,
            expert_fsdp_mesh=meshes.expert_fsdp,
            pp_mesh=meshes.pp,
        )


@dataclass(frozen=True, slots=True)
class ParallelMeshes:
    logical: DeviceMesh
    pp: DeviceMesh | None
    fsdp: DeviceMesh | None
    cp: DeviceMesh | None
    tp: DeviceMesh | None
    ep: DeviceMesh | None
    expert_fsdp: DeviceMesh | None


def _unflatten_active(world: DeviceMesh, dims: Sequence[tuple[str, int]]) -> DeviceMesh:
    """Unflatten only dimensions with size > 1 to avoid creating redundant size-1 NCCL groups."""
    active = [(name, size) for name, size in dims if size > 1]
    if not active:
        return world
    names, sizes = zip(*active, strict=True)
    return world._unflatten(0, sizes, names)


def _dim_rank(mesh: DeviceMesh, name: str) -> int:
    return mesh.get_local_rank(name) if name in mesh.mesh_dim_names else 0


def build_parallel_meshes(
    *,
    device_type: str,
    world_size: int,
    dp_replicate: int,
    dp_shard: int,
    cp: int,
    tp: int = 1,
    ep: int = 1,
    pp: int = 1,
) -> ParallelMeshes:
    if pp * dp_replicate * dp_shard * cp * tp != world_size:
        raise ValueError("parallel degrees must multiply to world_size")
    if (dp_shard * cp) % ep != 0:
        raise ValueError("ep degree must divide dp_shard * cp")

    world = init_device_mesh(
        device_type,
        mesh_shape=(world_size,),
        mesh_dim_names=("world",),
    )
    logical = _unflatten_active(
        world,
        (
            ("pp", pp),
            ("dp_replicate", dp_replicate),
            ("dp_shard", dp_shard),
            ("cp", cp),
            ("tp", tp),
        ),
    )
    if cp == 1:
        if dp_replicate > 1 and dp_shard > 1:
            fsdp = logical["dp_replicate", "dp_shard"]
        elif dp_replicate > 1:
            fsdp = logical["dp_replicate"]
        elif dp_shard > 1:
            fsdp = logical["dp_shard"]
        else:
            fsdp = None
    else:
        # Fold CP into the dense FSDP shard dimension within each (pp, tp) slice.
        fsdp_view = _unflatten_active(
            world,
            (
                ("pp", pp),
                ("dp_replicate", dp_replicate),
                ("fsdp", dp_shard * cp),
                ("tp", tp),
            ),
        )
        fsdp = fsdp_view["dp_replicate", "fsdp"] if dp_replicate > 1 else fsdp_view["fsdp"]

    pp_mesh = logical["pp"] if pp > 1 else None
    cp_mesh = logical["cp"] if cp > 1 else None
    tp_mesh = logical["tp"] if tp > 1 else None

    if ep == 1:
        ep_mesh = None
        expert_fsdp = fsdp
    else:
        expert_dp_shard = (dp_shard * cp) // ep
        expert_world = _unflatten_active(
            world,
            (
                ("epp", pp),
                ("edp_replicate", dp_replicate),
                ("edp_shard", expert_dp_shard),
                ("ep", ep),
                ("etp", tp),
            ),
        )
        ep_mesh = expert_world["ep"]
        if expert_dp_shard == 1 and dp_replicate == 1:
            expert_fsdp = None
        elif expert_dp_shard == 1:
            expert_fsdp = expert_world["edp_replicate"]
        elif dp_replicate == 1:
            expert_fsdp = expert_world["edp_shard"]
        else:
            expert_fsdp = expert_world["edp_replicate", "edp_shard"]

    return ParallelMeshes(
        logical=logical,
        pp=pp_mesh,
        fsdp=fsdp,
        cp=cp_mesh,
        tp=tp_mesh,
        ep=ep_mesh,
        expert_fsdp=expert_fsdp,
    )


__all__ = ["DistributedManager", "ParallelMeshes", "build_parallel_meshes"]

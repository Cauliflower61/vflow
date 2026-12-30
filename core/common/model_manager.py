from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import torch
from torch import nn

from core.config import LoRAConfig, ParallelConfig
from core.distributed import FSDP, DistributedManager
from core.utils import resolve_dtype

from .activation_checkpointing import ActivationCheckpointer
from .checkpointer import CheckpointManager
from .compilation import ModuleCompiler
from .logger import TrainLogger
from .lora import LoRAManager


class ModelManager:
    """Context-bound distributed model builder enforcing vflow's 6-step assembly contract.

    Order:
      1. Device graph construction (meta-device for pretrained giants, fork_rng CPU for scratch)
      2. Submodule precision assignment (respecting ``keep_in_fp32_modules``)
      3. LoRA injection + extra trainable heads / frozen evaluation mode
      4. Bottom-up parallelism & compilation (PP -> EP -> TP -> CP -> AC -> FSDP2 -> Block Compile)
      5. Materialization (``to_empty`` / ``to``) + LoRA / custom parameter reset
      6. Batched streaming pretrained weight load
    """

    def __init__(
        self,
        dist_mgr: DistributedManager,
        checkpoint_manager: CheckpointManager,
        logger: TrainLogger | None = None,
    ) -> None:
        self.dist_mgr = dist_mgr
        self.checkpoint_manager = checkpoint_manager
        self.logger = logger

    def build(
        self,
        build_fn: Callable[[], nn.Module],
        *,
        name: str = "model",
        meta_init: bool = True,
        seed: int = 42,
        dtype: str | torch.dtype | None = None,
        keep_in_fp32_modules: Sequence[str] = (),
        trainable: bool = True,
        lora: LoRAConfig | None = None,
        parallel: ParallelConfig | None = None,
        pipeline_parallel_fn: Callable[[nn.Module], nn.Module] | None = None,
        expert_parallel_fn: Callable[[nn.Module], nn.Module] | None = None,
        tensor_parallel_fn: Callable[[nn.Module], nn.Module] | None = None,
        context_parallel_fn: Callable[[nn.Module], nn.Module] | None = None,
        post_materialize_fn: Callable[[nn.Module], None] | None = None,
        pretrained_path: str | Path | None = None,
        pretrained_key_mapping: Mapping[str, str] | None = None,
        strict_load: bool = False,
    ) -> nn.Module:
        if (
            self.dist_mgr.dp_size * self.dist_mgr.cp_size > 1
            and parallel is not None
            and not parallel.fsdp.enabled
        ):
            raise ValueError(f"FSDP must be enabled for distributed assembly of {name}")

        # 1. Build computation graph
        if meta_init:
            with torch.device("meta"):
                model = build_fn()
        else:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(seed)
                model = build_fn()

        # 2. Assign submodule dtypes prior to sharding
        if dtype is not None:
            resolved_dtype = resolve_dtype(dtype)
            fp32_names = set(keep_in_fp32_modules) | set(
                getattr(model, "_keep_in_fp32_modules", ())
            )
            if parallel is not None:
                fp32_names.update(parallel.fsdp.keep_in_fp32_modules)
            self._apply_module_dtypes(model, resolved_dtype, fp32_names)

        # 3. Inject LoRA or freeze
        lora_mgr = LoRAManager(lora) if (lora is not None and lora.enabled) else None
        if lora_mgr is not None:
            if meta_init:
                with torch.device("meta"):
                    model = lora_mgr.apply(model)
            else:
                model = lora_mgr.apply(model)
            if self.logger is not None:
                self.logger.info(
                    f"{name} LoRA rank={lora.rank}, alpha={lora.alpha}, "
                    f"targets={lora.target_modules}, extra={lora.extra_trainable_modules}"
                )
        if not trainable:
            model.requires_grad_(False).eval()

        # 4. Parallelism & block-level compilation (PP -> EP -> TP -> CP -> AC -> FSDP2 -> Compile)
        if pipeline_parallel_fn is not None:
            model = pipeline_parallel_fn(model)
        if expert_parallel_fn is not None:
            model = expert_parallel_fn(model)
        if tensor_parallel_fn is not None:
            model = tensor_parallel_fn(model)
        if context_parallel_fn is not None:
            model = context_parallel_fn(model)
        if parallel is not None:
            if trainable:
                model = ActivationCheckpointer(parallel.activation_checkpoint).apply(model)
            model = FSDP(
                self.dist_mgr.fsdp_mesh,
                expert_mesh=self.dist_mgr.expert_fsdp_mesh,
            ).apply(model, parallel.fsdp)
            model = ModuleCompiler(parallel.compilation).apply(model)

        # 5. Materialize & reset initialized/adapter parameters
        materialize_device = (
            torch.device("cpu")
            if (parallel is not None and parallel.fsdp.enabled and parallel.fsdp.cpu_offload)
            else self.dist_mgr.device
        )
        if meta_init:
            model.to_empty(device=materialize_device)
            if pretrained_path is None and hasattr(model, "reset_parameters"):
                model.reset_parameters()
        else:
            model.to(device=materialize_device)

        if materialize_device != self.dist_mgr.device:
            # FSDP2 CPUOffloadPolicy only moves parameters on demand; buffers must live on GPU.
            for module in model.modules():
                for buf_name, buf in list(module._buffers.items()):
                    if buf is not None:
                        module._buffers[buf_name] = buf.to(device=self.dist_mgr.device)

        if lora_mgr is not None:
            lora_mgr.reset_parameters(model)
        if post_materialize_fn is not None:
            post_materialize_fn(model)

        # 6. Stream pretrained base weights
        if pretrained_path:
            mapping = pretrained_key_mapping
            if mapping is None and lora_mgr is not None:
                mapping = lora_mgr.base_key_mapping(model)
            self.checkpoint_manager.load_weights(
                model,
                pretrained_path,
                strict=strict_load,
                key_mapping=mapping,
            )
            if self.logger is not None:
                self.logger.info(f"{name} pretrained weights were loaded from {pretrained_path}")

        if not trainable:
            model.requires_grad_(False).eval()
        return model

    @staticmethod
    def _apply_module_dtypes(
        model: nn.Module,
        target_dtype: torch.dtype,
        fp32_module_names: set[str],
    ) -> None:
        model.to(dtype=target_dtype)
        for fp32_path in fp32_module_names:
            try:
                submodule = model.get_submodule(fp32_path)
            except AttributeError:
                if "." in fp32_path:
                    raise
                continue
            submodule.to(dtype=torch.float32)


__all__ = ["ModelManager"]

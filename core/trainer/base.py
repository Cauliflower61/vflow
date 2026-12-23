from __future__ import annotations

import json
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
from torch import nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler

from core.common import (
    EMA,
    CheckpointComponent,
    CheckpointManager,
    ModelManager,
    TrainLogger,
)
from core.data import DataManager
from core.distributed import (
    ContextParallel,
    DistributedManager,
    ExpertParallel,
    GradNormClipper,
    PipelineParallel,
    TensorParallel,
    reset_fsdp_forward_state,
)
from core.utils import autocast_context, set_seed, track_step

StepOutput = torch.Tensor | tuple[torch.Tensor, Mapping[str, torch.Tensor | float | int]]


class BaseTrainer(ABC):
    """Paradigm- and model-agnostic distributed training engine.

    Provides atomic step primitives (``next_batch``, ``backward_microstep``, ``optimizer_step``,
    ``reduce_metrics``), multi-mesh DTensor gradient clipping, periodic validation with automatic
    EMA swapping, and elastic PyTorch DCP checkpointing.
    """

    def __init__(self, config: Any) -> None:
        self.config = config
        self.dist_mgr: DistributedManager | None = None
        self.pipeline_parallel: PipelineParallel | None = None
        self.tensor_parallel: TensorParallel | None = None
        self.context_parallel: ContextParallel | None = None
        self.expert_parallel: ExpertParallel | None = None
        self.checkpoint_manager: CheckpointManager | None = None
        self.grad_clipper: GradNormClipper | None = None
        self.model_mgr: ModelManager | None = None
        self.data_mgr: DataManager | None = None
        self.logger: TrainLogger | None = None

        self.dataloader = None
        self.val_dataloader = None
        self.val_batch_valid: tuple[bool, ...] = ()
        self._data_iterator = None

        self.generator: nn.Module | None = None
        self.optimizer: Optimizer | None = None
        self.lr_scheduler: LRScheduler | None = None
        self.ema: EMA | None = None

        self.num_consumed_batches = 0
        self.global_step = 0
        self.last_checkpoint_step: int | None = None
        self.last_validation_step: int | None = None
        self.rng: torch.Generator | None = None
        self._is_setup = False

    def _setup(self):
        self._setup_runtime()
        self._build_dataloader()
        self._setup_components()
        self._is_setup = True
        return self

    def _setup_runtime(self) -> None:
        self.dist_mgr = DistributedManager.init(self.config.distributed)
        parallel_cfg = getattr(self.config, "parallel", None)
        pipeline_cfg = getattr(parallel_cfg, "pipeline", None)
        tp_cfg = getattr(parallel_cfg, "tensor_parallel", None)
        self.pipeline_parallel = PipelineParallel(self.dist_mgr.pp_mesh, pipeline_cfg)
        self.tensor_parallel = TensorParallel(self.dist_mgr.tp_mesh, tp_cfg)
        self.context_parallel = ContextParallel(self.dist_mgr.cp_mesh)
        self.expert_parallel = ExpertParallel(self.dist_mgr.ep_mesh)
        self.checkpoint_manager = CheckpointManager(self.config.checkpoint, self.dist_mgr)
        self.grad_clipper = GradNormClipper(
            self.config.training.max_grad_norm,
            pp_mesh=self.dist_mgr.pp_mesh,
        )

        set_seed(self.config.training.seed)
        self.rng = torch.Generator(device=self.dist_mgr.device)
        self.rng.manual_seed(self.config.training.seed + self.dist_mgr.dp_rank)
        torch.set_float32_matmul_precision(self.config.training.matmul_precision)

        self.logger = TrainLogger(self.config.logging, self.dist_mgr)
        self.logger.log_config(self.config)
        self.logger.log_distributed_info()

        self.model_mgr = ModelManager(
            self.dist_mgr,
            self.checkpoint_manager,
            self.logger,
        )
        self.data_mgr = DataManager(
            self.dist_mgr,
            seed=self.config.training.seed,
        )

    @abstractmethod
    def _build_dataloader(self) -> None:
        """Build training (and optional validation) dataloaders."""
        raise NotImplementedError

    @abstractmethod
    def _setup_components(self) -> None:
        """Assemble models, optimizers, schedulers, EMA, pretrained weights, and resume state."""
        raise NotImplementedError

    @abstractmethod
    def _checkpoint_components(self) -> dict[str, CheckpointComponent]:
        """Return named checkpoint components managed by DCP."""
        raise NotImplementedError

    def _apply_model_pipeline_parallel(self, model: nn.Module) -> nn.Module:
        """Default PipelineParallel hook; fails fast when pp > 1 is unimplemented on the model."""
        if self.dist_mgr.pp_size > 1:
            raise NotImplementedError(
                f"{type(self).__name__} does not implement PipelineParallel "
                f"(distributed.pp={self.dist_mgr.pp_size})"
            )
        return model

    def _apply_model_expert_parallel(self, model: nn.Module) -> nn.Module:
        """Default ExpertParallel hook; fails fast when ep > 1 is unimplemented on the model."""
        if self.dist_mgr.ep_size > 1:
            raise NotImplementedError(
                f"{type(self).__name__} does not implement ExpertParallel "
                f"(distributed.ep={self.dist_mgr.ep_size})"
            )
        return model

    def _apply_model_tensor_parallel(self, model: nn.Module) -> nn.Module:
        """Default TensorParallel hook; fails fast when tp > 1 is unimplemented on the model."""
        if self.dist_mgr.tp_size > 1:
            raise NotImplementedError(
                f"{type(self).__name__} does not implement TensorParallel "
                f"(distributed.tp={self.dist_mgr.tp_size})"
            )
        return model

    def _apply_model_context_parallel(self, model: nn.Module) -> nn.Module:
        """Default ContextParallel hook; fails fast when cp > 1 is unimplemented on the model."""
        if self.dist_mgr.cp_size > 1:
            raise NotImplementedError(
                f"{type(self).__name__} does not implement ContextParallel "
                f"(distributed.cp={self.dist_mgr.cp_size})"
            )
        return model

    def next_batch(self) -> Any:
        batch = next(self._data_iterator)
        self.num_consumed_batches += 1
        return batch

    def _prepare_batch(self, batch: Any) -> Any:
        """Optional batch device transfer or frozen feature encoding hook."""
        return batch

    def _train_one_step(self, batch: Any) -> StepOutput:
        """Compute loss (and optional per-microstep metrics) for one prepared microbatch."""
        raise NotImplementedError

    def backward_microstep(
        self,
        loss: torch.Tensor,
        *,
        model: nn.Module | None = None,
        grad_accum_steps: int = 1,
        sync_grad: bool = True,
    ) -> None:
        """Synchronize FSDP2 gradient flag, validate finite scalar loss, and backpropagate."""
        if model is not None and hasattr(model, "set_requires_gradient_sync"):
            model.set_requires_gradient_sync(sync_grad)
        if loss.ndim != 0:
            raise ValueError("training loss must be a scalar tensor")
        if not torch.isfinite(loss.detach()):
            raise FloatingPointError(f"non-finite loss at step {self.global_step}")
        (loss / grad_accum_steps).backward()

    def clip_grad_norm(
        self,
        model: nn.Module,
        max_grad_norm: float | None = ...,
    ) -> torch.Tensor | None:
        return self.grad_clipper.clip(model, max_norm=max_grad_norm)

    def optimizer_step(
        self,
        model: nn.Module,
        optimizer: Optimizer,
        lr_scheduler: LRScheduler | None = None,
        ema: EMA | None = None,
    ) -> tuple[float, torch.Tensor | None]:
        """Clip gradients across DeviceMeshes, step optimizer/scheduler, and update EMA."""
        grad_norm = self.clip_grad_norm(model)
        lr = float(optimizer.param_groups[0]["lr"])
        optimizer.step()
        if lr_scheduler is not None:
            lr_scheduler.step()
        if ema is not None:
            ema.step(model, step=self.global_step + 1)
        return lr, grad_norm

    def reduce_metrics(
        self,
        metrics: Sequence[Mapping[str, torch.Tensor | float | int]],
    ) -> dict[str, float]:
        """Average microstep scalar dicts locally and all-reduce across world ranks in one op."""
        if not metrics:
            return {}
        names = sorted({name for item in metrics for name in item})
        device = self.dist_mgr.device
        count = len(metrics)
        values: list[torch.Tensor] = []
        for name in names:
            acc = torch.zeros((), device=device, dtype=torch.float32)
            for item in metrics:
                raw = item.get(name, 0.0)
                if isinstance(raw, torch.Tensor):
                    acc = acc + raw.detach().to(device=device, dtype=torch.float32)
                else:
                    acc = acc + float(raw)
            values.append(acc / count)

        packed = torch.stack(values)
        if dist.is_initialized() and self.dist_mgr.world_size > 1:
            dist.all_reduce(packed, op=dist.ReduceOp.SUM)
            packed.div_(self.dist_mgr.world_size)
        return {name: float(packed[index].item()) for index, name in enumerate(names)}

    @staticmethod
    def _unpack_step_output(output: StepOutput) -> tuple[torch.Tensor, dict[str, Any]]:
        if isinstance(output, tuple):
            loss, extras = output
            return loss, dict(extras)
        return output, {}

    def _train_step(self) -> dict[str, float]:
        if self.generator is None or self.optimizer is None:
            raise RuntimeError("default _train_step requires self.generator and self.optimizer")

        grad_accum_steps = self.config.training.grad_accum_steps
        self.generator.train()
        self.optimizer.zero_grad(set_to_none=True)
        micro_metrics: list[dict[str, Any]] = []

        for micro_step in range(grad_accum_steps):
            is_last = micro_step == grad_accum_steps - 1
            batch = self._prepare_batch(self.next_batch())
            with autocast_context(self.dist_mgr.device, self.config.training.autocast_dtype):
                loss, extras = self._unpack_step_output(self._train_one_step(batch))
                self.backward_microstep(
                    loss,
                    model=self.generator,
                    grad_accum_steps=grad_accum_steps,
                    sync_grad=is_last,
                )
            entry: dict[str, Any] = {"loss": loss.detach().float()}
            entry.update(extras)
            micro_metrics.append(entry)

        metrics = self.reduce_metrics(micro_metrics)
        lr, grad_norm = self.optimizer_step(
            self.generator,
            self.optimizer,
            self.lr_scheduler,
            self.ema,
        )
        metrics["lr"] = lr
        if grad_norm is not None:
            metrics["grad_norm"] = grad_norm.item()
        return metrics

    def _validation_config(self) -> Any | None:
        val_cfg = getattr(self.config, "validation", None)
        if val_cfg is not None and getattr(val_cfg, "enabled", False):
            return val_cfg
        return None

    def _validate(self) -> dict[str, float]:
        """Override in subclasses to compute validation metrics."""
        return {}

    @torch.no_grad()
    def run_validation(self) -> dict[str, float]:
        val_cfg = self._validation_config()
        if val_cfg is None:
            return {}

        primary_model = self.generator
        use_ema = self.ema is not None and primary_model is not None and getattr(
            val_cfg, "use_ema", True
        )
        ema_ctx = self.ema.average_parameters(primary_model) if use_ema else nullcontext()
        was_training = primary_model.training if primary_model is not None else False

        with ema_ctx:
            if primary_model is not None:
                primary_model.eval()
            try:
                results = self._validate()
            finally:
                if primary_model is not None:
                    reset_fsdp_forward_state(primary_model)
                    if was_training:
                        primary_model.train()

        self.last_validation_step = self.global_step
        if results and self.dist_mgr.is_master:
            metrics_filename = getattr(val_cfg, "metrics_file", "val_metrics.jsonl")
            val_path = Path(self.config.logging.log_dir) / metrics_filename
            val_path.parent.mkdir(parents=True, exist_ok=True)
            record = {"step": self.global_step, **results}
            with val_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")

            formatted = ", ".join(f"{k}={v:.6g}" for k, v in results.items())
            self.logger.info(f"validation step {self.global_step}: {formatted}")
            if self.logger.writer is not None:
                for key, value in results.items():
                    self.logger.writer.add_scalar(key, float(value), self.global_step)
        return results

    def train(self):
        if not self._is_setup:
            self._setup()

        if hasattr(self.dataloader.batch_sampler, "set_step"):
            self.dataloader.batch_sampler.set_step(self.num_consumed_batches)
        self._data_iterator = iter(self.dataloader)
        val_cfg = self._validation_config()
        val_interval = getattr(val_cfg, "interval", 0) if val_cfg is not None else 0

        while self.global_step < self.config.training.steps:
            with track_step(self.dist_mgr.device) as step_metrics:
                metrics = self._train_step()
            metrics.update(step_metrics)
            self.global_step += 1
            self.logger.log_metrics(metrics, step=self.global_step)
            if val_cfg is not None and val_interval > 0 and self.global_step % val_interval == 0:
                self.run_validation()
            self.save_checkpoint()

        if self.global_step > 0:
            if val_cfg is not None and self.last_validation_step != self.global_step:
                self.run_validation()
            self.save_checkpoint(force=True)
        self.logger.close()
        self.dist_mgr.destroy()
        return self

    def save_checkpoint(self, *, force: bool = False) -> Path | None:
        if not self.config.checkpoint.save_enabled:
            return None
        if self.last_checkpoint_step == self.global_step:
            return None
        if not force and (
            self.global_step <= 0
            or self.global_step % self.config.checkpoint.interval != 0
        ):
            return None

        rng_states = [self.rng.get_state()]
        if dist.is_initialized() and self.dist_mgr.world_size > 1:
            rng_states = [None] * self.dist_mgr.world_size
            dist.all_gather_object(rng_states, self.rng.get_state())

        path = self.checkpoint_manager.save_checkpoint(
            step=self.global_step,
            components=self._checkpoint_components(),
            training_state=self._checkpoint_training_state(rng_states),
        )
        self.last_checkpoint_step = self.global_step
        self.logger.info(f"checkpoint was saved at step {self.global_step} to {path}")
        return path

    def _checkpoint_training_state(self, rng_states: list[Any]) -> dict[str, Any]:
        state: dict[str, Any] = {
            "version": 3,
            "global_step": self.global_step,
            "num_consumed_batches": self.num_consumed_batches,
            "rng_states": rng_states,
        }
        if self.lr_scheduler is not None:
            state["lr_scheduler"] = self.lr_scheduler.state_dict()
        return state

    def _restore_training_state(self, training_state: dict[str, Any]) -> None:
        self.global_step = int(training_state.get("global_step", 0))
        self.num_consumed_batches = int(
            training_state.get(
                "num_consumed_batches",
                training_state.get(
                    "data_step",
                    self.global_step * self.config.training.grad_accum_steps,
                ),
            )
        )
        scheduler_state = training_state.get("lr_scheduler")
        if scheduler_state is not None and self.lr_scheduler is not None:
            self.lr_scheduler.load_state_dict(scheduler_state)

        rng_states = training_state.get("rng_states")
        if rng_states is not None:
            if len(rng_states) == self.dist_mgr.world_size:
                self.rng.set_state(rng_states[self.dist_mgr.rank])
            else:
                derived_seed = (
                    self.config.training.seed
                    + self.dist_mgr.dp_rank
                    + self.global_step * 1009
                )
                self.rng.manual_seed(derived_seed)
                self.logger.warning(
                    f"checkpoint RNG world size ({len(rng_states)}) differs from current "
                    f"world size ({self.dist_mgr.world_size}); re-seeded RNG to {derived_seed}"
                )
        self.last_checkpoint_step = self.global_step

    def _load_resume(
        self,
        *,
        components: dict[str, CheckpointComponent] | None = None,
    ) -> dict[str, Any] | None:
        if components is None:
            components = self._checkpoint_components()
        resumed = self.checkpoint_manager.load_checkpoint(components=components)
        if resumed is None:
            return None

        path, training_state = resumed
        if training_state:
            self._restore_training_state(training_state)
        else:
            self.logger.warning(f"checkpoint at {path} has no training state")

        self.logger.info(f"checkpoint was loaded from {path}")
        return training_state


__all__ = ["BaseTrainer", "StepOutput"]

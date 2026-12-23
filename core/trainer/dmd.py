from __future__ import annotations

from abc import abstractmethod
from typing import Any

import torch
from torch import nn

from core.common import (
    EMA,
    CheckpointComponent,
    LRSchedulerManager,
    OptimizerManager,
)
from core.distributed import reset_fsdp_forward_state
from core.utils import autocast_context

from .base import BaseTrainer


class DMDTrainer(BaseTrainer):
    """Thin convenience trainer for 3-model Distribution Matching Distillation (DMD)."""

    def __init__(self, config: Any) -> None:
        super().__init__(config)
        self.encoder = None
        self.fake_score: nn.Module | None = None
        self.real_score: nn.Module | None = None
        self.fake_score_optimizer = None
        self.fake_score_lr_scheduler = None
        self.noise_scheduler = None

    def _setup_components(self) -> None:
        self._build_models()
        self._build_optimizers()
        self._build_lr_schedulers()
        self._build_noise_scheduler()
        self._build_ema()
        self._load_resume()
        self._build_dmd_state()

    def _build_models(self) -> None:
        self.encoder = self._build_encoder(self.config.encoder)
        generator_path = self.config.generator.checkpoint_path
        if not generator_path:
            raise ValueError(
                "generator.checkpoint_path is required to load pretrained base weights"
            )
        fake_score_path = self.config.fake_score_checkpoint_path or generator_path
        real_score_path = self.config.real_score_checkpoint_path or generator_path
        model_dtype = getattr(self.config.generator, "dtype", None)

        common_kwargs = {
            "meta_init": True,
            "dtype": model_dtype,
            "parallel": self.config.parallel,
            "pipeline_parallel_fn": self._apply_model_pipeline_parallel,
            "expert_parallel_fn": self._apply_model_expert_parallel,
            "tensor_parallel_fn": self._apply_model_tensor_parallel,
            "context_parallel_fn": self._apply_model_context_parallel,
            "strict_load": False,
        }
        self.generator = self.model_mgr.build(
            lambda: self._build_dit(self.config.generator),
            name="generator",
            trainable=True,
            lora=self.config.lora,
            pretrained_path=generator_path,
            **common_kwargs,
        )
        self.fake_score = self.model_mgr.build(
            lambda: self._build_dit(self.config.generator),
            name="fake_score",
            trainable=True,
            lora=self.config.fake_score_lora,
            pretrained_path=fake_score_path,
            **common_kwargs,
        )
        self.real_score = self.model_mgr.build(
            lambda: self._build_dit(self.config.generator),
            name="real_score",
            trainable=False,
            lora=None,
            pretrained_path=real_score_path,
            **common_kwargs,
        )
        self.logger.info(
            f"generator, fake_score and real_score are {type(self.generator).__name__}"
        )

    def _build_encoder(self, config: Any):
        return None

    @abstractmethod
    def _build_dit(self, config: Any) -> nn.Module:
        raise NotImplementedError

    def _build_optimizers(self) -> None:
        self.optimizer = OptimizerManager(self.config.optimizer).build(self.generator)
        self.fake_score_optimizer = OptimizerManager(self.config.fake_score_optimizer).build(
            self.fake_score
        )
        self.logger.info("generator parameter info:")
        self.logger.log_parameter_info(self.generator)
        self.logger.info("fake_score parameter info:")
        self.logger.log_parameter_info(self.fake_score)

    def _build_lr_schedulers(self) -> None:
        total_steps = self.config.training.steps
        gen_update_ratio = self.config.dmd.gen_update_ratio
        generator_steps = (total_steps + gen_update_ratio - 1) // gen_update_ratio
        self.lr_scheduler = LRSchedulerManager(self.config.lr_scheduler).build(
            self.optimizer,
            total_steps=generator_steps,
        )
        self.fake_score_lr_scheduler = LRSchedulerManager(
            self.config.fake_score_lr_scheduler
        ).build(
            self.fake_score_optimizer,
            total_steps=total_steps - generator_steps,
        )

    @abstractmethod
    def _build_noise_scheduler(self) -> None:
        raise NotImplementedError

    def _build_ema(self) -> None:
        if self.config.ema.enabled:
            self.ema = EMA(model=self.generator, config=self.config.ema)
        else:
            self.ema = None

    def _checkpoint_components(self) -> dict[str, CheckpointComponent]:
        return {
            "generator": CheckpointComponent(
                model=self.generator,
                optimizer=self.optimizer,
                ema=self.ema,
                trainable_only=self.config.lora.enabled,
            ),
            "fake_score": CheckpointComponent(
                model=self.fake_score,
                optimizer=self.fake_score_optimizer,
                trainable_only=self.config.fake_score_lora.enabled,
            ),
        }

    def _checkpoint_training_state(self, rng_states: list[Any]) -> dict[str, Any]:
        state = super()._checkpoint_training_state(rng_states)
        state["trainer"] = "dmd"
        if self.fake_score_lr_scheduler is not None:
            state["fake_score_lr_scheduler"] = self.fake_score_lr_scheduler.state_dict()
        return state

    def _restore_training_state(self, training_state: dict[str, Any]) -> None:
        super()._restore_training_state(training_state)
        fake_scheduler_state = training_state.get("fake_score_lr_scheduler")
        if fake_scheduler_state is not None and self.fake_score_lr_scheduler is not None:
            self.fake_score_lr_scheduler.load_state_dict(fake_scheduler_state)

    @abstractmethod
    def _build_dmd_state(self) -> None:
        raise NotImplementedError

    def _train_step(self) -> dict[str, float]:
        grad_accum_steps = self.config.training.grad_accum_steps
        train_generator = self.global_step % self.config.dmd.gen_update_ratio == 0
        active_model = self.generator if train_generator else self.fake_score
        active_optimizer = self.optimizer if train_generator else self.fake_score_optimizer
        active_scheduler = (
            self.lr_scheduler if train_generator else self.fake_score_lr_scheduler
        )
        active_ema = self.ema if train_generator else None
        metric_prefix = "gen" if train_generator else "fs"

        self.generator.train(train_generator)
        self.fake_score.train(not train_generator)
        self.real_score.eval()
        active_optimizer.zero_grad(set_to_none=True)
        micro_metrics: list[dict[str, Any]] = []

        for micro_step in range(grad_accum_steps):
            is_last = micro_step == grad_accum_steps - 1
            batch = self._prepare_batch(self.next_batch())
            with autocast_context(self.dist_mgr.device, self.config.training.autocast_dtype):
                loss, metrics = self._train_one_step(batch, train_generator=train_generator)
                self.backward_microstep(
                    loss,
                    model=active_model,
                    grad_accum_steps=grad_accum_steps,
                    sync_grad=is_last,
                )
            micro_metrics.append(metrics)

        if train_generator:
            reset_fsdp_forward_state(self.fake_score)
            reset_fsdp_forward_state(self.real_score)
        else:
            reset_fsdp_forward_state(self.generator)

        lr, grad_norm = self.optimizer_step(
            active_model,
            active_optimizer,
            active_scheduler,
            active_ema,
        )
        reduced = self.reduce_metrics(micro_metrics)
        reduced["dmd/train_generator"] = float(train_generator)
        reduced[f"optim/{metric_prefix}_lr"] = lr
        if grad_norm is not None:
            reduced[f"optim/{metric_prefix}_grad_norm"] = grad_norm.item()
        return reduced

    @abstractmethod
    def _train_one_step(
        self,
        batch: Any,
        *,
        train_generator: bool,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        raise NotImplementedError


__all__ = ["DMDTrainer"]

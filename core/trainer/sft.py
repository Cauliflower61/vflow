from __future__ import annotations

from abc import abstractmethod
from typing import Any

from torch import nn

from core.common import (
    EMA,
    CheckpointComponent,
    LRSchedulerManager,
    OptimizerManager,
)

from .base import BaseTrainer


class SFTTrainer(BaseTrainer):
    """Thin convenience trainer for standard single-generator supervised / flow-matching tasks."""

    def __init__(self, config: Any) -> None:
        super().__init__(config)
        self.encoder = None
        self.noise_scheduler = None

    def _setup_components(self) -> None:
        self._build_models()
        self._build_optimizers()
        self._build_lr_scheduler()
        self._build_noise_scheduler()
        self._build_ema()
        self._load_resume()

    def _build_models(self) -> None:
        encoder_cfg = getattr(self.config, "encoder", None)
        self.encoder = self._build_encoder(encoder_cfg)
        pretrained_path = self.config.generator.checkpoint_path
        if not pretrained_path:
            raise ValueError(
                "generator.checkpoint_path is required to load pretrained base weights"
            )
        self.generator = self.model_mgr.build(
            lambda: self._build_dit(self.config.generator),
            name="generator",
            meta_init=True,
            dtype=getattr(self.config.generator, "dtype", None),
            trainable=True,
            lora=getattr(self.config, "lora", None),
            parallel=self.config.parallel,
            pipeline_parallel_fn=self._apply_model_pipeline_parallel,
            expert_parallel_fn=self._apply_model_expert_parallel,
            tensor_parallel_fn=self._apply_model_tensor_parallel,
            context_parallel_fn=self._apply_model_context_parallel,
            pretrained_path=pretrained_path,
            strict_load=False,
        )
        self.logger.info(
            f"encoder type is {type(self.encoder).__name__}, "
            f"generator type is {type(self.generator).__name__}"
        )

    def _build_encoder(self, config: Any):
        """Return an optional frozen encoder on the training device."""
        return None

    @abstractmethod
    def _build_dit(self, config: Any) -> nn.Module:
        """Construct the primary model (caller controls the initialization device)."""
        raise NotImplementedError

    def _build_optimizers(self) -> None:
        self.optimizer = OptimizerManager(self.config.optimizer).build(self.generator)
        self.logger.log_parameter_info(self.generator)

    def _build_lr_scheduler(self) -> None:
        self.lr_scheduler = LRSchedulerManager(self.config.lr_scheduler).build(
            self.optimizer,
            total_steps=self.config.training.steps,
        )

    def _build_noise_scheduler(self) -> None:
        """Build an optional noise scheduler required by diffusion/flow tasks."""
        self.noise_scheduler = None

    def _build_ema(self) -> None:
        if self.config.ema.enabled:
            self.ema = EMA(model=self.generator, config=self.config.ema)
        else:
            self.ema = None

    def _checkpoint_components(self) -> dict[str, CheckpointComponent]:
        lora_cfg = getattr(self.config, "lora", None)
        trainable_only = bool(lora_cfg is not None and lora_cfg.enabled)
        return {
            "generator": CheckpointComponent(
                model=self.generator,
                optimizer=self.optimizer,
                ema=self.ema,
                trainable_only=trainable_only,
            ),
        }


__all__ = ["SFTTrainer"]

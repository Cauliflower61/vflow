from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal

# ---------------------------------------------------------------------------
# Training & Runtime
# ---------------------------------------------------------------------------


@dataclass(kw_only=True, slots=True)
class TrainingConfig:
    seed: int = 42
    steps: int = 100000
    grad_accum_steps: int = 1
    autocast_dtype: Literal["bfloat16", "float16"] | None = None
    matmul_precision: Literal["highest", "high", "medium"] = "high"
    max_grad_norm: float | None = 1.0

    def __post_init__(self) -> None:
        if self.steps <= 0:
            raise ValueError("training.steps must be positive")
        if self.grad_accum_steps <= 0:
            raise ValueError("training.grad_accum_steps must be positive")
        if self.max_grad_norm is not None and self.max_grad_norm <= 0:
            raise ValueError("training.max_grad_norm must be positive when set")


@dataclass(kw_only=True, slots=True)
class ValidationConfig:
    enabled: bool = False
    interval: int = 1000
    max_batches: int | None = None
    use_ema: bool = True
    metrics_file: str = "val_metrics.jsonl"

    def __post_init__(self) -> None:
        if self.enabled and self.interval <= 0:
            raise ValueError("validation.interval must be positive when validation is enabled")
        if self.max_batches is not None and self.max_batches <= 0:
            raise ValueError("validation.max_batches must be positive when set")


@dataclass(kw_only=True, slots=True)
class LoggingConfig:
    log_interval: int = 1
    log_dir: str = "logs"
    log_file: str = "train.log"
    use_tensorboard: bool = True

    def __post_init__(self) -> None:
        if self.log_interval <= 0:
            raise ValueError("logging.log_interval must be positive")


@dataclass(kw_only=True, slots=True)
class CheckpointConfig:
    save_enabled: bool = True
    directory: str = "checkpoints"
    interval: int = 1000
    keep_latest: int = 10
    resume: str | None = None
    load_batch_size: int = 32

    def __post_init__(self) -> None:
        if self.save_enabled and self.interval <= 0:
            raise ValueError("checkpoint.interval must be positive when save_enabled is True")
        if self.keep_latest < 0:
            raise ValueError("checkpoint.keep_latest must be non-negative")
        if self.load_batch_size <= 0:
            raise ValueError("checkpoint.load_batch_size must be positive")


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------


@dataclass(kw_only=True, slots=True)
class DataLoaderConfig:
    batch_size: int = 1
    num_workers: int = 4
    prefetch_factor: int = 2
    shuffle: bool = True
    pin_memory: bool = True
    drop_last: bool = True

    def __post_init__(self) -> None:
        if self.batch_size <= 0:
            raise ValueError("dataloader.batch_size must be positive")
        if self.num_workers < 0:
            raise ValueError("dataloader.num_workers must be non-negative")
        if self.num_workers > 0 and self.prefetch_factor <= 0:
            raise ValueError("dataloader.prefetch_factor must be positive when num_workers > 0")


# ---------------------------------------------------------------------------
# Optimization & Finetuning
# ---------------------------------------------------------------------------


@dataclass(kw_only=True, slots=True)
class OptimizerConfig:
    type: Literal["adamw"] = "adamw"
    lr: float = 1e-4
    betas: tuple[float, float] = (0.9, 0.999)
    eps: float = 1e-8
    weight_decay: float = 0.01
    no_decay_norm_and_bias: bool = True
    # Pairs of (parameter_name_regex, lr_multiplier).
    lr_scales: tuple[tuple[str, float], ...] = ()

    def __post_init__(self) -> None:
        if self.lr <= 0:
            raise ValueError("optimizer.lr must be positive")
        if self.weight_decay < 0:
            raise ValueError("optimizer.weight_decay must be non-negative")


@dataclass(kw_only=True, slots=True)
class LRSchedulerConfig:
    """Phase lengths are measured in optimizer updates."""

    warmup_steps: int = 0
    decay_steps: int = 0
    decay_type: Literal["linear", "cosine"] = "cosine"
    min_lr_ratio: float = 0.1

    def __post_init__(self) -> None:
        if self.warmup_steps < 0 or self.decay_steps < 0:
            raise ValueError("lr_scheduler.warmup_steps and decay_steps must be non-negative")
        if not 0.0 <= self.min_lr_ratio <= 1.0:
            raise ValueError("lr_scheduler.min_lr_ratio must be in [0, 1]")


@dataclass(kw_only=True, slots=True)
class EMAConfig:
    enabled: bool = False
    decay: float = 0.9999
    warmup: Literal["none", "power", "linear_rational"] = "power"
    power_gamma: float = 7.0
    cpu_offload: bool = False

    def __post_init__(self) -> None:
        if not 0.0 <= self.decay < 1.0:
            raise ValueError("ema.decay must be in [0, 1)")
        if self.power_gamma < 0.0:
            raise ValueError("ema.power_gamma must be non-negative")


@dataclass(kw_only=True, slots=True)
class LoRAConfig:
    enabled: bool = False
    rank: int = 16
    alpha: float = 16.0
    dropout: float = 0.0
    # Strings are PEFT regexes; tuples match module names or suffixes.
    target_modules: str | tuple[str, ...] = ()
    # Submodule/parameter suffixes kept trainable alongside LoRA adapters.
    extra_trainable_modules: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.rank <= 0:
            raise ValueError("lora.rank must be positive")
        if self.alpha <= 0:
            raise ValueError("lora.alpha must be positive")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("lora.dropout must be in [0, 1)")


# ---------------------------------------------------------------------------
# Distributed & Parallelism
# ---------------------------------------------------------------------------


@dataclass(kw_only=True, slots=True)
class DistributedConfig:
    """Logical parallelism degrees. dp_shard=-1 derives from world_size."""

    pp: int = 1
    dp_replicate: int = 1
    dp_shard: int = -1
    cp: int = 1
    tp: int = 1
    ep: int = 1

    def __post_init__(self) -> None:
        if (
            self.pp <= 0
            or self.dp_replicate <= 0
            or self.cp <= 0
            or self.tp <= 0
            or self.ep <= 0
        ):
            raise ValueError("pp, dp_replicate, cp, tp, and ep must be positive")
        if self.dp_shard == 0 or self.dp_shard < -1:
            raise ValueError("dp_shard must be -1 or a positive integer")

    def resolve_dp_shard(self, world_size: int = 1) -> int:
        """Resolve dp_shard=-1 to world_size // (pp * dp_replicate * cp * tp) and validate EP."""
        denominator = self.pp * self.dp_replicate * self.cp * self.tp
        resolved = self.dp_shard if self.dp_shard != -1 else world_size // denominator
        if resolved <= 0 or denominator * resolved != world_size:
            raise ValueError("distributed parallel degrees must multiply to world_size")
        if (resolved * self.cp) % self.ep != 0:
            raise ValueError(
                f"distributed.ep ({self.ep}) must divide dp_shard * cp ({resolved * self.cp})"
            )
        return resolved


@dataclass(kw_only=True, slots=True)
class FSDPConfig:
    enabled: bool = True
    module_names: tuple[str, ...] = ()
    expert_module_names: tuple[str, ...] = ()
    keep_in_fp32_modules: tuple[str, ...] = ()
    param_dtype: Literal["float32", "bfloat16", "float16"] | None = "bfloat16"
    reduce_dtype: Literal["float32", "bfloat16", "float16"] = "float32"
    cast_forward_inputs: bool = True
    reshard_after_forward: bool = True
    cpu_offload: bool = False


@dataclass(kw_only=True, slots=True)
class ActivationCheckpointConfig:
    enabled: bool = True
    module_names: tuple[str, ...] = ()
    preserve_rng_state: bool = True


@dataclass(kw_only=True, slots=True)
class CompilationConfig:
    enabled: bool = False
    module_names: tuple[str, ...] = ()
    backend: str = "inductor"
    fullgraph: bool = False


@dataclass(kw_only=True, slots=True)
class PPConfig:
    """Pipeline parallelism schedule configuration (PyTorch native pipelining)."""

    enabled: bool = False
    schedule: Literal[
        "1f1b",
        "gpipe",
        "interleaved_1f1b",
        "looped_bfs",
        "zbv_zero_bubble",
        "dualpipe_v",
    ] = "1f1b"
    num_microbatches: int = 1
    stages_per_rank: int = 1
    scale_grads: bool = True

    def __post_init__(self) -> None:
        if self.num_microbatches <= 0:
            raise ValueError("pipeline.num_microbatches must be positive")
        if self.stages_per_rank <= 0:
            raise ValueError("pipeline.stages_per_rank must be positive")
        if self.schedule in ("1f1b", "gpipe") and self.stages_per_rank != 1:
            raise ValueError(
                f"pipeline.schedule={self.schedule!r} requires stages_per_rank == 1"
            )
        if self.schedule in ("zbv_zero_bubble", "dualpipe_v") and self.stages_per_rank != 2:
            raise ValueError(
                f"pipeline.schedule={self.schedule!r} requires stages_per_rank == 2"
            )


@dataclass(kw_only=True, slots=True)
class TPConfig:
    """Tensor parallelism configuration (PyTorch native DTensor TP)."""

    enabled: bool = False
    enable_sequence_parallel: bool = False
    enable_async_tp: bool = False


@dataclass(kw_only=True, slots=True)
class ParallelConfig:
    fsdp: FSDPConfig = field(default_factory=FSDPConfig)
    activation_checkpoint: ActivationCheckpointConfig = field(
        default_factory=ActivationCheckpointConfig
    )
    compilation: CompilationConfig = field(default_factory=CompilationConfig)
    pipeline: PPConfig = field(default_factory=PPConfig)
    tensor_parallel: TPConfig = field(default_factory=TPConfig)


# ---------------------------------------------------------------------------
# Reinforcement Learning
# ---------------------------------------------------------------------------


@dataclass(kw_only=True, slots=True)
class GRPOConfig:
    """Group Relative Policy Optimization (GRPO / Flow-GRPO) configuration."""

    group_size: int = 8
    ppo_epochs: int = 1
    clip_eps: float = 0.2
    clip_eps_high: float | None = None
    kl_coef: float = 0.0
    adv_norm: Literal["group", "global", "none"] = "global"
    adv_eps: float = 1e-6
    adv_clip: float | None = 5.0
    use_lora_reference: bool = True

    def __post_init__(self) -> None:
        if self.group_size < 2:
            raise ValueError("grpo.group_size must be at least 2")
        if self.ppo_epochs <= 0:
            raise ValueError("grpo.ppo_epochs must be positive")
        if self.clip_eps <= 0:
            raise ValueError("grpo.clip_eps must be positive")
        if self.clip_eps_high is not None and self.clip_eps_high <= 0:
            raise ValueError("grpo.clip_eps_high must be positive when set")
        if self.kl_coef < 0:
            raise ValueError("grpo.kl_coef must be non-negative")
        if self.adv_clip is not None and self.adv_clip <= 0:
            raise ValueError("grpo.adv_clip must be positive when set")


@dataclass(kw_only=True, slots=True)
class NFTConfig:
    """DiffusionNFT reinforcement learning configuration."""

    group_size: int = 8
    num_timesteps: int = 1
    beta: float = 0.1
    adv_norm: Literal["group", "global", "none"] = "global"
    adv_eps: float = 1e-6
    adv_clip: float = 5.0
    ref_coef: float = 0.0
    use_lora_reference: bool = True

    def __post_init__(self) -> None:
        if self.group_size < 2:
            raise ValueError("nft.group_size must be at least 2")
        if self.num_timesteps <= 0:
            raise ValueError("nft.num_timesteps must be positive")
        if not math.isfinite(self.beta) or self.beta <= 0:
            raise ValueError("nft.beta must be finite and positive")
        if not math.isfinite(self.adv_eps) or self.adv_eps <= 0:
            raise ValueError("nft.adv_eps must be finite and positive")
        if not math.isfinite(self.adv_clip) or self.adv_clip <= 0:
            raise ValueError("nft.adv_clip must be finite and positive")
        if not math.isfinite(self.ref_coef) or self.ref_coef < 0:
            raise ValueError("nft.ref_coef must be finite and non-negative")


__all__ = [
    "ActivationCheckpointConfig",
    "CheckpointConfig",
    "CompilationConfig",
    "DataLoaderConfig",
    "DistributedConfig",
    "EMAConfig",
    "FSDPConfig",
    "GRPOConfig",
    "LRSchedulerConfig",
    "LoRAConfig",
    "LoggingConfig",
    "NFTConfig",
    "OptimizerConfig",
    "ParallelConfig",
    "PPConfig",
    "TPConfig",
    "TrainingConfig",
    "ValidationConfig",
]

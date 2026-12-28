from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from core.config import (
    ActivationCheckpointConfig,
    CheckpointConfig,
    DataLoaderConfig,
    DistributedConfig,
    EMAConfig,
    FSDPConfig,
    GRPOConfig,
    LoggingConfig,
    LoRAConfig,
    LRSchedulerConfig,
    OptimizerConfig,
    ParallelConfig,
    TrainingConfig,
    ValidationConfig,
)

DEFAULT_NEGATIVE_PROMPT = (
    "[Shot 1] low quality, worst quality, blurry, pixelated, jpeg artifacts, low resolution, "
    "unstable color, color flicker, underexposed, overexposed, flickering, jittery, "
    "motion blur, temporal inconsistency, warping, morphing, incoherent motion, distorted"
)


@dataclass(kw_only=True, slots=True)
class LingBotModelConfig:
    """Pure white-box architecture config for LingBot-Video (MoE & Dense)."""

    checkpoint_path: str = ""
    dtype: str | None = "bfloat16"
    patch_size: tuple[int, int, int] = (1, 2, 2)
    in_channels: int = 16
    out_channels: int = 16
    hidden_size: int = 2048
    num_attention_heads: int = 16
    depth: int = 48
    intermediate_size: int = 6144
    text_dim: int = 2560
    freq_dim: int = 256
    norm_eps: float = 1e-6
    rope_theta: float = 256.0
    axes_dims: tuple[int, int, int] = (32, 48, 48)
    axes_lens: tuple[int, int, int] = (4096, 512, 512)
    qkv_bias: bool = False
    out_bias: bool = True
    patch_embed_bias: bool = True
    timestep_mlp_bias: bool = True

    # MoE parameters (num_experts == 0 builds a Dense DiT)
    num_experts: int = 128
    num_experts_per_tok: int = 8
    moe_intermediate_size: int = 768
    decoder_sparse_step: int = 1
    mlp_only_layers: tuple[int, ...] = ()
    n_shared_experts: int | None = 1
    score_func: str = "sigmoid"
    norm_topk_prob: bool = True
    n_group: int | None = 4
    topk_group: int | None = 2
    routed_scaling_factor: float = 2.5

    def is_moe_layer(self, layer_idx: int) -> bool:
        return (
            self.num_experts > 0
            and layer_idx not in self.mlp_only_layers
            and (layer_idx + 1) % self.decoder_sparse_step == 0
        )

    def expert_module_names(self) -> tuple[str, ...]:
        return tuple(
            f"blocks.{idx}.ffn.experts"
            for idx in range(self.depth)
            if self.is_moe_layer(idx)
        )

    def fp32_module_names(self) -> tuple[str, ...]:
        """Submodules kept in FP32 (time/AdaLN modulation + all MoE routers)."""
        names: list[str] = ["time_embedder", "time_modulation", "norm_out_modulation"]
        for idx in range(self.depth):
            if self.is_moe_layer(idx):
                names.append(f"blocks.{idx}.ffn.router")
        return tuple(names)


def create_lingbot_30b_moe_config(checkpoint_path: str = "") -> LingBotModelConfig:
    """Official LingBot-Video-MoE-30B-A3B preset (48 layers, 128 experts, top-8)."""
    return LingBotModelConfig(checkpoint_path=checkpoint_path)


def create_lingbot_1_3b_dense_config(checkpoint_path: str = "") -> LingBotModelConfig:
    """Official LingBot-Video-Dense-1.3B preset (24 layers, dense SwiGLU)."""
    return LingBotModelConfig(
        checkpoint_path=checkpoint_path,
        depth=24,
        num_experts=0,
        n_shared_experts=None,
        n_group=None,
        topk_group=None,
        routed_scaling_factor=1.0,
    )


@dataclass(kw_only=True, slots=True)
class LingBotEncoderConfig:
    """Frozen online encoders for LingBot-Video (Qwen3-VL text encoder + WanVAE)."""

    model_dir: str = ""
    vae_path: str = ""
    text_encoder_path: str = ""
    processor_path: str = ""
    load_vae: bool = True
    load_text_encoder: bool = True
    text_dtype: str = "bfloat16"
    vae_dtype: str = "bfloat16"
    text_fsdp_shard_size: int = 0  # 0=intra-node, 1=disabled, -1=full-world, >1=explicit dp_shard
    max_sequence_length: int = 37698
    hidden_state_skip_layer: int = 0

    @property
    def resolved_vae_path(self) -> str:
        if self.vae_path:
            return self.vae_path
        return str(Path(self.model_dir) / "vae") if self.model_dir else ""

    @property
    def resolved_text_encoder_path(self) -> str:
        if self.text_encoder_path:
            return self.text_encoder_path
        return str(Path(self.model_dir) / "text_encoder") if self.model_dir else ""

    @property
    def resolved_processor_path(self) -> str:
        if self.processor_path:
            return self.processor_path
        return str(Path(self.model_dir) / "processor") if self.model_dir else ""

    @property
    def enabled(self) -> bool:
        return bool(
            (self.load_vae and self.resolved_vae_path)
            or (self.load_text_encoder and self.resolved_text_encoder_path)
        )


@dataclass(kw_only=True, slots=True)
class LingBotDatasetConfig:
    """Online raw video + prompt dataset config aligned with LingBot-Video specs.

    Defaults match 832x480, 24 fps, 73 frames (4n+1, 3.0s).
    Supports ``.parquet`` (file or directory), ``.json``, and ``.jsonl`` manifests.
    """

    path: str = ""
    height: int = 480
    width: int = 832
    num_frames: int = 73
    fps: float = 24.0
    max_skip_attempts: int = 8

    def __post_init__(self) -> None:
        if self.height % 16 != 0 or self.width % 16 != 0:
            raise ValueError(
                f"height ({self.height}) and width ({self.width}) must be multiples of 16"
            )
        if self.num_frames != 1 and (self.num_frames - 1) % 4 != 0:
            raise ValueError(f"num_frames must be 1 or 4n+1, got {self.num_frames}")
        if self.fps <= 0:
            raise ValueError(f"fps must be positive, got {self.fps}")


@dataclass(kw_only=True, slots=True)
class LingBotNoiseSchedulerConfig:
    """Flow-Matching noise schedule config for LingBot-Video."""

    num_train_timesteps: float = 1000.0
    shift: float = 5.0
    timestep_sampling: Literal["logit_normal", "uniform"] = "logit_normal"
    logit_mean: float = 0.0
    logit_std: float = 1.0


@dataclass(kw_only=True, slots=True)
class LingBotSFTConfig:
    """End-to-end Flow-Matching SFT config for LingBot-Video (MoE 30B-A3B / Dense 1.3B)."""

    generator: LingBotModelConfig = field(default_factory=create_lingbot_30b_moe_config)
    encoder: LingBotEncoderConfig = field(default_factory=LingBotEncoderConfig)
    dataset: LingBotDatasetConfig = field(default_factory=LingBotDatasetConfig)
    noise_scheduler: LingBotNoiseSchedulerConfig = field(
        default_factory=LingBotNoiseSchedulerConfig
    )
    training: TrainingConfig = field(
        default_factory=lambda: TrainingConfig(
            steps=5000,
            grad_accum_steps=4,
            autocast_dtype=None,
            max_grad_norm=1.0,
        )
    )
    validation: ValidationConfig = field(default_factory=ValidationConfig)
    dataloader: DataLoaderConfig = field(
        default_factory=lambda: DataLoaderConfig(batch_size=1, num_workers=2)
    )
    optimizer: OptimizerConfig = field(
        default_factory=lambda: OptimizerConfig(
            lr=1e-5,
            weight_decay=0.01,
            no_decay_norm_and_bias=True,
        )
    )
    lr_scheduler: LRSchedulerConfig = field(
        default_factory=lambda: LRSchedulerConfig(warmup_steps=100, decay_steps=1000)
    )
    ema: EMAConfig = field(default_factory=lambda: EMAConfig(enabled=False))
    lora: LoRAConfig = field(default_factory=LoRAConfig)
    distributed: DistributedConfig = field(
        default_factory=lambda: DistributedConfig(dp_shard=-1, ep=8)
    )
    parallel: ParallelConfig = field(
        default_factory=lambda: ParallelConfig(
            fsdp=FSDPConfig(
                enabled=True,
                module_names=("blocks",),
                keep_in_fp32_modules=(),
                param_dtype="bfloat16",
                reduce_dtype="float32",
                cast_forward_inputs=False,
            ),
            activation_checkpoint=ActivationCheckpointConfig(
                enabled=True, module_names=("blocks",)
            ),
        )
    )
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    checkpoint: CheckpointConfig = field(
        default_factory=lambda: CheckpointConfig(interval=500, load_batch_size=16)
    )
    prompt_dropout_prob: float = 0.1
    negative_prompt: str = DEFAULT_NEGATIVE_PROMPT
    router_bias_update_speed: float = 1e-3

    def __post_init__(self) -> None:
        if not 0.0 <= self.prompt_dropout_prob <= 1.0:
            raise ValueError(
                f"prompt_dropout_prob must be in [0, 1], got {self.prompt_dropout_prob}"
            )
        if self.router_bias_update_speed < 0.0:
            raise ValueError(
                f"router_bias_update_speed must be >= 0, got {self.router_bias_update_speed}"
            )
        if not self.generator.checkpoint_path and self.encoder.model_dir:
            self.generator.checkpoint_path = str(Path(self.encoder.model_dir) / "transformer")
        if not self.parallel.fsdp.expert_module_names and self.generator.num_experts > 0:
            self.parallel.fsdp.expert_module_names = self.generator.expert_module_names()
        if not self.parallel.fsdp.keep_in_fp32_modules:
            self.parallel.fsdp.keep_in_fp32_modules = self.generator.fp32_module_names()


@dataclass(kw_only=True, slots=True)
class LingBotRewardConfig:
    """VideoReward (KwaiVGI/VideoAlign) multi-dimensional video reward model config."""

    checkpoint_path: str = ""
    base_model_path: str = ""
    dtype: str = "bfloat16"
    vq_weight: float = 1.0
    mq_weight: float = 1.0
    ta_weight: float = 1.0
    use_norm: bool = True
    fps: float = 2.0
    max_frame_pixels: int = 200704

    @property
    def enabled(self) -> bool:
        return bool(self.checkpoint_path)


@dataclass(kw_only=True, slots=True)
class LingBotGRPOConfig(LingBotSFTConfig):
    """Flow-GRPO reinforcement learning config for LingBot-Video."""

    grpo: GRPOConfig = field(
        default_factory=lambda: GRPOConfig(
            group_size=4,
            ppo_epochs=1,
            clip_eps=0.2,
            kl_coef=0.02,
            use_lora_reference=True,
        )
    )
    lora: LoRAConfig = field(
        default_factory=lambda: LoRAConfig(
            enabled=True,
            rank=16,
            alpha=16.0,
            target_modules=("to_q", "to_k", "to_v", "to_out"),
        )
    )
    reward: LingBotRewardConfig = field(default_factory=LingBotRewardConfig)
    num_inference_steps: int = 8
    noise_level: float = 0.7
    timestep_fraction: float = 0.6
    guidance_scale: float = 1.0
    share_init_noise: bool = True
    sde_only_selected: bool = True
    router_bias_update_speed: float = 0.0

    def __post_init__(self) -> None:
        LingBotSFTConfig.__post_init__(self)
        if self.dataloader.batch_size != 1:
            raise ValueError(
                f"LingBotGRPOTrainer requires dataloader.batch_size == 1, "
                f"got {self.dataloader.batch_size}"
            )
        if self.num_inference_steps < 2:
            raise ValueError(
                f"num_inference_steps must be >= 2 for Flow-GRPO, got {self.num_inference_steps}"
            )
        if not 0.0 < self.timestep_fraction <= 1.0:
            raise ValueError(
                f"timestep_fraction must be in (0, 1], got {self.timestep_fraction}"
            )
        if self.guidance_scale < 1.0:
            raise ValueError(f"guidance_scale must be >= 1.0, got {self.guidance_scale}")


__all__ = [
    "DEFAULT_NEGATIVE_PROMPT",
    "LingBotDatasetConfig",
    "LingBotEncoderConfig",
    "LingBotGRPOConfig",
    "LingBotModelConfig",
    "LingBotNoiseSchedulerConfig",
    "LingBotRewardConfig",
    "LingBotSFTConfig",
    "create_lingbot_1_3b_dense_config",
    "create_lingbot_30b_moe_config",
]

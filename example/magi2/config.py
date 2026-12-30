from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from core.config import (
    ActivationCheckpointConfig,
    CheckpointConfig,
    CompilationConfig,
    DataLoaderConfig,
    DistributedConfig,
    EMAConfig,
    FSDPConfig,
    LoggingConfig,
    LoRAConfig,
    LRSchedulerConfig,
    OptimizerConfig,
    ParallelConfig,
    TrainingConfig,
    ValidationConfig,
)


@dataclass(kw_only=True, slots=True)
class Magi2ModelConfig:
    """Pure white-box architecture config for MAGI-2 (482B Multi-Head MoE audio-video DiT)."""

    path: str = ""
    checkpoint_path: str = ""
    dtype: Literal["bfloat16", "float32"] = "bfloat16"
    attention_backend: Literal["auto", "flash", "sdpa"] = "auto"

    num_layers: int = 40
    hidden_size: int = 6144
    head_dim: int = 128
    num_heads_q: int = 64
    num_heads_kv: int = 8
    video_in_channels: int = 48
    audio_in_channels: int = 64
    text_in_channels: int = 5120
    intermediate_size: int = 16384
    mm_layers: tuple[int, ...] = (0, 1, 38, 39)
    use_multimodal_rope: bool = True

    # Manifold-Constrained Hyper-Connections (mHC)
    num_stream: int = 4

    # Multi-Head Latent MoE
    num_experts: int = 256
    top_k: int = 8
    route_scale: float = 5.16
    moe_num_heads: int = 16
    moe_layers: tuple[int, ...] = tuple(range(2, 38))
    expert_intermediate_size: int = 2048
    shared_expert_intermediate_size: int = 2048
    modality_specific_expert_intermediate_size: int = 2048
    split_merge_intermediate_size: int | None = 8192

    # Sinusoidal diffusion-time feature width written into the leading channels of hidden states
    time_channel_dim: int = 64

    def __post_init__(self) -> None:
        if not self.checkpoint_path and self.path:
            base_dir = Path(self.path) / "base"
            self.checkpoint_path = str(base_dir) if base_dir.is_dir() else self.path
        if self.num_heads_q % self.num_heads_kv != 0:
            raise ValueError(
                f"num_heads_q ({self.num_heads_q}) must be divisible by "
                f"num_heads_kv ({self.num_heads_kv})"
            )
        if self.num_stream <= 0:
            raise ValueError(f"num_stream must be positive, got {self.num_stream}")
        if self.moe_layers:
            moe_width = self.split_merge_intermediate_size or self.hidden_size
            if moe_width % self.moe_num_heads != 0:
                raise ValueError(
                    f"MoE width ({moe_width}) must be divisible by "
                    f"moe_num_heads ({self.moe_num_heads})"
                )
            if self.top_k <= 0 or self.top_k > self.num_experts:
                raise ValueError(
                    f"top_k ({self.top_k}) must be in [1, num_experts={self.num_experts}]"
                )

    def is_moe_layer(self, layer_idx: int) -> bool:
        return layer_idx in self.moe_layers

    def is_mm_layer(self, layer_idx: int) -> bool:
        return layer_idx in self.mm_layers

    def expert_module_names(self) -> tuple[str, ...]:
        """Routed Multi-Head MoE expert modules sharded on ``ep_mesh`` / ``expert_fsdp_mesh``."""
        return tuple(
            f"block.layers.{idx}.mlp.moe_mlp.experts"
            for idx in range(self.num_layers)
            if self.is_moe_layer(idx)
        )

    def fp32_module_names(self) -> tuple[str, ...]:
        """Precision-sensitive modules kept in FP32 under FSDP2 MixedPrecisionPolicy.

        Includes input/output adapters, mHC stream mixers, attention output gates, and all
        MoE routers (never includes Q/K/pre RMSNorms whose outputs feed bf16 linear/SDPA ops).
        """
        names: list[str] = ["pre_adapter", "post_adapter"]
        for idx in range(self.num_layers):
            names.append(f"block.layers.{idx}.mhc_attn")
            names.append(f"block.layers.{idx}.mhc_mlp")
            names.append(f"block.layers.{idx}.attention.linear_g")
            if self.is_moe_layer(idx):
                names.append(f"block.layers.{idx}.mlp.moe_mlp.router")
        return tuple(names)


def create_magi2_482b_config(checkpoint_path: str = "") -> Magi2ModelConfig:
    """Official MAGI-2 flagship 482B (27B active) Multi-Head MoE preset."""
    return Magi2ModelConfig(checkpoint_path=checkpoint_path)


def create_magi2_debug_config(checkpoint_path: str = "") -> Magi2ModelConfig:
    """Small 4-layer MAGI-2 preset for fast CPU/multi-rank unit testing and numerical alignment."""
    return Magi2ModelConfig(
        checkpoint_path=checkpoint_path,
        num_layers=4,
        hidden_size=128,
        head_dim=32,
        num_heads_q=4,
        num_heads_kv=2,
        video_in_channels=48,
        audio_in_channels=64,
        text_in_channels=128,
        intermediate_size=256,
        mm_layers=(0, 3),
        use_multimodal_rope=True,
        num_stream=4,
        num_experts=8,
        top_k=2,
        route_scale=5.16,
        moe_num_heads=4,
        moe_layers=(1, 2),
        expert_intermediate_size=64,
        shared_expert_intermediate_size=64,
        modality_specific_expert_intermediate_size=64,
        split_merge_intermediate_size=128,
        time_channel_dim=64,
    )


@dataclass(kw_only=True, slots=True)
class Magi2EncoderConfig:
    """Frozen online encoders for MAGI-2 (Qwen3.5-27B + Wan2.2 Video VAE + EAR-VAE Audio VAE)."""

    model_dir: str = ""
    text_encoder_path: str = ""
    vae_path: str = ""
    audio_vae_path: str = ""
    audio_latent_stats_path: str = ""
    load_text_encoder: bool = True
    load_video_vae: bool = True
    load_audio_vae: bool = True
    text_dtype: str = "bfloat16"
    vae_dtype: str = "float32"
    text_fsdp_shard_size: int = 0  # 0=intra-node, 1=disabled, -1=full-world, >1=explicit dp_shard
    offload_text_encoder: bool = False

    @property
    def resolved_text_encoder_path(self) -> str:
        if self.text_encoder_path:
            return self.text_encoder_path
        return str(Path(self.model_dir) / "text_encoder") if self.model_dir else ""

    @property
    def resolved_vae_path(self) -> str:
        if self.vae_path:
            return self.vae_path
        return str(Path(self.model_dir) / "vae" / "Wan2.2_VAE.pth") if self.model_dir else ""

    @property
    def resolved_audio_vae_path(self) -> str:
        if self.audio_vae_path:
            return self.audio_vae_path
        return str(Path(self.model_dir) / "ear_vae") if self.model_dir else ""

    @property
    def resolved_audio_latent_stats_path(self) -> str:
        if self.audio_latent_stats_path:
            return self.audio_latent_stats_path
        if self.model_dir:
            return str(Path(self.model_dir) / "base" / "audio_latent_stats.safetensors")
        return ""

    @property
    def enabled(self) -> bool:
        return bool(
            (self.load_text_encoder and self.resolved_text_encoder_path)
            or (self.load_video_vae and self.resolved_vae_path)
            or (self.load_audio_vae and self.resolved_audio_vae_path)
        )


@dataclass(kw_only=True, slots=True)
class Magi2DatasetConfig:
    """Dataset config for MAGI-2 SFT (raw video/audio manifests or pre-extracted ``*.pt`` latents).

    Defaults match MAGI-2 540p 16:9 (896x512), 25 fps, 49 frames (4n+1, ~2.0s).
    """

    path: str = ""
    format: Literal["auto", "video", "latent"] = "auto"
    height: int = 512
    width: int = 896
    num_frames: int = 49
    fps: float = 25.0
    audio_sample_rate: int = 44100
    load_audio: bool = True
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
        if self.audio_sample_rate <= 0:
            raise ValueError(
                f"audio_sample_rate must be positive, got {self.audio_sample_rate}"
            )


@dataclass(kw_only=True, slots=True)
class Magi2NoiseSchedulerConfig:
    """Shifted Flow-Matching noise schedule config for MAGI-2 (video shift=7.0, audio shift=3.0)."""

    video_shift: float = 7.0
    audio_shift: float = 3.0
    timestep_sampling: Literal["logit_normal", "uniform"] = "logit_normal"
    logit_mean: float = 0.0
    logit_std: float = 1.0

    def __post_init__(self) -> None:
        if self.video_shift <= 0 or self.audio_shift <= 0:
            raise ValueError(
                f"video_shift ({self.video_shift}) and audio_shift ({self.audio_shift}) "
                f"must be positive"
            )


@dataclass(kw_only=True, slots=True)
class Magi2SFTConfig:
    """End-to-end joint Audio-Video Flow-Matching SFT config for MAGI-2."""

    generator: Magi2ModelConfig = field(default_factory=create_magi2_482b_config)
    encoder: Magi2EncoderConfig = field(default_factory=Magi2EncoderConfig)
    dataset: Magi2DatasetConfig = field(default_factory=Magi2DatasetConfig)
    noise_scheduler: Magi2NoiseSchedulerConfig = field(
        default_factory=Magi2NoiseSchedulerConfig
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
                module_names=("block.layers",),
                keep_in_fp32_modules=(),
                param_dtype="bfloat16",
                reduce_dtype="float32",
                cast_forward_inputs=False,
            ),
            activation_checkpoint=ActivationCheckpointConfig(
                enabled=True,
                module_names=("block.layers",),
            ),
            compilation=CompilationConfig(module_names=("block.layers",)),
        )
    )
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    checkpoint: CheckpointConfig = field(
        default_factory=lambda: CheckpointConfig(interval=500, load_batch_size=8)
    )
    train_audio: bool = True
    audio_loss_weight: float = 1.0
    router_bias_update_speed: float = 1e-3
    vae_temporal_stride: int = 4
    audio_latent_fps: float = 44100.0 / 1024.0
    time_pos_fps: float = 5.0

    def __post_init__(self) -> None:
        if self.dataloader.batch_size != 1:
            raise ValueError(
                f"Magi2SFTTrainer requires dataloader.batch_size == 1, "
                f"got {self.dataloader.batch_size}"
            )
        if self.audio_loss_weight < 0.0:
            raise ValueError(
                f"audio_loss_weight must be >= 0, got {self.audio_loss_weight}"
            )
        if self.router_bias_update_speed < 0.0:
            raise ValueError(
                f"router_bias_update_speed must be >= 0, got {self.router_bias_update_speed}"
            )
        if not self.encoder.model_dir and self.generator.path:
            self.encoder.model_dir = self.generator.path
        if not self.generator.checkpoint_path and self.encoder.model_dir:
            base_dir = Path(self.encoder.model_dir) / "base"
            self.generator.checkpoint_path = (
                str(base_dir) if base_dir.is_dir() else self.encoder.model_dir
            )
        if not self.parallel.fsdp.expert_module_names and self.generator.moe_layers:
            self.parallel.fsdp.expert_module_names = self.generator.expert_module_names()
        if not self.parallel.fsdp.keep_in_fp32_modules:
            self.parallel.fsdp.keep_in_fp32_modules = self.generator.fp32_module_names()


__all__ = [
    "Magi2DatasetConfig",
    "Magi2EncoderConfig",
    "Magi2ModelConfig",
    "Magi2NoiseSchedulerConfig",
    "Magi2SFTConfig",
    "create_magi2_482b_config",
    "create_magi2_debug_config",
]

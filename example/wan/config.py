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
    GRPOConfig,
    LoggingConfig,
    LoRAConfig,
    LRSchedulerConfig,
    NFTConfig,
    OptimizerConfig,
    ParallelConfig,
    TrainingConfig,
    ValidationConfig,
)


def default_lora_config() -> LoRAConfig:
    return LoRAConfig(
        enabled=False,
        target_modules=r"blocks\.\d+\.((self_attn|cross_attn)\.(q|k|v|o)|ffn\.(0|2))",
    )


@dataclass(kw_only=True, slots=True)
class WanModelConfig:
    """Architecture and checkpoint config for Wan2.1-T2V (1.3B & 14B)."""

    path: str = ""
    checkpoint_path: str = ""

    def __post_init__(self) -> None:
        if not self.checkpoint_path and self.path:
            self.checkpoint_path = str(self.model_dir)

    @property
    def model_dir(self) -> Path:
        root = Path(self.path)
        transformer = root / "transformer"
        if (transformer / "config.json").is_file() or not (
            root / "config.json"
        ).is_file():
            return transformer
        return root

    def fp32_module_names(self) -> tuple[str, ...]:
        """Submodules kept in FP32 (timestep embedding + AdaLN projection)."""
        return ("time_embedding", "time_projection")


@dataclass(kw_only=True, slots=True)
class WanEncoderConfig:
    """Frozen online encoders for Wan2.1 (UMT5 text encoder + WanVAE)."""

    model_dir: str = ""
    vae_path: str = ""
    text_encoder_path: str = ""
    tokenizer_path: str = ""
    load_vae: bool = True
    load_text_encoder: bool = True
    text_dtype: str = "bfloat16"
    vae_dtype: str = "bfloat16"
    text_fsdp_shard_size: int = 0  # 0=intra-node, 1=disabled, -1=full-world, >1=explicit dp_shard
    max_sequence_length: int = 512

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
    def resolved_tokenizer_path(self) -> str:
        if self.tokenizer_path:
            return self.tokenizer_path
        return str(Path(self.model_dir) / "tokenizer") if self.model_dir else ""

    @property
    def enabled(self) -> bool:
        return bool(
            (self.load_vae and self.resolved_vae_path)
            or (self.load_text_encoder and self.resolved_text_encoder_path)
        )


@dataclass(kw_only=True, slots=True)
class WanDatasetConfig:
    """Online raw video + prompt dataset config aligned with Wan2.1 specs.

    Defaults match 832x480, 16 fps, 81 frames (4n+1, 5.0s).
    Supports ``.parquet`` (file or directory), ``.json``, and ``.jsonl`` manifests.
    """

    path: str = ""
    height: int = 480
    width: int = 832
    num_frames: int = 81
    fps: float = 16.0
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
class WanNoiseSchedulerConfig:
    """Flow-Matching noise schedule config for Wan2.1."""

    num_train_timesteps: float = 1000.0
    shift: float = 8.0
    timestep_sampling: Literal["logit_normal", "uniform"] = "uniform"
    logit_mean: float = 0.0
    logit_std: float = 1.0


@dataclass(kw_only=True, slots=True)
class WanSFTConfig:
    """End-to-end Flow-Matching SFT config for Wan2.1-T2V (1.3B & 14B)."""

    generator: WanModelConfig = field(default_factory=WanModelConfig)
    encoder: WanEncoderConfig = field(default_factory=WanEncoderConfig)
    dataset: WanDatasetConfig = field(default_factory=WanDatasetConfig)
    noise_scheduler: WanNoiseSchedulerConfig = field(
        default_factory=WanNoiseSchedulerConfig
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
    lora: LoRAConfig = field(default_factory=default_lora_config)
    distributed: DistributedConfig = field(
        default_factory=lambda: DistributedConfig(dp_shard=-1)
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
            compilation=CompilationConfig(module_names=("blocks",)),
        )
    )
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    checkpoint: CheckpointConfig = field(
        default_factory=lambda: CheckpointConfig(interval=500, load_batch_size=16)
    )
    prompt_dropout_prob: float = 0.1
    negative_prompt: str = ""

    def __post_init__(self) -> None:
        if not 0.0 <= self.prompt_dropout_prob <= 1.0:
            raise ValueError(
                f"prompt_dropout_prob must be in [0, 1], got {self.prompt_dropout_prob}"
            )
        if not self.encoder.model_dir and self.generator.path:
            self.encoder.model_dir = self.generator.path
        if not self.generator.path and self.encoder.model_dir:
            self.generator.path = self.encoder.model_dir
            if not self.generator.checkpoint_path:
                self.generator.checkpoint_path = str(self.generator.model_dir)
        if not self.parallel.fsdp.keep_in_fp32_modules:
            self.parallel.fsdp.keep_in_fp32_modules = self.generator.fp32_module_names()


@dataclass(kw_only=True, slots=True)
class WanRewardConfig:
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
class WanRLConfig(WanSFTConfig):
    """Shared Wan policy, classifier-free guidance and reward settings."""

    lora: LoRAConfig = field(
        default_factory=lambda: LoRAConfig(
            enabled=True,
            rank=16,
            alpha=16.0,
            target_modules=r"blocks\.\d+\.((self_attn|cross_attn)\.(q|k|v|o)|ffn\.(0|2))",
        )
    )
    reward: WanRewardConfig = field(default_factory=WanRewardConfig)
    num_inference_steps: int = 16
    guidance_scale: float = 6.0

    def __post_init__(self) -> None:
        WanSFTConfig.__post_init__(self)
        if self.dataloader.batch_size != 1:
            raise ValueError("Wan RL requires dataloader.batch_size == 1")
        if self.guidance_scale < 1.0:
            raise ValueError(f"guidance_scale must be >= 1.0, got {self.guidance_scale}")


@dataclass(kw_only=True, slots=True)
class WanGRPOConfig(WanRLConfig):
    """Flow-GRPO reinforcement learning config for Wan2.1-T2V (1.3B & 14B)."""

    grpo: GRPOConfig = field(
        default_factory=lambda: GRPOConfig(
            group_size=4,
            ppo_epochs=1,
            clip_eps=0.2,
            kl_coef=0.02,
            use_lora_reference=True,
        )
    )
    noise_level: float = 0.3
    timestep_fraction: float = 0.5
    share_init_noise: bool = True
    sde_only_selected: bool = True

    def __post_init__(self) -> None:
        WanRLConfig.__post_init__(self)
        if self.num_inference_steps < 2:
            raise ValueError(
                f"num_inference_steps must be >= 2 for Flow-GRPO, got {self.num_inference_steps}"
            )
        if not 0.0 < self.timestep_fraction <= 1.0:
            raise ValueError(
                f"timestep_fraction must be in (0, 1], got {self.timestep_fraction}"
            )


@dataclass(kw_only=True, slots=True)
class WanNFTConfig(WanRLConfig):
    """DiffusionNFT with an EMA rollout policy and deterministic Euler sampling."""

    nft: NFTConfig = field(default_factory=lambda: NFTConfig(group_size=4))
    ema: EMAConfig = field(default_factory=lambda: EMAConfig(enabled=True, decay=0.9))

    def __post_init__(self) -> None:
        WanRLConfig.__post_init__(self)
        if self.num_inference_steps < 1:
            raise ValueError("Wan NFT requires num_inference_steps >= 1")
        if not self.ema.enabled:
            raise ValueError("Wan NFT requires EMA for the old policy")
        if self.lora.enabled and self.lora.dropout:
            raise ValueError("Wan NFT requires zero LoRA dropout")
        if self.nft.ref_coef and (not self.lora.enabled or self.lora.extra_trainable_modules):
            raise ValueError("Wan NFT reference regularization requires pure LoRA")


__all__ = [
    "WanDatasetConfig",
    "WanEncoderConfig",
    "WanGRPOConfig",
    "WanModelConfig",
    "WanNFTConfig",
    "WanNoiseSchedulerConfig",
    "WanRLConfig",
    "WanRewardConfig",
    "WanSFTConfig",
    "default_lora_config",
]

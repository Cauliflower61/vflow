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


def default_lora_config(blocks: str = "transformer_blocks") -> LoRAConfig:
    return LoRAConfig(
        enabled=False,
        target_modules=(
            rf"{blocks}\.\d+\.(attn\.(to_q|to_k|to_v|to_out\.0)|ff\.net\.(0\.w_val|0\.w_gate|2))"
        ),
    )


@dataclass(kw_only=True, slots=True)
class H3ModelConfig:
    """Architecture and checkpoint config for MiniMax-H3 (31B audio-video DiT)."""

    path: str = ""
    checkpoint_path: str = ""
    attention_backend: str = "native"
    dtype: Literal["bfloat16", "float32"] = "bfloat16"

    def __post_init__(self) -> None:
        if not self.checkpoint_path and self.path:
            self.checkpoint_path = str(Path(self.path) / "transformer")

    def fp32_module_names(self) -> tuple[str, ...]:
        """Submodules kept in FP32 (projections + timestep embedding)."""
        return (
            "proj_in",
            "audio_proj_in",
            "time_embedder",
            "proj_out",
            "audio_proj_out",
        )


@dataclass(kw_only=True, slots=True)
class H3EncoderConfig:
    """Frozen online encoders for MiniMax-H3 T2V (Qwen3-VL + Video/Audio VAE)."""

    model_dir: str = ""
    vae_path: str = ""
    audio_vae_path: str = ""
    text_encoder_path: str = ""
    tokenizer_path: str = ""
    processor_path: str = ""
    load_text_encoder: bool = True
    load_video_vae: bool = True
    load_audio_vae: bool = True
    text_dtype: str = "bfloat16"
    text_fsdp_shard_size: int = 0  # 0=intra-node, 1=disabled, -1=full-world, >1=explicit dp_shard
    compile_vae: bool = False
    tile_batch_size: int = 4

    @property
    def resolved_vae_path(self) -> str:
        if self.vae_path:
            return self.vae_path
        return str(Path(self.model_dir) / "vae") if self.model_dir else ""

    @property
    def resolved_audio_vae_path(self) -> str:
        if self.audio_vae_path:
            return self.audio_vae_path
        return str(Path(self.model_dir) / "audio_vae") if self.model_dir else ""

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
    def resolved_processor_path(self) -> str:
        if self.processor_path:
            return self.processor_path
        return str(Path(self.model_dir) / "processor") if self.model_dir else ""

    @property
    def enabled(self) -> bool:
        return bool(
            (self.load_text_encoder and self.resolved_text_encoder_path)
            or (self.load_video_vae and self.resolved_vae_path)
            or (self.load_audio_vae and self.resolved_audio_vae_path)
        )


@dataclass(kw_only=True, slots=True)
class H3DatasetConfig:
    """Dataset config for MiniMax-H3 SFT (raw video manifests or pre-extracted ``*.pt`` latents).

    Defaults match 832x480, 24 fps, 73 frames (17n+5).
    ``format="auto"`` selects ``LatentDataset`` for ``*.pt`` shard directories and
    ``VideoDataset`` for ``.parquet`` / ``.json`` / ``.jsonl`` manifests.
    """

    path: str = ""
    format: Literal["auto", "video", "latent"] = "auto"
    height: int = 480
    width: int = 832
    num_frames: int = 73
    fps: float = 24.0
    max_skip_attempts: int = 8

    def __post_init__(self) -> None:
        if self.height % 32 != 0 or self.width % 32 != 0:
            raise ValueError(
                f"height ({self.height}) and width ({self.width}) must be multiples of 32"
            )
        if self.num_frames != 1 and self.num_frames % 17 != 5:
            raise ValueError(f"num_frames must be 1 or 17n+5, got {self.num_frames}")
        if self.fps <= 0:
            raise ValueError(f"fps must be positive, got {self.fps}")


@dataclass(kw_only=True, slots=True)
class H3NoiseSchedulerConfig:
    """Flow-Matching noise schedule config for MiniMax-H3 T2V (silent audio)."""

    video_shift: float = 6.0
    audio_shift: float = 3.0
    timestep_sampling: Literal["logit_normal", "uniform"] = "logit_normal"
    logit_mean: float = 0.0
    logit_std: float = 1.0


@dataclass(kw_only=True, slots=True)
class H3SFTConfig:
    """End-to-end T2V Flow-Matching SFT config for MiniMax-H3 (silent audio)."""

    generator: H3ModelConfig = field(default_factory=H3ModelConfig)
    encoder: H3EncoderConfig = field(default_factory=H3EncoderConfig)
    dataset: H3DatasetConfig = field(default_factory=H3DatasetConfig)
    noise_scheduler: H3NoiseSchedulerConfig = field(
        default_factory=H3NoiseSchedulerConfig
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
                module_names=(
                    "token_refiner.refiner_blocks",
                    "transformer_blocks",
                ),
                keep_in_fp32_modules=(),
                param_dtype="bfloat16",
                reduce_dtype="float32",
                # H3 activates the FP32 time embedding before casting inside each block.
                cast_forward_inputs=False,
            ),
            activation_checkpoint=ActivationCheckpointConfig(
                enabled=True,
                module_names=("transformer_blocks", "token_refiner.refiner_blocks"),
            ),
            compilation=CompilationConfig(module_names=("transformer_blocks",)),
        )
    )
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    checkpoint: CheckpointConfig = field(
        default_factory=lambda: CheckpointConfig(interval=500, load_batch_size=16)
    )
    prompt_dropout_prob: float = 0.1
    negative_prompt: str = " "
    training_cfg_scale: float = 1.0

    def __post_init__(self) -> None:
        if self.dataloader.batch_size != 1:
            raise ValueError(
                f"MiniMaxH3SFTTrainer requires dataloader.batch_size == 1, "
                f"got {self.dataloader.batch_size}"
            )
        if not 0.0 <= self.prompt_dropout_prob <= 1.0:
            raise ValueError(
                f"prompt_dropout_prob must be in [0, 1], got {self.prompt_dropout_prob}"
            )
        if self.training_cfg_scale < 1.0:
            raise ValueError(
                f"training_cfg_scale must be >= 1.0, got {self.training_cfg_scale}"
            )
        if not self.encoder.model_dir and self.generator.path:
            self.encoder.model_dir = self.generator.path
        if not self.generator.path and self.encoder.model_dir:
            self.generator.path = self.encoder.model_dir
            if not self.generator.checkpoint_path:
                self.generator.checkpoint_path = str(
                    Path(self.generator.path) / "transformer"
                )
        if not self.parallel.fsdp.keep_in_fp32_modules:
            self.parallel.fsdp.keep_in_fp32_modules = self.generator.fp32_module_names()


__all__ = [
    "H3DatasetConfig",
    "H3EncoderConfig",
    "H3ModelConfig",
    "H3NoiseSchedulerConfig",
    "H3SFTConfig",
    "default_lora_config",
]

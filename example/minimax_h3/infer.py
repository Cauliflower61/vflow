"""Zero-diffusers FSDP2 inference & VideoReward evaluation for MiniMax-H3 (31B T2V)."""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import torch
import tyro

from core.common import CheckpointManager, ModelManager
from core.config import (
    CheckpointConfig,
    DistributedConfig,
    FSDPConfig,
    LoRAConfig,
    ParallelConfig,
)
from core.distributed import DistributedManager
from example.lingbot_video.config import LingBotRewardConfig
from example.lingbot_video.reward import VideoRewardModel
from example.minimax_h3.config import H3EncoderConfig, H3ModelConfig, default_lora_config
from example.minimax_h3.encoder import MiniMaxH3Encoder
from example.minimax_h3.model import MiniMaxH3DiT
from example.minimax_h3.model.packing import build_t2v_inputs, unpatchify_video_tokens
from example.minimax_h3.noise_scheduler import shift_sigmas


@dataclass(kw_only=True, slots=True)
class H3InferConfig:
    model_path: str = ""
    checkpoint_path: str = ""  # Empty = base safetensors; or pass DCP dir (e.g. step_0000400)
    use_ema: bool = True
    output_dir: str = "outputs/h3_eval"
    tag: str = "base"
    prompts_file: str = ""
    prompt_field: str = "video_prompt"
    max_prompts: int = 8
    negative_prompt: str = " "
    height: int = 768
    width: int = 1344
    num_frames: int = 73
    fps: float = 24.0
    num_steps: int = 30
    guidance_scale: float = 4.0
    video_shift: float = 6.0
    audio_shift: float = 3.0
    seed: int = 42
    skip_existing: bool = False
    reward_checkpoint_path: str = ""
    reward_base_model_path: str = ""
    lora: LoRAConfig = field(default_factory=default_lora_config)
    generator: H3ModelConfig = field(default_factory=H3ModelConfig)


def _latent_frames(num_frames: int) -> int:
    if num_frames == 1:
        return 1
    if num_frames % 17 != 5:
        raise ValueError(f"num_frames must be 1 or 17n+5, got {num_frames}")
    return ((num_frames - 5) // 17) * 5 + 2


def _load_mp4(path: Path) -> torch.Tensor:
    cap = cv2.VideoCapture(str(path))
    frames: list[np.ndarray] = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    cap.release()
    if not frames:
        raise RuntimeError(f"Failed to read frames from {path}")
    arr = np.stack(frames, axis=0)
    return torch.from_numpy(arr).permute(3, 0, 1, 2).float().div_(255.0)


def _save_mp4(video: torch.Tensor, path: Path, *, fps: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frames = (
        video.detach()
        .float()
        .clamp(0.0, 1.0)
        .mul(255.0)
        .round()
        .to(torch.uint8)
        .permute(1, 2, 3, 0)
        .cpu()
        .numpy()
    )
    _, height, width, _ = frames.shape
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is not None:
        cmd = [
            ffmpeg,
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{width}x{height}",
            "-r",
            str(fps),
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(path),
        ]
        subprocess.run(cmd, input=frames.tobytes(), check=True)
        return
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    for frame in frames:
        writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    writer.release()


def _load_prompt_pairs(cfg: H3InferConfig) -> list[tuple[str, str]]:
    pfile = Path(cfg.prompts_file)
    if pfile.suffix == ".jsonl":
        rows = [
            json.loads(line)
            for line in pfile.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        pairs = [
            (
                str(r.get(cfg.prompt_field) or r.get("video_prompt") or r.get("prompt") or ""),
                str(r.get("reward_prompt") or r.get("video_prompt") or r.get("prompt") or ""),
            )
            for r in rows
        ]
    else:
        pairs = [
            (line.strip(), line.strip())
            for line in pfile.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    return pairs[: cfg.max_prompts] if cfg.max_prompts > 0 else pairs


def _build_generator(
    cfg: H3InferConfig,
    dist_mgr: DistributedManager,
    ckpt_mgr: CheckpointManager,
) -> torch.nn.Module:
    base_dir = Path(cfg.generator.path or cfg.model_path)
    model_dir = base_dir / "transformer"
    if not (model_dir / "config.json").is_file():
        model_dir = base_dir
    model_cfg = H3ModelConfig(path=str(base_dir))
    is_dcp = bool(cfg.checkpoint_path) and CheckpointManager.is_dcp_checkpoint(cfg.checkpoint_path)

    fsdp_cfg = FSDPConfig(
        enabled=dist_mgr.fsdp_mesh is not None,
        module_names=("token_refiner.refiner_blocks", "transformer_blocks"),
        keep_in_fp32_modules=model_cfg.fp32_module_names(),
        param_dtype="bfloat16",
        reduce_dtype="float32",
        cast_forward_inputs=False,
        reshard_after_forward=True,
    )
    model_mgr = ModelManager(dist_mgr, ckpt_mgr)
    model = model_mgr.build(
        lambda: MiniMaxH3DiT.from_config_dir(model_dir),
        name="h3_infer",
        meta_init=True,
        dtype="bfloat16",
        keep_in_fp32_modules=model_cfg.fp32_module_names(),
        trainable=cfg.lora.enabled,
        lora=cfg.lora if (is_dcp and cfg.lora.enabled) else None,
        parallel=ParallelConfig(fsdp=fsdp_cfg),
        pretrained_path=str(model_dir),
        strict_load=False,
    )
    if is_dcp:
        ckpt_mgr.load_dcp_weights(
            model,
            cfg.checkpoint_path,
            component="generator",
            use_ema=cfg.use_ema,
            trainable_only=cfg.lora.enabled,
            strict=not cfg.lora.enabled,
        )
    return model.eval().requires_grad_(False)


@torch.no_grad()
def _sample_video_latent(
    model: torch.nn.Module,
    *,
    prompt_embeds: torch.Tensor,
    prompt_tags: torch.Tensor,
    neg_embeds: torch.Tensor,
    neg_tags: torch.Tensor,
    silence_audio: torch.Tensor,
    latent_shape: tuple[int, int, int],
    fps: float,
    num_steps: int,
    video_shift: float,
    audio_shift: float,
    guidance_scale: float,
    seed: int,
    device: torch.device,
) -> torch.Tensor:
    t_lat, h_lat, w_lat = latent_shape
    num_video_tokens = t_lat * (h_lat // 2) * (w_lat // 2)
    gen = torch.Generator(device=device).manual_seed(seed)
    video = torch.randn(
        (1, num_video_tokens, 24 * 4), device=device, dtype=torch.float32, generator=gen
    )
    audio = torch.randn(
        (1, silence_audio.shape[0], silence_audio.shape[1]),
        device=device,
        dtype=torch.float32,
        generator=gen,
    )

    progress = torch.linspace(1.0, 0.0, num_steps + 1, device=device)
    v_sigmas = shift_sigmas(progress, video_shift)
    a_sigmas = shift_sigmas(progress, audio_shift)

    for idx in range(num_steps):
        vs_cur, vs_next = v_sigmas[idx], v_sigmas[idx + 1]
        as_cur, as_next = a_sigmas[idx], a_sigmas[idx + 1]
        dt_v = float((vs_cur - vs_next).item())
        dt_a = float((as_cur - as_next).item())

        cond_inputs = build_t2v_inputs(
            video, audio, prompt_embeds[None], prompt_tags,
            latent_shape=latent_shape, fps=fps, video_sigma=vs_cur, audio_sigma=as_cur,
        )
        with torch.autocast(device_type=device.type, enabled=False):
            v_cond, a_cond = model(**cond_inputs)

        if guidance_scale > 1.0:
            uncond_inputs = build_t2v_inputs(
                video, audio, neg_embeds[None], neg_tags,
                latent_shape=latent_shape, fps=fps, video_sigma=vs_cur, audio_sigma=as_cur,
            )
            with torch.autocast(device_type=device.type, enabled=False):
                v_uncond, a_uncond = model(**uncond_inputs)
            v_vel = v_uncond.float() + guidance_scale * (v_cond.float() - v_uncond.float())
            a_vel = a_uncond.float() + guidance_scale * (a_cond.float() - a_uncond.float())
        else:
            v_vel = v_cond.float()
            a_vel = a_cond.float()

        video = video + dt_v * v_vel
        audio = audio + dt_a * a_vel

    return unpatchify_video_tokens(video, t_lat, h_lat, w_lat, channels=24, patch_size=(1, 2, 2))


def main(cfg: H3InferConfig) -> None:
    if not (cfg.generator.path or cfg.model_path):
        raise ValueError("model_path (or generator.path) is required for inference")
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    dist_mgr = DistributedManager.init(
        DistributedConfig(pp=1, dp_replicate=1, dp_shard=world_size, cp=1, tp=1, ep=1)
    )
    ckpt_mgr = CheckpointManager(CheckpointConfig(save_enabled=False, load_batch_size=16), dist_mgr)
    device = dist_mgr.device

    encoder = MiniMaxH3Encoder(
        H3EncoderConfig(
            model_dir=cfg.generator.path or cfg.model_path,
            load_text_encoder=True,
            load_video_vae=True,
            load_audio_vae=True,
            text_fsdp_shard_size=0,
        ),
        device=device,
    )
    model = _build_generator(cfg, dist_mgr, ckpt_mgr)

    neg_embeds, neg_tags = encoder.encode_text(cfg.negative_prompt)
    silence_audio = encoder.encode_silence(cfg.num_frames / cfg.fps).to(device)
    latent_shape = (_latent_frames(cfg.num_frames), cfg.height // 16, cfg.width // 16)
    out_dir = Path(cfg.output_dir) / cfg.tag
    prompt_pairs = _load_prompt_pairs(cfg)

    num_rounds = math.ceil(len(prompt_pairs) / world_size)
    for round_idx in range(num_rounds):
        sample_idx = round_idx * world_size + dist_mgr.rank
        valid = sample_idx < len(prompt_pairs)
        eff_idx = sample_idx if valid else 0
        dit_prompt = prompt_pairs[eff_idx][0]
        prompt_embeds, prompt_tags = encoder.encode_text(dit_prompt)

        latents = _sample_video_latent(
            model,
            prompt_embeds=prompt_embeds,
            prompt_tags=prompt_tags,
            neg_embeds=neg_embeds,
            neg_tags=neg_tags,
            silence_audio=silence_audio,
            latent_shape=latent_shape,
            fps=cfg.fps,
            num_steps=cfg.num_steps,
            video_shift=cfg.video_shift,
            audio_shift=cfg.audio_shift,
            guidance_scale=cfg.guidance_scale,
            seed=cfg.seed + eff_idx,
            device=device,
        )
        if valid:
            mp4_path = out_dir / f"sample_{eff_idx:02d}.mp4"
            video = encoder.decode_video(latents)[0].cpu()
            _save_mp4(video, mp4_path, fps=cfg.fps)
            print(f"[{cfg.tag}] [r{dist_mgr.rank}] saved {mp4_path}", flush=True)

    dist_mgr.barrier()
    del model, encoder
    torch.cuda.empty_cache()

    if dist_mgr.is_master and cfg.reward_checkpoint_path:
        rm = VideoRewardModel(
            LingBotRewardConfig(
                checkpoint_path=cfg.reward_checkpoint_path,
                base_model_path=cfg.reward_base_model_path,
                dtype="bfloat16",
            ),
            device=device,
        )
        results: list[dict[str, object]] = []
        for i, (_dit_prompt, reward_prompt) in enumerate(prompt_pairs):
            mp4_path = out_dir / f"sample_{i:02d}.mp4"
            video = _load_mp4(mp4_path)
            total, metrics = rm.score(video.unsqueeze(0), [reward_prompt], source_fps=cfg.fps)
            row = {
                "sample": i,
                "video": str(mp4_path),
                "total": round(float(total.item()), 4),
                "vq": round(float(metrics["reward/vq"].item()), 4),
                "mq": round(float(metrics["reward/mq"].item()), 4),
                "ta": round(float(metrics["reward/ta"].item()), 4),
            }
            results.append(row)
            print(f"[{cfg.tag}] sample {i:02d}: {row}", flush=True)
        avg = {
            k: round(float(np.mean([r[k] for r in results])), 4)
            for k in ("total", "vq", "mq", "ta")
        }
        summary = {
            "tag": cfg.tag,
            "checkpoint": cfg.checkpoint_path or "base",
            "use_ema": cfg.use_ema,
            "avg": avg,
            "samples": results,
        }
        (out_dir / "scores.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
        print(f"[{cfg.tag}] AVERAGE: {avg}", flush=True)

    dist_mgr.barrier()
    dist_mgr.destroy()


if __name__ == "__main__":
    main(tyro.cli(H3InferConfig))

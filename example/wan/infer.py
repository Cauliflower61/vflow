"""Zero-diffusers inference & VideoReward evaluation for Wan2.1-T2V (1.3B & 14B)."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.distributed as dist
import tyro

from core.common import CheckpointManager, LoRAManager, ModelManager
from core.config import (
    CheckpointConfig,
    DistributedConfig,
    FSDPConfig,
    LoRAConfig,
    ParallelConfig,
)
from core.distributed import ContextParallel, DistributedManager
from example.lingbot_video.config import DEFAULT_NEGATIVE_PROMPT, LingBotRewardConfig
from example.lingbot_video.reward import VideoRewardModel
from example.wan.config import WanEncoderConfig, WanModelConfig
from example.wan.encoder import WanEncoder
from example.wan.model import build_wan_dit
from example.wan.noise_scheduler import shift_sigmas

DEFAULT_EVAL_PROMPTS: tuple[str, ...] = (
    (
        "[Shot 1] A wide, low-angle shot captures a person walking away uphill across a grassy "
        "field under a bright blue sky filled with scattered white clouds. Wearing an olive "
        "jacket and dark backpack, the hiker moves steadily along a dirt trail as wind gently "
        "ripples the tall grass."
    ),
    (
        "[Shot 1] Live-action medium shot in warm golden-hour sunlight. A golden retriever runs "
        "joyfully along a sandy beach at the edge of gentle ocean waves, splashing shallow water "
        "as the camera smoothly tracks beside the dog."
    ),
    (
        "[Shot 1] Cinematic close-up in a cozy sunlit cafe. Steam rises gracefully from a freshly "
        "poured latte in a ceramic cup on a rustic wooden table while a hand gently stirs the "
        "foam with a small silver spoon."
    ),
)


@dataclass(kw_only=True, slots=True)
class WanInferConfig:
    model_path: str = ""
    checkpoint_path: str = ""  # Empty = base safetensors; or pass DCP dir (e.g. step_0001000)
    use_ema: bool = False
    vae_path: str = ""
    text_encoder_path: str = ""
    tokenizer_path: str = ""
    output_dir: str = "outputs/wan_eval"
    tag: str = "base"
    prompts_file: str = ""
    prompt_field: str = "video_prompt"
    prompts: tuple[str, ...] = DEFAULT_EVAL_PROMPTS
    negative_prompt: str = DEFAULT_NEGATIVE_PROMPT
    height: int = 480
    width: int = 832
    num_frames: int = 73
    fps: float = 24.0
    num_steps: int = 50
    guidance_scale: float = 6.0
    flow_shift: float = 8.0
    vae_dtype: str = "float32"
    text_dtype: str = "bfloat16"
    seed: int = 42
    cp: int = 1
    skip_existing: bool = False
    reward_checkpoint_path: str = ""
    reward_base_model_path: str = ""
    lora: LoRAConfig = field(default_factory=LoRAConfig)
    generator: WanModelConfig = field(default_factory=WanModelConfig)


def _load_mp4(path: Path) -> torch.Tensor:
    """Load an ``.mp4`` file into a ``[3, T, H, W]`` float32 ``[0, 1]`` RGB tensor."""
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
    """Save ``[3, T, H, W]`` float ``[0, 1]`` RGB tensor to an ``.mp4`` file."""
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


def _build_generator(
    cfg: WanInferConfig,
    dist_mgr: DistributedManager,
    ckpt_mgr: CheckpointManager,
) -> torch.nn.Module:
    model_cfg = WanModelConfig(path=cfg.generator.path or cfg.model_path)
    fp32_modules = model_cfg.fp32_module_names()
    weight_path = cfg.checkpoint_path or str(model_cfg.model_dir)
    is_dcp = CheckpointManager.is_dcp_checkpoint(weight_path)

    if cfg.cp == 1:
        model = build_wan_dit(model_cfg.model_dir)
        model.to(device=dist_mgr.device, dtype=torch.bfloat16)
        for name in fp32_modules:
            if hasattr(model, name):
                getattr(model, name).to(dtype=torch.float32)
        if is_dcp and cfg.lora.enabled:
            ckpt_mgr.load_weights(model, str(model_cfg.model_dir), strict=True)
            model = LoRAManager(cfg.lora).apply(model).to(device=dist_mgr.device)
            ckpt_mgr.load_dcp_weights(
                model,
                weight_path,
                component="generator",
                use_ema=cfg.use_ema,
                trainable_only=True,
                strict=False,
            )
            model = model.merge_and_unload()
        elif is_dcp:
            ckpt_mgr.load_dcp_weights(
                model, weight_path, component="generator", use_ema=cfg.use_ema, strict=True
            )
        else:
            ckpt_mgr.load_weights(model, weight_path, strict=True)
        return model.eval().requires_grad_(False)

    model_mgr = ModelManager(dist_mgr, ckpt_mgr)
    cp = ContextParallel(dist_mgr.cp_mesh)
    fsdp_cfg = FSDPConfig(
        enabled=dist_mgr.fsdp_mesh is not None,
        module_names=("blocks",),
        keep_in_fp32_modules=fp32_modules,
        param_dtype="bfloat16",
        reduce_dtype="float32",
        cast_forward_inputs=False,
    )
    model = model_mgr.build(
        lambda: build_wan_dit(model_cfg.model_dir),
        name="wan_infer",
        meta_init=True,
        dtype="bfloat16",
        keep_in_fp32_modules=fp32_modules,
        trainable=False,
        parallel=ParallelConfig(fsdp=fsdp_cfg),
        context_parallel_fn=lambda m: m.enable_context_parallel(cp),
        pretrained_path=None if is_dcp else weight_path,
        strict_load=True,
    )
    if is_dcp:
        ckpt_mgr.load_dcp_weights(
            model, weight_path, component="generator", use_ema=cfg.use_ema, strict=True
        )
    return model.eval()


@torch.no_grad()
def _sample_video_latent(
    model: torch.nn.Module,
    *,
    prompt_embeds: torch.Tensor,
    neg_embeds: torch.Tensor,
    latent_shape: tuple[int, int, int, int, int],
    num_steps: int,
    flow_shift: float,
    guidance_scale: float,
    seed: int,
    device: torch.device,
) -> torch.Tensor:
    gen = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn(latent_shape, device=device, dtype=torch.float32, generator=gen)
    sigmas = shift_sigmas(torch.linspace(1.0, 0.0, num_steps + 1, device=device), flow_shift)
    model_dtype = model.patch_embedding.weight.dtype
    t_lat = latent_shape[2]

    for idx in range(num_steps):
        s_cur = sigmas[idx]
        dt = float((sigmas[idx + 1] - s_cur).item())
        t_tensor = (s_cur.expand(latent_shape[0]) * 1000.0)[:, None].expand(-1, t_lat)
        x_in = x.to(model_dtype)

        v_cond = model(x_in, t_tensor, prompt_embeds.to(model_dtype))
        if guidance_scale > 1.0:
            v_uncond = model(x_in, t_tensor, neg_embeds.to(model_dtype))
            vel = v_uncond.float() + guidance_scale * (v_cond.float() - v_uncond.float())
        else:
            vel = v_cond.float()
        x = x + dt * vel
    return x


def _load_prompt_pairs(cfg: WanInferConfig) -> list[tuple[str, str]]:
    if not cfg.prompts_file:
        return [(p, p) for p in cfg.prompts]
    pfile = Path(cfg.prompts_file)
    if pfile.suffix == ".jsonl":
        rows = [
            json.loads(line)
            for line in pfile.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        pairs: list[tuple[str, str]] = []
        for r in rows:
            dit_raw = str(
                r.get(cfg.prompt_field)
                or r.get("video_prompt")
                or r.get("prompt")
                or r.get("text")
                or ""
            )
            rew_raw = str(
                r.get("reward_prompt")
                or r.get("video_prompt")
                or r.get("prompt")
                or r.get("text")
                or dit_raw
            )
            pairs.append((dit_raw, rew_raw))
        return pairs
    return [
        (line.strip(), line.strip())
        for line in pfile.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def main(cfg: WanInferConfig) -> None:
    if not (cfg.generator.path or cfg.model_path):
        raise ValueError("model_path (or generator.path) is required for inference")
    data_parallel = cfg.cp == 1
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    dist_mgr = DistributedManager.init(
        DistributedConfig(
            pp=1,
            dp_replicate=world_size if data_parallel else 1,
            dp_shard=1 if data_parallel else -1,
            cp=cfg.cp,
            tp=1,
            ep=1,
        )
    )
    ckpt_mgr = CheckpointManager(CheckpointConfig(save_enabled=False, load_batch_size=16), dist_mgr)
    device = dist_mgr.device

    encoder = WanEncoder(
        WanEncoderConfig(
            model_dir=cfg.model_path,
            vae_path=cfg.vae_path,
            text_encoder_path=cfg.text_encoder_path,
            tokenizer_path=cfg.tokenizer_path,
            load_vae=True,
            load_text_encoder=True,
            text_dtype=cfg.text_dtype,
            vae_dtype=cfg.vae_dtype,
            text_fsdp_shard_size=1 if data_parallel else 0,
        ),
        device=device,
    )
    model = _build_generator(cfg, dist_mgr, ckpt_mgr)

    neg_embeds = encoder.encode_text([cfg.negative_prompt])
    t_lat = (cfg.num_frames - 1) // 4 + 1
    latent_shape = (1, 16, t_lat, cfg.height // 8, cfg.width // 8)
    out_dir = Path(cfg.output_dir) / cfg.tag
    prompt_pairs = _load_prompt_pairs(cfg)

    for i, (dit_prompt, _reward_prompt) in enumerate(prompt_pairs):
        if data_parallel and (i % dist_mgr.world_size != dist_mgr.rank):
            continue
        mp4_path = out_dir / f"sample_{i:02d}.mp4"
        should_skip = False
        if cfg.skip_existing:
            if data_parallel or dist_mgr.is_master:
                should_skip = mp4_path.is_file() and mp4_path.stat().st_size > 0
            if not data_parallel and dist_mgr.world_size > 1:
                skip_box = [should_skip]
                dist.broadcast_object_list(skip_box, src=0, device=device)
                should_skip = bool(skip_box[0])
        if should_skip:
            if data_parallel or dist_mgr.is_master:
                print(f"[{cfg.tag}] skipped existing {mp4_path}", flush=True)
            continue

        prompt_embeds = encoder.encode_text([dit_prompt])
        latents = _sample_video_latent(
            model,
            prompt_embeds=prompt_embeds,
            neg_embeds=neg_embeds,
            latent_shape=latent_shape,
            num_steps=cfg.num_steps,
            flow_shift=cfg.flow_shift,
            guidance_scale=cfg.guidance_scale,
            seed=cfg.seed + i,
            device=device,
        )
        if data_parallel or dist_mgr.is_master:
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
    main(tyro.cli(WanInferConfig))

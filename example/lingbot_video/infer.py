"""Zero-diffusers multi-GPU (EP + FSDP2) inference & VideoReward evaluation for LingBot-Video."""

from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.distributed as dist
import tyro

from core.common import CheckpointManager, ModelManager
from core.config import CheckpointConfig, DistributedConfig, FSDPConfig, ParallelConfig
from core.distributed import ContextParallel, DistributedManager, ExpertParallel
from example.lingbot_video.config import (
    DEFAULT_NEGATIVE_PROMPT,
    LingBotEncoderConfig,
    LingBotModelConfig,
    LingBotRewardConfig,
    create_lingbot_30b_moe_config,
)
from example.lingbot_video.encoder import LingBotEncoder
from example.lingbot_video.model import LingBotVideoDiT
from example.lingbot_video.noise_scheduler import shift_sigmas
from example.lingbot_video.reward import VideoRewardModel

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
class LingBotInferConfig:
    model_dir: str = ""
    checkpoint_path: str = ""  # Empty = base safetensors; or pass DCP dir (e.g. step_0000600)
    use_ema: bool = False
    output_dir: str = "outputs/lingbot_eval"
    tag: str = "base"
    prompts_file: str = ""
    prompt_field: str = "video_prompt"
    max_prompts: int = 0
    prompts: tuple[str, ...] = DEFAULT_EVAL_PROMPTS
    negative_prompt: str = DEFAULT_NEGATIVE_PROMPT
    height: int = 480
    width: int = 832
    num_frames: int = 73
    fps: float = 24.0
    num_steps: int = 40
    guidance_scale: float = 3.0
    flow_shift: float = 3.0
    vae_dtype: str = "float32"
    seed: int = 42
    ep: int = 8
    cp: int = 1
    skip_existing: bool = False
    reward_checkpoint_path: str = ""
    reward_base_model_path: str = ""
    generator: LingBotModelConfig = field(default_factory=create_lingbot_30b_moe_config)


def _resolve_prompt(prompt: str) -> tuple[str, str]:
    """Return ``(dit_prompt, reward_prompt)``.

    If ``prompt`` points to an official LingBot JSON file, serialize ``caption`` compactly for
    the DiT and extract its plain-text ``scene_content_description`` for VideoReward scoring.
    """
    path = Path(prompt)
    if path.suffix == ".json" and path.is_file():
        data = json.loads(path.read_text(encoding="utf-8"))
        caption = data.get("caption", data)
        dit_text = (
            json.dumps(caption, ensure_ascii=False, separators=(",", ":"))
            if isinstance(caption, (dict, list))
            else str(caption)
        )
        desc = (
            caption.get("comprehensive_description", {}).get("scene_content_description", dit_text)
            if isinstance(caption, dict)
            else dit_text
        )
        return dit_text, str(desc)
    return prompt, prompt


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
    arr = np.stack(frames, axis=0)  # [T, H, W, 3]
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
    cfg: LingBotInferConfig,
    dist_mgr: DistributedManager,
    ckpt_mgr: CheckpointManager,
) -> torch.nn.Module:
    model_mgr = ModelManager(dist_mgr, ckpt_mgr)
    ep = ExpertParallel(dist_mgr.ep_mesh)
    cp = ContextParallel(dist_mgr.cp_mesh)

    fp32_modules = cfg.generator.fp32_module_names()
    fsdp_cfg = FSDPConfig(
        enabled=dist_mgr.fsdp_mesh is not None,
        module_names=("blocks",),
        expert_module_names=cfg.generator.expert_module_names(),
        keep_in_fp32_modules=fp32_modules,
        param_dtype="bfloat16",
        reduce_dtype="float32",
        cast_forward_inputs=False,
    )
    par_cfg = ParallelConfig(fsdp=fsdp_cfg)

    weight_path = cfg.checkpoint_path or str(Path(cfg.model_dir) / "transformer")
    is_dcp = CheckpointManager.is_dcp_checkpoint(weight_path)

    model = model_mgr.build(
        lambda: LingBotVideoDiT(cfg.generator),
        name="lingbot_infer",
        meta_init=True,
        dtype="bfloat16",
        keep_in_fp32_modules=fp32_modules,
        trainable=False,
        parallel=par_cfg,
        expert_parallel_fn=lambda m: m.enable_expert_parallel(ep),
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
    prompt_mask: torch.Tensor,
    neg_embeds: torch.Tensor,
    neg_mask: torch.Tensor,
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
    model_dtype = model.patch_embedder.weight.dtype

    for idx in range(num_steps):
        s_cur = sigmas[idx]
        dt = float((sigmas[idx + 1] - s_cur).item())
        t_tensor = s_cur.expand(latent_shape[0]) * 1000.0
        x_in = x.to(model_dtype)

        v_cond = model(
            x_in,
            t_tensor,
            prompt_embeds.to(model_dtype),
            encoder_attention_mask=prompt_mask,
        )
        if guidance_scale > 1.0:
            v_uncond = model(
                x_in,
                t_tensor,
                neg_embeds.to(model_dtype),
                encoder_attention_mask=neg_mask,
            )
            vel = v_uncond.float() + guidance_scale * (v_cond.float() - v_uncond.float())
        else:
            vel = v_cond.float()
        x = x + dt * vel
    return x


def main(cfg: LingBotInferConfig) -> None:
    if not cfg.model_dir:
        raise ValueError("model_dir is required for inference")
    dist_mgr = DistributedManager.init(
        DistributedConfig(pp=1, dp_replicate=1, dp_shard=-1, cp=cfg.cp, tp=1, ep=cfg.ep)
    )
    ckpt_mgr = CheckpointManager(CheckpointConfig(save_enabled=False, load_batch_size=16), dist_mgr)
    device = dist_mgr.device

    encoder = LingBotEncoder(
        LingBotEncoderConfig(
            model_dir=cfg.model_dir,
            load_vae=True,
            load_text_encoder=True,
            vae_dtype=cfg.vae_dtype,
        ),
        device=device,
    )
    model = _build_generator(cfg, dist_mgr, ckpt_mgr)

    neg_embeds, neg_mask = encoder.encode_text([cfg.negative_prompt])
    t_lat = (cfg.num_frames - 1) // 4 + 1
    latent_shape = (1, cfg.generator.in_channels, t_lat, cfg.height // 8, cfg.width // 8)

    out_dir = Path(cfg.output_dir) / cfg.tag
    decoded_videos: list[tuple[str, torch.Tensor, Path]] = []

    prompt_pairs: list[tuple[str, str]]
    if cfg.prompts_file:
        pfile = Path(cfg.prompts_file)
        if pfile.suffix == ".jsonl":
            rows = [
                json.loads(line)
                for line in pfile.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            prompt_pairs = []
            for r in rows:
                dit_raw = str(
                    r.get(cfg.prompt_field)
                    or r.get("lingbot_prompt")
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
                prompt_pairs.append((dit_raw, rew_raw))
        else:
            prompt_pairs = [
                _resolve_prompt(line.strip())
                for line in pfile.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
    else:
        prompt_pairs = [_resolve_prompt(raw_prompt) for raw_prompt in cfg.prompts]
    if cfg.max_prompts > 0:
        prompt_pairs = prompt_pairs[: cfg.max_prompts]

    for i, (dit_prompt, reward_prompt) in enumerate(prompt_pairs):
        mp4_path = out_dir / f"sample_{i:02d}.mp4"
        should_skip = False
        if cfg.skip_existing:
            if dist_mgr.is_master:
                should_skip = mp4_path.is_file() and mp4_path.stat().st_size > 0
            if dist_mgr.world_size > 1:
                skip_box = [should_skip]
                dist.broadcast_object_list(skip_box, src=0, device=device)
                should_skip = bool(skip_box[0])
        if should_skip:
            if dist_mgr.is_master:
                video = _load_mp4(mp4_path)
                decoded_videos.append((reward_prompt, video, mp4_path))
                print(f"[{cfg.tag}] skipped existing {mp4_path}", flush=True)
            dist_mgr.barrier()
            continue

        prompt_embeds, prompt_mask = encoder.encode_text([dit_prompt])
        latents = _sample_video_latent(
            model,
            prompt_embeds=prompt_embeds,
            prompt_mask=prompt_mask,
            neg_embeds=neg_embeds,
            neg_mask=neg_mask,
            latent_shape=latent_shape,
            num_steps=cfg.num_steps,
            flow_shift=cfg.flow_shift,
            guidance_scale=cfg.guidance_scale,
            seed=cfg.seed + i,
            device=device,
        )
        if dist_mgr.is_master:
            video = encoder.decode_video(latents)[0].cpu()
            _save_mp4(video, mp4_path, fps=cfg.fps)
            decoded_videos.append((reward_prompt, video, mp4_path))
            print(f"[{cfg.tag}] saved {mp4_path}", flush=True)
        dist_mgr.barrier()

    # Release DiT & encoder before scoring with VideoReward on rank 0.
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
        for i, (prompt, video, mp4_path) in enumerate(decoded_videos):
            total, metrics = rm.score(video.unsqueeze(0), [prompt], source_fps=cfg.fps)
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
            "avg": avg,
            "samples": results,
        }
        (out_dir / "scores.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
        print(f"[{cfg.tag}] AVERAGE: {avg}", flush=True)

    dist_mgr.barrier()
    dist_mgr.destroy()


if __name__ == "__main__":
    main(tyro.cli(LingBotInferConfig))

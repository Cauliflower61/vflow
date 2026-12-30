"""Distributed T2V / I2V inference script for MAGI-2 using vflow's FSDP2 + EP + CP runtime."""

from __future__ import annotations

import gc
import json
import math
import os
import shutil
import subprocess
import tempfile
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import tyro
from PIL import Image
from safetensors import safe_open
from torch.distributed.tensor import DTensor

from core.common import CheckpointManager, ModelManager
from core.config import CheckpointConfig, DistributedConfig, FSDPConfig, ParallelConfig
from core.distributed import ContextParallel, DistributedManager, ExpertParallel
from example.magi2.config import (
    Magi2EncoderConfig,
    Magi2ModelConfig,
    Magi2NoiseSchedulerConfig,
    create_magi2_482b_config,
)
from example.magi2.encoder import Magi2Encoder
from example.magi2.model import (
    Magi2Transformer,
    build_packed_sequence,
)
from example.magi2.noise_scheduler import Magi2NoiseScheduler


@dataclass(kw_only=True, slots=True)
class Magi2InferConfig:
    """CLI configuration for MAGI-2 Euler audio-video generation."""

    model_dir: str = ""
    checkpoint_path: str = ""
    dcp_checkpoint: str = ""
    use_ema: bool = False
    prompt: str = "A cinematic wide shot of ocean waves crashing onto volcanic rocks at sunset."
    prompt_file: str = ""
    samples_file: str = ""
    image: str = ""
    output: str = "magi2_output.mp4"
    width: int = 896
    height: int = 512
    seconds: float = 5.0
    fps: float = 25.0
    num_inference_steps: int = 16
    seed: int = 42
    cpu_offload: bool = True
    generator: Magi2ModelConfig = field(default_factory=create_magi2_482b_config)
    encoder: Magi2EncoderConfig = field(
        default_factory=lambda: Magi2EncoderConfig(offload_text_encoder=True)
    )
    noise_scheduler: Magi2NoiseSchedulerConfig = field(
        default_factory=Magi2NoiseSchedulerConfig
    )
    distributed: DistributedConfig = field(
        default_factory=lambda: DistributedConfig(dp_shard=-1, cp=8, ep=4)
    )

    def __post_init__(self) -> None:
        if self.prompt_file:
            self.prompt = Path(self.prompt_file).read_text(encoding="utf-8").strip()
        if self.model_dir and not self.encoder.model_dir:
            self.encoder.model_dir = self.model_dir
        if self.checkpoint_path:
            self.generator.checkpoint_path = self.checkpoint_path
        elif not self.generator.checkpoint_path and self.model_dir:
            base = Path(self.model_dir) / "base"
            self.generator.checkpoint_path = str(base) if base.is_dir() else self.model_dir


def tail_frames(fps: float) -> int:
    """Copies of the last decoded frame appended to a clip (1 at 25 fps, 0 at 12.5 fps)."""
    return 1 if fps == 25.0 else 0


def latent_lengths(
    seconds: float,
    fps: float,
    stride: int = 4,
    audio_sample_rate: int = 44100,
    audio_hop_length: int = 1024,
) -> tuple[int, int]:
    """Compute ``(video_latent_frames, audio_latent_frames)`` for a clip duration."""
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError(f"duration must be positive and finite, got {seconds}")
    raw = seconds * fps
    snapped = round(raw) if math.isclose(raw, round(raw), rel_tol=0.0, abs_tol=1e-6) else raw
    tail = tail_frames(fps)
    video_t = max(1, math.ceil((snapped - 1 - tail) / stride) + 1)
    clip_seconds = (1 + stride * (video_t - 1) + tail) / fps
    audio_t = max(1, math.ceil(clip_seconds * audio_sample_rate / audio_hop_length))
    return video_t, audio_t


def _local_dtensor_slice(
    global_shape: tuple[int, ...],
    tensor: torch.Tensor,
) -> tuple[tuple[slice, ...], torch.Tensor]:
    """Compute exact global slice bounds for a plain, 1D/2D, or nested FSDP2+EP DTensor."""
    layers = []
    cur = tensor.data
    while isinstance(cur, DTensor):
        layers.append((cur.device_mesh, cur.placements))
        cur = cur._local_tensor
    starts = [0] * len(global_shape)
    ends = list(global_shape)
    for mesh, placements in reversed(layers):
        # Right-to-left handles FSDP2's (_StridedShard(dim=d, sf=inner), Shard(dim=d)):
        # inner Shard splits first (e.g. EP), then outer _StridedShard splits within it (EDP).
        for mesh_dim, placement in reversed(list(enumerate(placements))):
            if hasattr(placement, "dim"):
                dim = placement.dim
                size = ends[dim] - starts[dim]
                mesh_size = mesh.size(mesh_dim)
                mesh_rank = mesh.get_local_rank(mesh_dim)
                chunk_size = (size + mesh_size - 1) // mesh_size
                lo = min(mesh_rank * chunk_size, size)
                hi = min((mesh_rank + 1) * chunk_size, size)
                starts[dim] += lo
                ends[dim] = starts[dim] + (hi - lo)
    return tuple(slice(s, e) for s, e in zip(starts, ends, strict=True)), cur


@torch.no_grad()
def _load_magi2_safetensors_parallel(
    model: torch.nn.Module,
    ckpt_dir: str | Path,
    *,
    is_master: bool,
) -> None:
    """Parallel per-rank sliced safetensors loader (zero NCCL broadcast, zero GPU load peak)."""
    root = Path(ckpt_dir)
    index_path = root / "model.safetensors.index.json"
    if not index_path.is_file():
        raise FileNotFoundError(f"Missing {index_path} for parallel safetensors loading")
    weight_map: dict[str, str] = json.loads(index_path.read_text())["weight_map"]

    targets: dict[str, torch.Tensor] = {
        **dict(model.named_parameters()),
        **dict(model.named_buffers()),
    }
    by_file: dict[str, list[tuple[str, str]]] = defaultdict(list)
    mapped_keys: set[str] = set()
    for raw_key, shard_name in weight_map.items():
        mapped = next(iter(Magi2Transformer.convert_pretrained_state_dict({raw_key: None})))
        if mapped not in targets:
            raise KeyError(f"Unexpected checkpoint key {raw_key} -> {mapped}")
        by_file[shard_name].append((raw_key, mapped))
        mapped_keys.add(mapped)

    missing = sorted(set(targets) - mapped_keys)
    if missing:
        raise KeyError(f"Missing {len(missing)} keys from {ckpt_dir}, sample={missing[:5]}")

    shards = sorted(by_file.items())
    for shard_idx, (shard_name, key_pairs) in enumerate(shards, 1):
        with safe_open(str(root / shard_name), framework="pt", device="cpu") as f:
            for raw_key, mapped in key_pairs:
                tensor_slice = f.get_slice(raw_key)
                global_shape = tuple(tensor_slice.get_shape())
                sl, local_target = _local_dtensor_slice(global_shape, targets[mapped])
                chunk = tensor_slice[sl] if len(global_shape) > 0 else f.get_tensor(raw_key)
                local_target.copy_(chunk.to(dtype=local_target.dtype))
        if is_master and (shard_idx % 10 == 0 or shard_idx == len(shards)):
            print(f"[magi2] loaded shard {shard_idx}/{len(shards)}", flush=True)


def _save_av_mp4(
    path: str | Path,
    frames_rgb: np.ndarray,
    fps: float,
    audio: np.ndarray | None = None,
    sample_rate: int = 44100,
) -> None:
    """Write ``[T, H, W, 3]`` uint8 frames and optional ``[S, 2]`` float32 audio as H.264 MP4."""
    import soundfile as sf

    height, width = frames_rgb.shape[1], frames_rgb.shape[2]
    out_path = Path(path).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("ffmpeg is required to export MP4 with audio.")

    with tempfile.TemporaryDirectory() as tmp:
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
            "pipe:",
        ]
        if audio is not None:
            wav_path = os.path.join(tmp, "audio.wav")
            sf.write(wav_path, audio, sample_rate)
            cmd += ["-i", wav_path]
        cmd += [
            "-c:v",
            "libx264",
            "-crf",
            "17",
            "-preset",
            "medium",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
        ]
        if audio is not None:
            cmd += ["-c:a", "aac", "-shortest"]
        staged = os.path.join(tmp, "video.mp4")
        subprocess.run(
            cmd + [staged],
            input=np.ascontiguousarray(frames_rgb).tobytes(),
            check=True,
        )
        shutil.move(staged, str(out_path))


def _resolve_requests(config: Magi2InferConfig) -> list[dict]:
    """Build a list of generation requests from either ``samples_file`` or CLI flags."""
    if not config.samples_file:
        return [
            {
                "prompt": config.prompt,
                "image": config.image,
                "output": config.output,
                "width": config.width,
                "height": config.height,
                "seconds": config.seconds,
                "fps": config.fps,
                "seed": config.seed,
            }
        ]
    raw_items: list[dict] = json.loads(Path(config.samples_file).read_text(encoding="utf-8"))
    out_dir = Path(config.output)
    requests: list[dict] = []
    for idx, item in enumerate(raw_items):
        prompt = (
            Path(item["prompt_file"]).read_text(encoding="utf-8").strip()
            if item.get("prompt_file")
            else str(item.get("prompt", config.prompt))
        )
        default_out = (
            str(out_dir / f"{item.get('name', f'sample_{idx:03d}')}.mp4")
            if not str(config.output).endswith(".mp4")
            else str(out_dir.with_stem(f"{out_dir.stem}_{idx:03d}"))
        )
        requests.append(
            {
                "prompt": prompt,
                "image": str(item.get("image", "")),
                "output": str(item.get("output", default_out)),
                "width": int(item.get("width", config.width)),
                "height": int(item.get("height", config.height)),
                "seconds": float(item.get("seconds", config.seconds)),
                "fps": float(item.get("fps", config.fps)),
                "seed": int(item.get("seed", config.seed)),
            }
        )
    return requests


@torch.no_grad()
def run_inference(config: Magi2InferConfig) -> None:
    dist_mgr = DistributedManager.init(config.distributed)
    try:
        ep = ExpertParallel(dist_mgr.ep_mesh)
        cp = ContextParallel(dist_mgr.cp_mesh)
        ckpt_mgr = CheckpointManager(
            CheckpointConfig(load_batch_size=2 if config.cpu_offload else 8), dist_mgr
        )
        model_mgr = ModelManager(dist_mgr, ckpt_mgr)

        if config.cpu_offload and dist_mgr.expert_fsdp_mesh is None and dist_mgr.world_size > 1:
            raise ValueError(
                "cpu_offload=True requires expert_fsdp_mesh to offload MoE experts "
                "(e.g. on 8 GPUs use --distributed.ep 4 or --distributed.ep 1 instead of ep=8)."
            )

        parallel = ParallelConfig(
            fsdp=FSDPConfig(
                enabled=dist_mgr.world_size > 1,
                module_names=("block.layers",),
                expert_module_names=config.generator.expert_module_names(),
                keep_in_fp32_modules=config.generator.fp32_module_names(),
                param_dtype=config.generator.dtype,
                reduce_dtype="float32",
                cast_forward_inputs=False,
                cpu_offload=config.cpu_offload,
            )
        )
        if dist_mgr.is_master:
            print(
                f"[magi2] loading transformer from {config.generator.checkpoint_path} "
                f"(cpu_offload={config.cpu_offload}, ep={ep.size}, cp={cp.size})",
                flush=True,
            )
        t_load = time.perf_counter()
        use_parallel_load = (
            Path(config.generator.checkpoint_path) / "model.safetensors.index.json"
        ).is_file()
        model = model_mgr.build(
            lambda: Magi2Transformer(config.generator),
            name="magi2",
            meta_init=True,
            dtype=config.generator.dtype,
            trainable=False,
            parallel=parallel,
            expert_parallel_fn=lambda m: (m.enable_expert_parallel(ep), m)[1],
            context_parallel_fn=lambda m: (m.enable_context_parallel(cp), m)[1],
            pretrained_path=None if use_parallel_load else config.generator.checkpoint_path,
            strict_load=True,
        )
        if use_parallel_load:
            _load_magi2_safetensors_parallel(
                model,
                config.generator.checkpoint_path,
                is_master=dist_mgr.is_master,
            )
            dist_mgr.barrier()
        if dist_mgr.is_master:
            print(f"[magi2] transformer loaded in {time.perf_counter() - t_load:.1f}s", flush=True)
        if config.dcp_checkpoint:
            ckpt_mgr.load_dcp_weights(
                model,
                config.dcp_checkpoint,
                component="generator",
                use_ema=config.use_ema,
                strict=False,
            )

        encoder_cfg = Magi2EncoderConfig(
            model_dir=config.encoder.model_dir,
            text_encoder_path=config.encoder.text_encoder_path,
            vae_path=config.encoder.vae_path,
            audio_vae_path=config.encoder.audio_vae_path,
            audio_latent_stats_path=config.encoder.audio_latent_stats_path,
            load_text_encoder=config.encoder.load_text_encoder,
            load_video_vae=config.encoder.load_video_vae and dist_mgr.is_master,
            load_audio_vae=config.encoder.load_audio_vae and dist_mgr.is_master,
            text_dtype=config.encoder.text_dtype,
            vae_dtype=config.encoder.vae_dtype,
            text_fsdp_shard_size=config.encoder.text_fsdp_shard_size,
            offload_text_encoder=config.encoder.offload_text_encoder,
        )
        if dist_mgr.is_master:
            print("[magi2] loading encoders and encoding prompt(s)...", flush=True)
        encoder = Magi2Encoder(encoder_cfg, device=dist_mgr.device)
        requests = _resolve_requests(config)

        # Encode all prompts upfront so Qwen3.5-27B can be freed before DiT denoising.
        all_text_embeds: list[torch.Tensor] = []
        for idx, req in enumerate(requests):
            emb = encoder.encode_text(req["prompt"]).cpu()
            all_text_embeds.append(emb)
            if dist_mgr.is_master:
                print(
                    f"[magi2] [{idx + 1}/{len(requests)}] text_embeds={tuple(emb.shape)}",
                    flush=True,
                )
        encoder.text_encoder = None
        encoder.processor = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        scheduler = Magi2NoiseScheduler(config.noise_scheduler)
        video_ts, audio_ts = scheduler.inference_sigmas(
            config.num_inference_steps, device=dist_mgr.device
        )

        for req_idx, (req, text_embeds) in enumerate(zip(requests, all_text_embeds, strict=True)):
            width = req["width"]
            height = req["height"]
            seconds = req["seconds"]
            fps = req["fps"]
            seed = req["seed"]
            image_path = req["image"]
            output_path = req["output"]

            if dist_mgr.is_master:
                print(
                    f"[magi2] === sample {req_idx + 1}/{len(requests)} -> {output_path} "
                    f"({width}x{height} @ {fps}fps, {seconds}s, image={bool(image_path)}) ===",
                    flush=True,
                )

            first_frame: torch.Tensor | None = None
            if dist_mgr.is_master and image_path:
                img = Image.open(image_path).convert("RGB").resize(
                    (width, height), Image.Resampling.LANCZOS
                )
                pixels = (
                    torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0)
                    .permute(2, 0, 1)
                    .unsqueeze(0)
                    .unsqueeze(2)
                )
                first_frame = encoder.encode_video(pixels)[0].cpu()

            if dist_mgr.world_size > 1 and image_path:
                box = [first_frame]
                torch.distributed.broadcast_object_list(box, src=0)
                first_frame = box[0]

            video_t_len, audio_len = latent_lengths(seconds, fps, stride=4)
            grid = (video_t_len, height // 16, width // 16)
            packed = build_packed_sequence(
                grid=grid,
                fps=fps,
                audio_len=audio_len,
                text=text_embeds.to(dist_mgr.device),
                device=dist_mgr.device,
                time_channel_dim=config.generator.time_channel_dim,
                pad_multiple=cp.size,
            )

            gen = torch.Generator(device="cpu").manual_seed(seed)
            video = torch.randn((config.generator.video_in_channels, *grid), generator=gen).to(
                dist_mgr.device
            )
            audio = torch.randn((audio_len, config.generator.audio_in_channels), generator=gen).to(
                dist_mgr.device
            )
            first_frame_dev = first_frame.to(dist_mgr.device) if first_frame is not None else None

            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats(dist_mgr.device)

            for step in range(config.num_inference_steps):
                t_step = time.perf_counter()
                if first_frame_dev is not None:
                    video = torch.cat([first_frame_dev.to(video), video[:, 1:]], dim=1)
                v_t = video_ts[step].repeat(video_t_len)
                if first_frame_dev is not None:
                    v_t[0] = 0.0
                inputs = packed.build_inputs(video, v_t, audio=audio, audio_t=audio_ts[step])
                pred = model(**inputs)
                v_video, v_audio = packed.split_outputs(pred, config.generator.video_in_channels)
                video = video - v_video * (video_ts[step] - video_ts[step + 1])
                audio = audio - v_audio * (audio_ts[step] - audio_ts[step + 1])
                if first_frame_dev is not None:
                    video = torch.cat([first_frame_dev.to(video), video[:, 1:]], dim=1)
                if dist_mgr.is_master:
                    peak_gb = (
                        torch.cuda.max_memory_allocated(dist_mgr.device) / (1024**3)
                        if torch.cuda.is_available()
                        else 0.0
                    )
                    print(
                        f"[magi2] [{req_idx + 1}/{len(requests)}] "
                        f"step {step + 1}/{config.num_inference_steps} "
                        f"({time.perf_counter() - t_step:.1f}s, peak={peak_gb:.1f} GiB)",
                        flush=True,
                    )

            if dist_mgr.is_master and encoder is not None:
                decoded_video = encoder.decode_video(video.unsqueeze(0))[0]  # [3, T, H, W]
                frames = (
                    decoded_video.mul(255.0)
                    .clamp(0.0, 255.0)
                    .to(torch.uint8)
                    .permute(1, 2, 3, 0)
                    .cpu()
                    .numpy()
                )
                extra = tail_frames(fps)
                if extra > 0:
                    frames = np.concatenate(
                        [frames, np.repeat(frames[-1:], extra, axis=0)], axis=0
                    )
                waveform = (
                    encoder.decode_audio(audio).transpose(0, 1).float().cpu().numpy()
                    if encoder.audio_vae is not None
                    else None
                )
                _save_av_mp4(output_path, frames, fps, audio=waveform)
                print(
                    f"[magi2] saved {output_path} ({frames.shape[0]} frames @ {fps} fps)",
                    flush=True,
                )
            dist_mgr.barrier()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    finally:
        dist_mgr.destroy()


if __name__ == "__main__":
    run_inference(tyro.cli(Magi2InferConfig))

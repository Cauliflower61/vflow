"""Pure-PyTorch VideoReward (KwaiVGI/VideoAlign) multi-dimensional video reward model."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
import json
import math
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, AutoProcessor, AutoTokenizer, Qwen2VLForConditionalGeneration

from core.utils import resolve_dtype
from example.lingbot_video.config import LingBotRewardConfig

# Official KwaiVGI/VideoAlign `detailed_special` prompt template.
DETAILED_PROMPT_WITH_SPECIAL_TOKEN = (
    "\nYou are tasked with evaluating a generated video based on three distinct criteria: "
    "Visual Quality, Motion Quality, and Text Alignment. Please provide a rating from 0 to 10 "
    "for each of the three categories, with 0 being the worst and 10 being the best. Each "
    "evaluation should be independent of the others.\n\n"
    "**Visual Quality:**  \n"
    "Evaluate the overall visual quality of the video, with a focus on static factors. The "
    "following sub-dimensions should be considered:\n"
    "- **Reasonableness:** The video should not contain any significant biological or logical "
    "errors, such as abnormal body structures or nonsensical environmental setups.\n"
    "- **Clarity:** Evaluate the sharpness and visibility of the video. The image should be "
    "clear and easy to interpret, with no blurring or indistinct areas.\n"
    "- **Detail Richness:** Consider the level of detail in textures, materials, lighting, and "
    "other visual elements (e.g., hair, clothing, shadows).\n"
    "- **Aesthetic and Creativity:** Assess the artistic aspects of the video, including the "
    "color scheme, composition, atmosphere, depth of field, and the overall creative appeal. "
    "The scene should convey a sense of harmony and balance.\n"
    "- **Safety:** The video should not contain harmful or inappropriate content, such as "
    "political, violent, or adult material. If such content is present, the image quality and "
    "satisfaction score should be the lowest possible. \n\n"
    "Please provide the ratings of Visual Quality: <|VQ_reward|>\n"
    "END\n\n"
    "**Motion Quality:**  \n"
    "Assess the dynamic aspects of the video, with a focus on dynamic factors. Consider the "
    "following sub-dimensions:\n"
    "- **Stability:** Evaluate the continuity and stability between frames. There should be no "
    "sudden, unnatural jumps, and the video should maintain stable attributes (e.g., no "
    "fluctuating colors, textures, or missing body parts).\n"
    "- **Naturalness:** The movement should align with physical laws and be realistic. For "
    "example, clothing should flow naturally with motion, and facial expressions should change "
    "appropriately (e.g., blinking, mouth movements).\n"
    "- **Aesthetic Quality:** The movement should be smooth and fluid. The transitions between "
    "different motions or camera angles should be seamless, and the overall dynamic feel "
    "should be visually pleasing.\n"
    "- **Fusion:** Ensure that elements in motion (e.g., edges of the subject, hair, clothing) "
    "blend naturally with the background, without obvious artifacts or the feeling of "
    "cut-and-paste effects.\n"
    "- **Clarity of Motion:** The video should be clear and smooth in motion. Pay attention to "
    "any areas where the video might have blurry or unsteady sections that hinder visual "
    "continuity.\n"
    "- **Amplitude:** If the video is largely static or has little movement, assign a low "
    "score for motion quality.\n\n"
    "Please provide the ratings of Motion Quality: <|MQ_reward|>\n"
    "END\n\n"
    "**Text Alignment:**  \n"
    "Assess how well the video matches the textual prompt across the following "
    "sub-dimensions:\n"
    "- **Subject Relevance** Evaluate how accurately the subject(s) in the video (e.g., "
    "person, animal, object) align with the textual description. The subject should match the "
    "description in terms of number, appearance, and behavior.\n"
    "- **Motion Relevance:** Evaluate if the dynamic actions (e.g., gestures, posture, facial "
    "expressions like talking or blinking) align with the described prompt. The motion should "
    "match the prompt in terms of type, scale, and direction.\n"
    "- **Environment Relevance:** Assess whether the background and scene fit the prompt. "
    "This includes checking if real-world locations or scenes are accurately represented, "
    "though some stylistic adaptation is acceptable.  \n"
    "- **Style Relevance:** If the prompt specifies a particular artistic or stylistic style, "
    "evaluate how well the video adheres to this style.\n"
    "- **Camera Movement Relevance:** Check if the camera movements (e.g., following the "
    "subject, focus shifts) are consistent with the expected behavior from the prompt.\n\n"
    "Textual prompt - {text_prompt}\n"
    "Please provide the ratings of Text Alignment: <|TA_reward|>\n"
    "END\n"
)

_DEFAULT_NORM = {
    "VQ_mean": 3.6757,
    "VQ_std": 2.2476,
    "MQ_mean": 1.1646,
    "MQ_std": 1.3811,
    "TA_mean": 2.8105,
    "TA_std": 2.5121,
}


class BaseRewardModel(ABC):
    """Minimal interface for video RL reward models."""

    @abstractmethod
    def score(
        self,
        videos: torch.Tensor,
        prompts: Sequence[str],
        *,
        source_fps: float = 24.0,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Score ``videos`` (``[B, 3, T, H, W]`` float in ``[0, 1]``) against ``prompts``.

        Returns ``(total_scores[B], metrics_dict)``.
        """
        raise NotImplementedError


def _smart_resize(
    height: int,
    width: int,
    *,
    factor: int = 28,
    min_pixels: int = 4 * 28 * 28,
    max_pixels: int = 200704,
) -> tuple[int, int]:
    """Qwen2-VL aspect-preserving resize to multiples of ``factor`` within pixel bounds."""
    h_bar = max(factor, round(height / factor) * factor)
    w_bar = max(factor, round(width / factor) * factor)
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = max(factor, math.floor(height / beta / factor) * factor)
        w_bar = max(factor, math.floor(width / beta / factor) * factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor
    return int(h_bar), int(w_bar)


def _merge_and_remap_state_dict(
    raw_sd: dict[str, torch.Tensor],
    *,
    expected_keys: set[str],
    lora_scaling: float,
) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    """Merge PEFT LoRA weights and remap transformers 4.x VideoReward keys to active model."""
    uses_lang_prefix = any(k.startswith("model.language_model.") for k in expected_keys)
    merged: dict[str, torch.Tensor] = {}
    rm_head_weight: torch.Tensor | None = None

    for key, val in raw_sd.items():
        if ".lora_A." in key or ".lora_B." in key:
            continue
        clean = key.removeprefix("base_model.model.")
        if clean == "rm_head.weight":
            rm_head_weight = val
            continue
        if clean.endswith(".base_layer.weight"):
            prefix = key[: -len(".base_layer.weight")]
            lora_a = raw_sd[f"{prefix}.lora_A.default.weight"]
            lora_b = raw_sd[f"{prefix}.lora_B.default.weight"]
            val = (val.float() + lora_scaling * (lora_b.float() @ lora_a.float())).to(val.dtype)
            clean = clean[: -len(".base_layer.weight")] + ".weight"
        elif clean.endswith(".base_layer.bias"):
            clean = clean[: -len(".base_layer.bias")] + ".bias"

        if uses_lang_prefix:
            if clean.startswith("visual."):
                clean = "model." + clean
            elif clean.startswith("model."):
                clean = "model.language_model." + clean[len("model.") :]
        merged[clean] = val

    if rm_head_weight is None:
        raise KeyError("rm_head.weight not found in VideoReward checkpoint")
    return merged, rm_head_weight


class VideoRewardModel(BaseRewardModel):
    """Frozen KwaiVGI/VideoReward scorer returning VQ, MQ, and TA rewards from video tensors.

    Merges the checkpoint's LoRA adapters into the Qwen2-VL-2B backbone at load time for
    zero-overhead inference and accepts decoded ``[B, 3, T, H, W]`` tensors directly in memory.
    """

    def __init__(self, config: LingBotRewardConfig, *, device: torch.device) -> None:
        self.config = config
        self.device = device
        self.dtype = resolve_dtype(config.dtype)

        root = Path(config.checkpoint_path).resolve()
        # NOTE: Official KwaiVGI/VideoReward stores weights under `checkpoint-11352/model.pth`.
        # Update this subpath if using a custom fine-tuned VideoReward checkpoint step.
        ckpt_dir = root / "checkpoint-11352"
        base_dir = self._resolve_base_dir(root)
        lora_scaling, self.norm_stats = self._load_metadata(root)
        self.backbone, self.rm_head = self._load_model(ckpt_dir, base_dir, lora_scaling)
        self.processor, self.special_token_ids = self._load_processor(ckpt_dir, base_dir)

    def _resolve_base_dir(self, root: Path) -> Path:
        base_dir = (
            Path(self.config.base_model_path).resolve()
            if self.config.base_model_path
            else root.parent / "Qwen2-VL-2B-Instruct"
        )
        if not base_dir.is_dir():
            raise FileNotFoundError(
                f"Qwen2-VL base config directory not found at {base_dir}; "
                "set reward.base_model_path explicitly."
            )
        return base_dir

    @staticmethod
    def _load_metadata(root: Path) -> tuple[float, dict[str, float]]:
        meta_path = root / "model_config.json"
        meta: dict[str, Any] = json.loads(meta_path.read_text()) if meta_path.is_file() else {}
        peft_cfg = meta.get("peft_lora_config", {})
        lora_scaling = float(peft_cfg.get("lora_alpha", 128)) / float(peft_cfg.get("lora_r", 64))
        norm_stats = dict(_DEFAULT_NORM)
        norm_stats.update(meta.get("inference_config", {}))
        return lora_scaling, norm_stats

    def _load_model(
        self,
        ckpt_dir: Path,
        base_dir: Path,
        lora_scaling: float,
    ) -> tuple[Qwen2VLForConditionalGeneration, nn.Linear]:
        raw_sd = torch.load(ckpt_dir / "model.pth", map_location="cpu", weights_only=True)
        vocab_size = int(raw_sd["base_model.model.model.embed_tokens.weight"].shape[0])

        qwen_cfg = AutoConfig.from_pretrained(str(base_dir), local_files_only=True)
        if hasattr(qwen_cfg, "text_config"):
            qwen_cfg.text_config.vocab_size = vocab_size
            hidden_size = int(qwen_cfg.text_config.hidden_size)
        else:
            qwen_cfg.vocab_size = vocab_size
            hidden_size = int(qwen_cfg.hidden_size)

        backbone = Qwen2VLForConditionalGeneration(qwen_cfg)
        merged_sd, rm_head_w = _merge_and_remap_state_dict(
            raw_sd,
            expected_keys=set(backbone.state_dict().keys()),
            lora_scaling=lora_scaling,
        )
        del raw_sd
        backbone.load_state_dict(merged_sd, strict=True)
        del merged_sd
        backbone.to(device=self.device, dtype=self.dtype).eval().requires_grad_(False)

        rm_head = nn.Linear(hidden_size, 1, bias=False)
        rm_head.weight.data.copy_(rm_head_w)
        rm_head.to(device=self.device, dtype=self.dtype).eval().requires_grad_(False)
        return backbone, rm_head

    @staticmethod
    def _load_processor(
        ckpt_dir: Path,
        base_dir: Path,
    ) -> tuple[Any, tuple[int, int, int]]:
        processor = AutoProcessor.from_pretrained(str(base_dir), local_files_only=True)
        tokenizer_dir = ckpt_dir / "tokenizer"
        if tokenizer_dir.is_dir():
            processor.tokenizer = AutoTokenizer.from_pretrained(
                str(tokenizer_dir), local_files_only=True
            )
        special_ids = (
            int(processor.tokenizer.convert_tokens_to_ids("<|VQ_reward|>")),
            int(processor.tokenizer.convert_tokens_to_ids("<|MQ_reward|>")),
            int(processor.tokenizer.convert_tokens_to_ids("<|TA_reward|>")),
        )
        return processor, special_ids

    def _prepare_video_clip(
        self,
        video: torch.Tensor,
        *,
        source_fps: float,
    ) -> torch.Tensor:
        """Subsample & smart-resize ``[3, T, H, W]`` ``[0, 1]`` -> ``uint8[T', 3, H', W']``."""
        _, num_frames, height, width = video.shape
        duration = max(num_frames / max(source_fps, 1e-3), 1.0 / max(self.config.fps, 1e-3))
        target_frames = max(2, round(duration * self.config.fps))
        target_frames = min(num_frames, target_frames)
        # Qwen2-VL temporal patch size is 2; round down to an even frame count >= 2.
        if target_frames >= 2 and target_frames % 2 == 1:
            target_frames = target_frames - 1 if target_frames > 2 else 2

        indices = torch.linspace(0, num_frames - 1, steps=target_frames, device=video.device)
        sampled = video[:, indices.round().long().clamp(0, num_frames - 1)]  # [3, T', H, W]
        sampled = sampled.permute(1, 0, 2, 3).float()  # [T', 3, H, W]

        h_bar, w_bar = _smart_resize(
            height, width, max_pixels=self.config.max_frame_pixels
        )
        if (height, width) != (h_bar, w_bar):
            sampled = F.interpolate(
                sampled, size=(h_bar, w_bar), mode="bilinear", align_corners=False, antialias=True
            )
        return sampled.clamp(0.0, 1.0).mul(255.0).round().to(torch.uint8).cpu()

    @torch.no_grad()
    def score(
        self,
        videos: torch.Tensor,
        prompts: Sequence[str],
        *,
        source_fps: float = 24.0,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        bsz = videos.shape[0]
        if len(prompts) != bsz:
            raise ValueError(f"prompts length ({len(prompts)}) != video batch size ({bsz})")

        texts: list[str] = []
        video_list: list[torch.Tensor] = []
        for idx in range(bsz):
            chat = [
                {
                    "role": "user",
                    "content": [
                        {"type": "video"},
                        {
                            "type": "text",
                            "text": DETAILED_PROMPT_WITH_SPECIAL_TOKEN.format(
                                text_prompt=prompts[idx]
                            ),
                        },
                    ],
                }
            ]
            texts.append(
                self.processor.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
            )
            video_list.append(self._prepare_video_clip(videos[idx], source_fps=source_fps))

        batch = self.processor(
            text=texts,
            videos=video_list,
            padding=True,
            return_tensors="pt",
        ).to(self.device)

        outputs = self.backbone(**batch, output_hidden_states=True)
        hidden = outputs.hidden_states[-1]
        token_scores = self.rm_head(hidden).squeeze(-1).float()  # [B, L]

        input_ids = batch["input_ids"]
        vq_id, mq_id, ta_id = self.special_token_ids
        vq = token_scores[input_ids == vq_id].view(bsz)
        mq = token_scores[input_ids == mq_id].view(bsz)
        ta = token_scores[input_ids == ta_id].view(bsz)

        if self.config.use_norm:
            vq = (vq - self.norm_stats["VQ_mean"]) / self.norm_stats["VQ_std"]
            mq = (mq - self.norm_stats["MQ_mean"]) / self.norm_stats["MQ_std"]
            ta = (ta - self.norm_stats["TA_mean"]) / self.norm_stats["TA_std"]

        total = (
            self.config.vq_weight * vq
            + self.config.mq_weight * mq
            + self.config.ta_weight * ta
        )
        metrics = {
            "reward/vq": vq.detach().mean(),
            "reward/mq": mq.detach().mean(),
            "reward/ta": ta.detach().mean(),
        }
        return total, metrics


__all__ = ["BaseRewardModel", "DETAILED_PROMPT_WITH_SPECIAL_TOKEN", "VideoRewardModel"]

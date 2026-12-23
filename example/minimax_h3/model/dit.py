"""Pure-PyTorch white-box MiniMax-H3 (31B) Audio-Video DiT (zero diffusers)."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from core.distributed import ContextParallel, TensorParallel

try:
    import flash_attn_interface

    FLASH_ATTN_3_AVAILABLE = True
except ModuleNotFoundError:
    FLASH_ATTN_3_AVAILABLE = False

try:
    import flash_attn

    FLASH_ATTN_2_AVAILABLE = True
except ModuleNotFoundError:
    FLASH_ATTN_2_AVAILABLE = False


# Per-row modality tags: 0 = video, 1 = text, 2 = audio.
MINIMAX_H3_MODALITY_NUM = 3


@dataclass(slots=True)
class MiniMaxH3DiTConfig:
    num_attention_heads: int = 56
    attention_head_dim: int = 128
    hidden_size: int = 5376
    num_layers: int = 50
    num_refiner_layers: int = 2
    ffn_dim: int = 14336
    in_channels: int = 24
    audio_in_channels: int = 32
    patch_size: tuple[int, int, int] = (1, 2, 2)
    text_dim: int = 5120
    freq_dim: int = 256
    time_embed_hidden_dim: int = 5376
    time_embed_dim: int = 2688
    rope_freq_dim: int = 16
    rope_theta: float = 10000.0
    norm_eps: float = 1e-5
    qk_norm_eps: float = 1e-5
    final_norm_eps: float = 1e-5

    @classmethod
    def from_json(cls, path: Path) -> MiniMaxH3DiTConfig:
        raw = json.loads(path.read_text(encoding="utf-8"))
        kwargs: dict[str, Any] = {}
        for field_name in cls.__dataclass_fields__:
            if field_name in raw:
                val = raw[field_name]
                if isinstance(val, list):
                    val = tuple(val)
                kwargs[field_name] = val
        return cls(**kwargs)


def _sinusoidal_timesteps(
    timesteps: torch.Tensor,
    num_channels: int,
    max_period: int = 10000,
) -> torch.Tensor:
    half_dim = num_channels // 2
    exponent = (
        -math.log(max_period)
        * torch.arange(half_dim, dtype=torch.float32, device=timesteps.device)
        / half_dim
    )
    emb = timesteps[:, None].float() * torch.exp(exponent)[None, :]
    return torch.cat([torch.cos(emb), torch.sin(emb)], dim=-1)


class _Timesteps(nn.Module):
    def __init__(self, num_channels: int) -> None:
        super().__init__()
        self.num_channels = num_channels

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        return _sinusoidal_timesteps(timesteps, self.num_channels)


class _TimestepEmbedding(nn.Module):
    def __init__(self, in_channels: int, time_embed_dim: int, out_dim: int) -> None:
        super().__init__()
        self.linear_1 = nn.Linear(in_channels, time_embed_dim, bias=True)
        self.act = nn.SiLU()
        self.linear_2 = nn.Linear(time_embed_dim, out_dim, bias=True)

    def forward(self, sample: torch.Tensor) -> torch.Tensor:
        return self.linear_2(self.act(self.linear_1(sample)))


class _SwiGLU(nn.Module):
    def __init__(self, dim_in: int, dim_out: int, bias: bool = False) -> None:
        super().__init__()
        self.w_val = nn.Linear(dim_in, dim_out, bias=bias)
        self.w_gate = nn.Linear(dim_in, dim_out, bias=bias)
        self.activation = nn.SiLU()

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.w_val(hidden_states) * self.activation(self.w_gate(hidden_states))


class _FeedForward(nn.Module):
    def __init__(self, dim: int, inner_dim: int, bias: bool = False) -> None:
        super().__init__()
        self.net = nn.ModuleList(
            [
                _SwiGLU(dim, inner_dim, bias=bias),
                nn.Dropout(0.0),
                nn.Linear(inner_dim, dim, bias=bias),
            ]
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        for module in self.net:
            hidden_states = module(hidden_states)
        return hidden_states


def _apply_rotary_emb(
    hidden_states: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    rotary_dim = cos.shape[-1]
    hidden_states_rotary = hidden_states[..., :rotary_dim]
    hidden_states_pass = hidden_states[..., rotary_dim:]

    cos = cos.to(hidden_states.dtype)[None, :, None, :]
    sin = sin.to(hidden_states.dtype)[None, :, None, :]
    x1, x2 = hidden_states_rotary.chunk(2, dim=-1)
    hidden_states_rotated = torch.cat((-x2, x1), dim=-1)
    hidden_states_rotary = hidden_states_rotary * cos + hidden_states_rotated * sin
    return torch.cat((hidden_states_rotary, hidden_states_pass), dim=-1).contiguous()


def _run_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    attention_mask: torch.Tensor | None = None,
    backend: str = "native",
) -> torch.Tensor:
    """Dispatch self-attention over ``[B, S, H, D]`` tensors."""
    if attention_mask is None and query.device.type == "cuda" and backend != "native":
        if FLASH_ATTN_3_AVAILABLE and backend in ("flash", "flash_3", "auto"):
            return flash_attn_interface.flash_attn_func(query, key, value)
        if FLASH_ATTN_2_AVAILABLE and backend in ("flash", "flash_2", "auto"):
            return flash_attn.flash_attn_func(query, key, value)
    out = F.scaled_dot_product_attention(
        query.transpose(1, 2),
        key.transpose(1, 2),
        value.transpose(1, 2),
        attn_mask=attention_mask,
        dropout_p=0.0,
        is_causal=False,
    )
    return out.transpose(1, 2)


class MiniMaxH3RotaryPosEmbed(nn.Module):
    """3-axis rotary embedding over ``(t, h, w)`` coordinates of the packed sequence."""

    def __init__(self, rope_freq_dim: int = 16, rope_theta: float = 10000.0) -> None:
        super().__init__()
        self.rope_freq_dim = rope_freq_dim
        self.rope_theta = rope_theta
        inv_freq = 1.0 / (
            rope_theta
            ** (torch.arange(0, 2 * rope_freq_dim, 2, dtype=torch.float32) / (2 * rope_freq_dim))
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, position_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        position_ids = position_ids.to(torch.float32)
        freqs = position_ids.unsqueeze(-1) * self.inv_freq.view(1, 1, -1)
        freqs_t, freqs_h, freqs_w = freqs.unbind(dim=1)
        freqs = torch.cat((freqs_t, freqs_h, freqs_w), dim=-1)
        freqs = torch.cat((freqs, freqs), dim=-1)
        return freqs.cos(), freqs.sin()


class MiniMaxH3AdaLayerNormModulation(nn.Module):
    """Project timestep embedding into 6 per-(timestep, modality) AdaLN modulations."""

    def __init__(self, time_embed_dim: int, hidden_size: int) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.linear = nn.Linear(
            time_embed_dim, 6 * hidden_size * MINIMAX_H3_MODALITY_NUM, bias=True
        )

    def forward(self, temb: torch.Tensor) -> tuple[torch.Tensor, ...]:
        temb = self.linear(F.silu(temb).to(self.linear.weight.dtype))
        temb = temb.view(-1, 6 * self.hidden_size)
        return temb.chunk(6, dim=-1)


class MiniMaxH3AdaLayerNormOut(nn.Module):
    """Final per-row shift/scale modulated RMSNorm."""

    def __init__(self, hidden_size: int, time_embed_dim: int, eps: float) -> None:
        super().__init__()
        self.norm = nn.RMSNorm(hidden_size, eps=eps)
        self.linear = nn.Linear(time_embed_dim, 2 * hidden_size, bias=True)

    def forward(
        self,
        hidden_states: torch.Tensor,
        temb: torch.Tensor,
        timestep_indices: torch.Tensor,
    ) -> torch.Tensor:
        shift, scale = self.linear(F.silu(temb).to(self.linear.weight.dtype)).chunk(2, dim=-1)
        hidden_states = self.norm(hidden_states)
        return hidden_states * (1.0 + scale.index_select(0, timestep_indices)) + shift.index_select(
            0, timestep_indices
        )


class MiniMaxH3Attention(nn.Module):
    """Full self-attention over the packed multimodal sequence."""

    def __init__(
        self,
        hidden_size: int,
        heads: int,
        dim_head: int,
        qk_norm_eps: float = 1e-5,
    ) -> None:
        super().__init__()
        self.heads = heads
        self.head_dim = dim_head
        self.inner_dim = heads * dim_head
        self.attention_backend = "native"

        self.to_q = nn.Linear(hidden_size, self.inner_dim, bias=False)
        self.to_k = nn.Linear(hidden_size, self.inner_dim, bias=False)
        self.to_v = nn.Linear(hidden_size, self.inner_dim, bias=False)
        self.norm_q = nn.RMSNorm(dim_head, eps=qk_norm_eps)
        self.norm_k = nn.RMSNorm(dim_head, eps=qk_norm_eps)
        self.to_out = nn.ModuleList(
            [nn.Linear(self.inner_dim, hidden_size, bias=False), nn.Dropout(0.0)]
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        rotary_emb: tuple[torch.Tensor, torch.Tensor] | None = None,
        attention_mask: torch.Tensor | None = None,
        cp: ContextParallel | None = None,
    ) -> torch.Tensor:
        query = self.norm_q(self.to_q(hidden_states).unflatten(-1, (-1, self.head_dim)))
        key = self.norm_k(self.to_k(hidden_states).unflatten(-1, (-1, self.head_dim)))
        value = self.to_v(hidden_states).unflatten(-1, (-1, self.head_dim))

        if rotary_emb is not None:
            query = _apply_rotary_emb(query, *rotary_emb)
            key = _apply_rotary_emb(key, *rotary_emb)

        if cp is not None and cp.enabled:
            query = cp.sequence_to_head(query)
            key = cp.sequence_to_head(key)
            value = cp.sequence_to_head(value)

        out = _run_attention(
            query,
            key,
            value,
            attention_mask=attention_mask,
            backend=self.attention_backend,
        )
        if cp is not None and cp.enabled:
            out = cp.head_to_sequence(out)

        out = out.flatten(2, 3).type_as(query)
        out = self.to_out[0](out)
        return self.to_out[1](out)


class MiniMaxH3TokenRefinerBlock(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_attention_heads: int,
        attention_head_dim: int,
        ffn_dim: int,
        norm_eps: float,
        qk_norm_eps: float,
    ) -> None:
        super().__init__()
        self.norm1 = nn.RMSNorm(hidden_size, eps=norm_eps)
        self.attn = MiniMaxH3Attention(
            hidden_size=hidden_size,
            heads=num_attention_heads,
            dim_head=attention_head_dim,
            qk_norm_eps=qk_norm_eps,
        )
        self.norm2 = nn.RMSNorm(hidden_size, eps=norm_eps)
        self.ff = _FeedForward(hidden_size, inner_dim=ffn_dim, bias=False)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states = hidden_states + self.attn(self.norm1(hidden_states))
        hidden_states = hidden_states + self.ff(self.norm2(hidden_states))
        return hidden_states


class MiniMaxH3TokenRefiner(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_attention_heads: int,
        attention_head_dim: int,
        ffn_dim: int,
        num_layers: int,
        norm_eps: float,
        qk_norm_eps: float,
        final_norm_eps: float,
    ) -> None:
        super().__init__()
        self.refiner_blocks = nn.ModuleList(
            [
                MiniMaxH3TokenRefinerBlock(
                    hidden_size=hidden_size,
                    num_attention_heads=num_attention_heads,
                    attention_head_dim=attention_head_dim,
                    ffn_dim=ffn_dim,
                    norm_eps=norm_eps,
                    qk_norm_eps=qk_norm_eps,
                )
                for _ in range(num_layers)
            ]
        )
        self.final_norm = nn.RMSNorm(hidden_size, eps=final_norm_eps)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        for block in self.refiner_blocks:
            hidden_states = block(hidden_states)
        return self.final_norm(hidden_states)


class MiniMaxH3TransformerBlock(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_attention_heads: int,
        attention_head_dim: int,
        ffn_dim: int,
        time_embed_dim: int,
        norm_eps: float,
        qk_norm_eps: float,
    ) -> None:
        super().__init__()
        self.norm1 = nn.RMSNorm(hidden_size, eps=norm_eps)
        self.attn = MiniMaxH3Attention(
            hidden_size=hidden_size,
            heads=num_attention_heads,
            dim_head=attention_head_dim,
            qk_norm_eps=qk_norm_eps,
        )
        self.norm2 = nn.RMSNorm(hidden_size, eps=norm_eps)
        self.ff = _FeedForward(hidden_size, inner_dim=ffn_dim, bias=False)
        self.adaln_proj = MiniMaxH3AdaLayerNormModulation(
            time_embed_dim=time_embed_dim, hidden_size=hidden_size
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        temb: torch.Tensor,
        adaln_indices: torch.Tensor,
        rotary_emb: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None = None,
        cp: ContextParallel | None = None,
    ) -> torch.Tensor:
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaln_proj(temb)

        residual = hidden_states
        norm_hidden_states = self.norm1(hidden_states)
        norm_hidden_states = norm_hidden_states * (
            1.0 + scale_msa.index_select(0, adaln_indices)
        ) + shift_msa.index_select(0, adaln_indices)
        attn_output = self.attn(norm_hidden_states, rotary_emb, attention_mask, cp=cp)
        hidden_states = residual + gate_msa.index_select(0, adaln_indices) * attn_output

        residual = hidden_states
        norm_hidden_states = self.norm2(hidden_states)
        norm_hidden_states = norm_hidden_states * (
            1.0 + scale_mlp.index_select(0, adaln_indices)
        ) + shift_mlp.index_select(0, adaln_indices)
        ff_output = self.ff(norm_hidden_states)
        return residual + gate_mlp.index_select(0, adaln_indices) * ff_output


class MiniMaxH3DiT(nn.Module):
    """Pure-PyTorch MiniMax-H3 Transformer3DModel with exact checkpoint key parity."""

    _keep_in_fp32_modules = (
        "proj_in",
        "audio_proj_in",
        "time_embedder",
        "proj_out",
        "audio_proj_out",
        "rope",
    )

    def __init__(self, config: MiniMaxH3DiTConfig | None = None, **kwargs: Any) -> None:
        super().__init__()
        cfg = config if config is not None else MiniMaxH3DiTConfig(**kwargs)
        self.config = cfg

        video_patch_dim = cfg.in_channels * math.prod(cfg.patch_size)
        self.proj_in = nn.Linear(video_patch_dim, cfg.hidden_size, bias=True)
        self.audio_proj_in = nn.Linear(cfg.audio_in_channels, cfg.hidden_size, bias=True)
        self.context_embedder = nn.Linear(cfg.text_dim, cfg.hidden_size, bias=True)

        self.time_proj = _Timesteps(num_channels=cfg.freq_dim)
        self.time_embedder = _TimestepEmbedding(
            in_channels=cfg.freq_dim,
            time_embed_dim=cfg.time_embed_hidden_dim,
            out_dim=cfg.time_embed_dim,
        )
        self.rope = MiniMaxH3RotaryPosEmbed(
            rope_freq_dim=cfg.rope_freq_dim, rope_theta=cfg.rope_theta
        )
        self.token_refiner = MiniMaxH3TokenRefiner(
            hidden_size=cfg.hidden_size,
            num_attention_heads=cfg.num_attention_heads,
            attention_head_dim=cfg.attention_head_dim,
            ffn_dim=cfg.ffn_dim,
            num_layers=cfg.num_refiner_layers,
            norm_eps=cfg.norm_eps,
            qk_norm_eps=cfg.qk_norm_eps,
            final_norm_eps=cfg.final_norm_eps,
        )
        self.transformer_blocks = nn.ModuleList(
            [
                MiniMaxH3TransformerBlock(
                    hidden_size=cfg.hidden_size,
                    num_attention_heads=cfg.num_attention_heads,
                    attention_head_dim=cfg.attention_head_dim,
                    ffn_dim=cfg.ffn_dim,
                    time_embed_dim=cfg.time_embed_dim,
                    norm_eps=cfg.norm_eps,
                    qk_norm_eps=cfg.qk_norm_eps,
                )
                for _ in range(cfg.num_layers)
            ]
        )
        self.norm_out = MiniMaxH3AdaLayerNormOut(
            hidden_size=cfg.hidden_size,
            time_embed_dim=cfg.time_embed_dim,
            eps=cfg.final_norm_eps,
        )
        self.proj_out = nn.Linear(cfg.hidden_size, video_patch_dim, bias=True)
        self.audio_proj_out = nn.Linear(cfg.hidden_size, cfg.audio_in_channels, bias=True)
        self._cp: ContextParallel | None = None
        self._tp_size: int = 1

    def enable_context_parallel(self, cp: ContextParallel) -> MiniMaxH3DiT:
        if cp.enabled and self.config.num_attention_heads % (self._tp_size * cp.size) != 0:
            raise ValueError(
                f"num_attention_heads ({self.config.num_attention_heads}) must be divisible "
                f"by tp * cp ({self._tp_size} * {cp.size})"
            )
        self._cp = cp
        return self

    def enable_tensor_parallel(self, tp: TensorParallel) -> MiniMaxH3DiT:
        if not tp.enabled:
            return self
        if self.config.num_attention_heads % tp.size != 0:
            raise ValueError(
                f"num_attention_heads ({self.config.num_attention_heads}) must be divisible "
                f"by tp ({tp.size})"
            )
        if self.config.ffn_dim % tp.size != 0:
            raise ValueError(
                f"ffn_dim ({self.config.ffn_dim}) must be divisible by tp ({tp.size})"
            )
        self._tp_size = tp.size
        for block in (*self.token_refiner.refiner_blocks, *self.transformer_blocks):
            tp.apply_linear_pair(
                block.attn,
                colwise_names=("to_q", "to_k", "to_v"),
                rowwise_names=("to_out.0",),
            )
            tp.apply_linear_pair(
                block.ff,
                colwise_names=("net.0.w_val", "net.0.w_gate"),
                rowwise_names=("net.2",),
            )
        return self

    @staticmethod
    def convert_pretrained_state_dict(
        state_dict: dict[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        """Split fused official SwiGLU ``*.ff.net.0.proj.*`` weights into ``w_val`` / ``w_gate``."""
        converted: dict[str, torch.Tensor] = {}
        for key, value in state_dict.items():
            if ".ff.net.0.proj." in key:
                w_val, w_gate = value.chunk(2, dim=0)
                converted[key.replace(".ff.net.0.proj.", ".ff.net.0.w_val.")] = w_val.contiguous()
                converted[key.replace(".ff.net.0.proj.", ".ff.net.0.w_gate.")] = w_gate.contiguous()
            else:
                converted[key] = value
        return converted

    @classmethod
    def from_config_dir(cls, model_dir: str | Path) -> MiniMaxH3DiT:
        path = Path(model_dir)
        cfg_file = path / "config.json" if path.is_dir() else path
        return cls(MiniMaxH3DiTConfig.from_json(cfg_file))

    def set_attention_backend(self, backend: str) -> None:
        for module in self.modules():
            if isinstance(module, MiniMaxH3Attention):
                module.attention_backend = backend

    def _apply(self, fn, recurse: bool = True):
        """Restore derived FP32 RoPE inv_freq after device moves or meta materialization."""
        super()._apply(fn, recurse=recurse)
        frequency_indices = torch.arange(
            0,
            2 * self.config.rope_freq_dim,
            2,
            dtype=torch.float32,
            device=self.rope.inv_freq.device,
        )
        self.rope.inv_freq = 1.0 / self.config.rope_theta ** (
            frequency_indices / (2 * self.config.rope_freq_dim)
        )
        return self

    def forward(
        self,
        hidden_states: torch.Tensor,
        audio_hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        timestep: torch.Tensor,
        timestep_indices: torch.Tensor,
        token_tags: torch.Tensor,
        position_ids: torch.Tensor,
        video_indices: torch.Tensor,
        audio_indices: torch.Tensor,
        text_indices: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if position_ids.ndim != 2 or position_ids.shape[-1] != 3:
            raise ValueError(
                f"`position_ids` must be (seq_len, 3), got {list(position_ids.shape)}."
            )
        sequence_length = position_ids.shape[0]
        if token_tags.shape != (sequence_length,) or timestep_indices.shape != (sequence_length,):
            raise ValueError("`token_tags` and `timestep_indices` must match `position_ids`.")

        rotary_emb = self.rope(position_ids)

        video_embeds = self.proj_in(hidden_states.to(self.proj_in.weight.dtype))
        audio_embeds = self.audio_proj_in(audio_hidden_states.to(self.audio_proj_in.weight.dtype))
        text_embeds = self.context_embedder(
            encoder_hidden_states.to(self.context_embedder.weight.dtype)
        )
        text_embeds = self.token_refiner(text_embeds)

        packed = text_embeds.new_zeros((text_embeds.shape[0], sequence_length, text_embeds.shape[-1]))
        packed = packed.index_copy(1, text_indices, text_embeds)
        packed = packed.index_copy(1, video_indices, video_embeds.to(text_embeds.dtype))
        packed = packed.index_copy(1, audio_indices, audio_embeds.to(text_embeds.dtype))

        temb = self.time_proj(timestep)
        temb = self.time_embedder(temb.to(self.time_embedder.linear_1.weight.dtype))
        adaln_indices = timestep_indices * MINIMAX_H3_MODALITY_NUM + token_tags.clamp(min=0)

        attention_mask = None
        is_pad = token_tags < 0

        cp = self._cp if (self._cp is not None and self._cp.enabled) else None
        pad_size = 0
        cos, sin = rotary_emb
        local_timestep_indices = timestep_indices
        if cp is not None:
            pad_size = (cp.size - (sequence_length % cp.size)) % cp.size
            if pad_size > 0:
                packed = F.pad(packed, (0, 0, 0, pad_size))
                cos = F.pad(cos, (0, 0, 0, pad_size))
                sin = F.pad(sin, (0, 0, 0, pad_size))
                adaln_indices = F.pad(adaln_indices, (0, pad_size), value=0)
                local_timestep_indices = F.pad(local_timestep_indices, (0, pad_size), value=0)
                is_pad = torch.cat(
                    (is_pad, torch.ones(pad_size, dtype=torch.bool, device=is_pad.device))
                )
            if bool(is_pad.any()):
                attention_mask = is_pad[None, :] == is_pad[:, None]
            (packed,) = cp.shard(packed, dims=1)
            cos, sin, adaln_indices, local_timestep_indices = cp.shard(
                cos, sin, adaln_indices, local_timestep_indices, dims=0
            )
            rotary_emb = (cos, sin)
        elif bool(is_pad.any()):
            attention_mask = is_pad[None, :] == is_pad[:, None]

        for block in self.transformer_blocks:
            packed = block(packed, temb, adaln_indices, rotary_emb, attention_mask, cp=cp)

        packed = self.norm_out(packed, temb, local_timestep_indices).to(self.proj_out.weight.dtype)
        if cp is not None:
            (packed,) = cp.gather(packed, dims=1)
            if pad_size > 0:
                packed = packed[:, :-pad_size]
        video_output = self.proj_out(packed).index_select(1, video_indices)
        audio_output = self.audio_proj_out(packed).index_select(1, audio_indices)
        return (video_output, audio_output)


__all__ = ["MiniMaxH3DiT", "MiniMaxH3DiTConfig"]

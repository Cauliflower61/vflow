"""Pure-PyTorch εar-VAE audio VAE for MAGI-2 (44.1 kHz stereo <-> 64-ch latents at /1024).

Adapted from SandAI-org/MAGI-2 (Apache 2.0) with an exact SDPA fallback when ``flash_attn``
is unavailable or running on CPU.
"""

from __future__ import annotations

import math
from functools import reduce
from pathlib import Path

import torch
import torch.nn.functional as F
from einops import rearrange
from safetensors.torch import load_file
from torch import nn
from torch.nn.utils import weight_norm

try:
    from flash_attn import flash_attn_func as _flash_attn_func
except ImportError:
    _flash_attn_func = None


def _wn_conv1d(*args, **kwargs) -> nn.Module:
    return weight_norm(nn.Conv1d(*args, **kwargs))


def _wn_conv_transpose1d(*args, **kwargs) -> nn.Module:
    return weight_norm(nn.ConvTranspose1d(*args, **kwargs))


class SnakeBeta(nn.Module):
    """``x + (1 / beta) * sin^2(alpha * x)`` with log-parameterized per-channel alpha/beta."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.alpha = nn.Parameter(torch.zeros(channels))
        self.beta = nn.Parameter(torch.zeros(channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        alpha = torch.exp(self.alpha.unsqueeze(0).unsqueeze(-1))
        beta = torch.exp(self.beta.unsqueeze(0).unsqueeze(-1))
        return x + (1.0 / (beta + 1e-9)) * torch.pow(torch.sin(x * alpha), 2)


class ResidualUnit(nn.Module):
    def __init__(self, channels: int, dilation: int) -> None:
        super().__init__()
        act = SnakeBeta(channels)
        padding = (dilation * (7 - 1)) // 2
        self.layers = nn.Sequential(
            act,
            _wn_conv1d(channels, channels, kernel_size=7, dilation=dilation, padding=padding),
            act,
            _wn_conv1d(channels, channels, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.layers(x)


class EncoderBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            ResidualUnit(in_channels, dilation=1),
            ResidualUnit(in_channels, dilation=3),
            ResidualUnit(in_channels, dilation=9),
            SnakeBeta(in_channels),
            _wn_conv1d(
                in_channels,
                out_channels,
                kernel_size=2 * stride,
                stride=stride,
                padding=math.ceil(stride / 2),
            ),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class DecoderBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            SnakeBeta(in_channels),
            _wn_conv_transpose1d(
                in_channels,
                out_channels,
                kernel_size=2 * stride,
                stride=stride,
                padding=math.ceil(stride / 2),
            ),
            ResidualUnit(out_channels, dilation=1),
            ResidualUnit(out_channels, dilation=3),
            ResidualUnit(out_channels, dilation=9),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class OobleckEncoder(nn.Module):
    def __init__(
        self,
        in_channels: int,
        channels: int,
        latent_dim: int,
        c_mults: list[int],
        strides: list[int],
    ) -> None:
        super().__init__()
        widths = [channels * m for m in [1] + c_mults]
        layers: list[nn.Module] = [_wn_conv1d(in_channels, widths[0], kernel_size=7, padding=3)]
        layers += [
            EncoderBlock(widths[i], widths[i + 1], strides[i]) for i in range(len(strides))
        ]
        layers += [
            SnakeBeta(widths[-1]),
            _wn_conv1d(widths[-1], latent_dim, kernel_size=3, padding=1),
        ]
        self.layers = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class OobleckDecoder(nn.Module):
    def __init__(
        self,
        out_channels: int,
        channels: int,
        latent_dim: int,
        c_mults: list[int],
        strides: list[int],
    ) -> None:
        super().__init__()
        widths = [channels * m for m in [1] + c_mults]
        layers: list[nn.Module] = [_wn_conv1d(latent_dim, widths[-1], kernel_size=7, padding=3)]
        layers += [
            DecoderBlock(widths[i], widths[i - 1], strides[i - 1])
            for i in range(len(strides), 0, -1)
        ]
        layers += [
            SnakeBeta(widths[0]),
            _wn_conv1d(widths[0], out_channels, kernel_size=7, padding=3, bias=False),
        ]
        self.layers = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class RotaryEmbedding(nn.Module):
    def __init__(self, dim: int, base: float = 10000.0) -> None:
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq)

    def forward_from_seq_len(self, seq_len: int) -> torch.Tensor:
        with torch.amp.autocast(self.inv_freq.device.type, enabled=False):
            t = torch.arange(seq_len, device=self.inv_freq.device, dtype=torch.float32)
            freqs = torch.einsum("i , j -> i j", t, self.inv_freq)
            return torch.cat((freqs, freqs), dim=-1)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x = rearrange(x, "... (j d) -> ... j d", j=2)
    x1, x2 = x.unbind(dim=-2)
    return torch.cat((-x2, x1), dim=-1)


def _apply_rotary_pos_emb(t: torch.Tensor, freqs: torch.Tensor) -> torch.Tensor:
    out_dtype = t.dtype
    dtype = reduce(torch.promote_types, (t.dtype, freqs.dtype, torch.float32))
    rot_dim, seq_len = freqs.shape[-1], t.shape[-2]
    freqs, t = freqs.to(dtype), t.to(dtype)
    freqs = freqs[-seq_len:, :]
    t_rot, t_unrotated = t[..., :rot_dim], t[..., rot_dim:]
    t_rot = (t_rot * freqs.cos()) + (_rotate_half(t_rot) * freqs.sin())
    return torch.cat((t_rot.to(out_dtype), t_unrotated.to(out_dtype)), dim=-1)


class EarLayerNorm(nn.Module):
    """Bias-less LayerNorm matching εar-VAE checkpoint parameter names (``gamma`` / ``beta``)."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(dim))
        self.register_buffer("beta", torch.zeros(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.layer_norm(x, x.shape[-1:], weight=self.gamma, bias=self.beta)


class GLU(nn.Module):
    def __init__(self, dim_in: int, dim_out: int, activation: nn.Module) -> None:
        super().__init__()
        self.act = activation
        self.proj = nn.Linear(dim_in, dim_out * 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        val, gate = self.proj(x).chunk(2, dim=-1)
        return val * self.act(gate)


class FeedForward(nn.Module):
    def __init__(self, dim: int, mult: int = 4) -> None:
        super().__init__()
        inner_dim = int(dim * mult)
        self.ff = nn.Sequential(
            GLU(dim, inner_dim, nn.SiLU()),
            nn.Identity(),
            nn.Linear(inner_dim, dim),
            nn.Identity(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.ff(x)


class EarAttention(nn.Module):
    def __init__(self, dim: int, dim_heads: int) -> None:
        super().__init__()
        self.num_heads = dim // dim_heads
        self.to_qkv = nn.Linear(dim, dim * 3, bias=False)
        self.to_out = nn.Linear(dim, dim, bias=False)

    def forward(self, x: torch.Tensor, rotary_pos_emb: torch.Tensor) -> torch.Tensor:
        q, k, v = self.to_qkv(x).chunk(3, dim=-1)
        q, k, v = (rearrange(t, "b n (h d) -> b h n d", h=self.num_heads) for t in (q, k, v))

        dtype = q.dtype
        freqs = rotary_pos_emb.to(torch.float32)
        q = _apply_rotary_pos_emb(q.to(torch.float32), freqs).to(dtype)
        k = _apply_rotary_pos_emb(k.to(torch.float32), freqs).to(dtype)

        if _flash_attn_func is not None and x.is_cuda:
            q_fa, k_fa, v_fa = (
                rearrange(t, "b h n d -> b n h d").to(torch.float16) for t in (q, k, v)
            )
            out = _flash_attn_func(q_fa, k_fa, v_fa).to(dtype=x.dtype)
            out = rearrange(out, "b n h d -> b n (h d)")
        else:
            out = F.scaled_dot_product_attention(q, k, v).to(dtype=x.dtype)
            out = rearrange(out, "b h n d -> b n (h d)")
        return self.to_out(out)


class EarTransformerBlock(nn.Module):
    def __init__(self, dim: int, dim_heads: int) -> None:
        super().__init__()
        self.pre_norm = EarLayerNorm(dim)
        self.self_attn = EarAttention(dim, dim_heads)
        self.ff_norm = EarLayerNorm(dim)
        self.ff = FeedForward(dim)

    def forward(self, x: torch.Tensor, rotary_pos_emb: torch.Tensor) -> torch.Tensor:
        x = x + self.self_attn(self.pre_norm(x), rotary_pos_emb)
        return x + self.ff(self.ff_norm(x))


class ContinuousTransformer(nn.Module):
    def __init__(self, dim: int, depth: int, dim_heads: int) -> None:
        super().__init__()
        self.rotary_pos_emb = RotaryEmbedding(max(dim_heads // 2, 32))
        self.layers = nn.ModuleList(
            [EarTransformerBlock(dim, dim_heads) for _ in range(depth)]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rotary_pos_emb = self.rotary_pos_emb.forward_from_seq_len(x.shape[1])
        for layer in self.layers:
            x = layer(x, rotary_pos_emb)
        return x


class EarVAE(nn.Module):
    """44.1 kHz stereo εar-VAE module matching ``ear_vae_44k.pyt`` state dict keys 1:1."""

    def __init__(
        self,
        channels: int = 128,
        latent_dim: int = 64,
        c_mults: tuple[int, ...] = (1, 2, 4, 8, 16),
        strides: tuple[int, ...] = (2, 4, 4, 4, 8),
    ) -> None:
        super().__init__()
        c_mults_list, strides_list = list(c_mults), list(strides)
        self.encoder = OobleckEncoder(2, channels, 2 * latent_dim, c_mults_list, strides_list)
        self.transformers = ContinuousTransformer(latent_dim, depth=2, dim_heads=32)
        self.decoder = OobleckDecoder(2, channels, latent_dim, c_mults_list, strides_list)

    def encode(self, audio: torch.Tensor) -> torch.Tensor:
        """``[B, 2, S] -> [B, latent_dim, S / 1024]`` posterior mean."""
        mean, _ = self.encoder(audio).chunk(2, dim=1)
        return mean

    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        """``[B, latent_dim, A] -> [B, 2, A * 1024]`` waveform."""
        latents = self.transformers(latents.permute(0, 2, 1)).permute(0, 2, 1)
        return self.decoder(latents)


class Magi2AudioVAE:
    """Normalized εar-VAE wrapper between 44.1 kHz stereo waveforms and ``[A, 64]`` latents."""

    sample_rate = 44100
    hop_length = 1024

    def __init__(
        self,
        model_dir: str | Path,
        stats_path: str | Path,
        *,
        device: torch.device,
    ) -> None:
        self.device = device
        self.vae = EarVAE()
        weights = Path(model_dir)
        if weights.is_dir():
            candidate = weights / "pretrained_weight" / "ear_vae_44k.pyt"
            weights = candidate if candidate.is_file() else (weights / "ear_vae_44k.pyt")
        state = torch.load(weights, map_location="cpu", weights_only=False)
        self.vae.load_state_dict(state, strict=True)
        self.vae.to(device).eval().requires_grad_(False)

        stats = load_file(str(stats_path))
        self.mean = stats["mean"].float().to(device).view(1, -1, 1)
        self.std = stats["std"].float().to(device).view(1, -1, 1)

    @torch.no_grad()
    def encode(self, waveform: torch.Tensor) -> torch.Tensor:
        """``[2, S]`` waveform -> ``[S / 1024, 64]`` normalized audio latents."""
        latents = self.vae.encode(waveform[None].float().to(self.device))
        return ((latents - self.mean) / self.std)[0].transpose(0, 1)

    @torch.no_grad()
    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        """``[A, 64]`` normalized audio latents -> ``[2, A * 1024]`` waveform."""
        denorm = latents.transpose(0, 1)[None].float().to(self.device) * self.std + self.mean
        return self.vae.decode(denorm)[0]


__all__ = ["EarVAE", "Magi2AudioVAE"]

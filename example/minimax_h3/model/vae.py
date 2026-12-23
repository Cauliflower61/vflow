"""Pure-PyTorch MiniMax-H3 Video VAE (Causal 3D CNN encoder + ViT decoder, zero diffusers)."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from core.common import CheckpointManager

@dataclass(slots=True)
class MiniMaxH3VideoVAEConfig:
    in_channels: int = 3
    out_channels: int = 3
    latent_channels: int = 24
    block_out_channels: tuple[int, ...] = (128, 256, 256, 512, 512, 1024)
    layers_per_block: int = 2
    spatial_downsample_factors: tuple[int, ...] = (2, 2, 2, 2, 1, 1)
    temporal_downsample_factors: tuple[int, ...] = (1, 2, 2, 1, 1, 1)
    norm_num_groups: int = 32
    norm_eps: float = 1e-6
    spatial_padding_mode: str = "reflect"
    decoder_num_layers: int = 36
    decoder_num_attention_heads: int = 32
    decoder_attention_head_dim: int = 64
    decoder_num_register_tokens: int = 4
    decoder_ffn_mult: int = 4
    decoder_rope_theta: float = 100.0
    decoder_rope_dim_ratio: float = 0.75
    decoder_norm_eps: float = 1e-5
    clip_length: int = 17
    token_drop: int = 3
    latents_mean: tuple[float, ...] = (0.0,) * 24
    latents_std: tuple[float, ...] = (1.0,) * 24

    @classmethod
    def from_json(cls, path: Path) -> MiniMaxH3VideoVAEConfig:
        raw = json.loads(path.read_text(encoding="utf-8"))
        kwargs: dict[str, Any] = {}
        for field_name in cls.__dataclass_fields__:
            if field_name in raw:
                val = raw[field_name]
                if isinstance(val, list):
                    val = tuple(val)
                kwargs[field_name] = val
        return cls(**kwargs)


class _SwiGLU(nn.Module):
    def __init__(self, dim_in: int, dim_out: int, bias: bool = True) -> None:
        super().__init__()
        self.proj = nn.Linear(dim_in, dim_out * 2, bias=bias)
        self.activation = nn.SiLU()

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states, gate = self.proj(hidden_states).chunk(2, dim=-1)
        return hidden_states * self.activation(gate)


class _FeedForward(nn.Module):
    def __init__(self, dim: int, mult: int = 4, bias: bool = True) -> None:
        super().__init__()
        inner_dim = int(dim * mult)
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


class MiniMaxH3VideoCausalConv3d(nn.Conv3d):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int | tuple[int, int, int],
        stride: int | tuple[int, int, int] = 1,
        spatial_padding: int = 0,
        temporal_padding: int = 0,
        spatial_padding_mode: str = "reflect",
    ) -> None:
        super().__init__(in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=0)
        self.spatial_padding = spatial_padding
        self.temporal_padding = temporal_padding
        self.spatial_padding_mode = spatial_padding_mode

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if self.spatial_padding > 0:
            p = self.spatial_padding
            hidden_states = F.pad(
                hidden_states, (p, p, p, p, 0, 0), mode=self.spatial_padding_mode
            )
        if self.temporal_padding > 0:
            hidden_states = F.pad(
                hidden_states, (0, 0, 0, 0, self.temporal_padding, 0), mode="constant"
            )
        return F.conv3d(
            hidden_states,
            self.weight,
            self.bias,
            stride=self.stride,
            padding=0,
            dilation=self.dilation,
        )


class MiniMaxH3VideoGroupNorm(nn.GroupNorm):
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        b, c, t, h, w = hidden_states.shape
        x = hidden_states.permute(0, 2, 1, 3, 4).contiguous().view(b * t, c, 1, h, w)
        x = super().forward(x)
        return x.view(b, t, c, h, w).permute(0, 2, 1, 3, 4).contiguous()


class MiniMaxH3VideoResnetBlock3d(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        norm_num_groups: int = 32,
        norm_eps: float = 1e-6,
        spatial_padding_mode: str = "reflect",
    ) -> None:
        super().__init__()
        self.norm1 = MiniMaxH3VideoGroupNorm(norm_num_groups, in_channels, eps=norm_eps, affine=True)
        self.conv1 = MiniMaxH3VideoCausalConv3d(
            in_channels,
            out_channels,
            kernel_size=3,
            spatial_padding=1,
            temporal_padding=2,
            spatial_padding_mode=spatial_padding_mode,
        )
        self.norm2 = MiniMaxH3VideoGroupNorm(
            norm_num_groups, out_channels, eps=norm_eps, affine=True
        )
        self.conv2 = MiniMaxH3VideoCausalConv3d(
            out_channels,
            out_channels,
            kernel_size=3,
            spatial_padding=1,
            temporal_padding=2,
            spatial_padding_mode=spatial_padding_mode,
        )
        self.conv_shortcut = (
            MiniMaxH3VideoCausalConv3d(in_channels, out_channels, kernel_size=1)
            if in_channels != out_channels
            else None
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.conv1(F.silu(self.norm1(hidden_states)))
        hidden_states = self.conv2(F.silu(self.norm2(hidden_states)))
        if self.conv_shortcut is not None:
            residual = self.conv_shortcut(residual)
        return residual + hidden_states


class MiniMaxH3VideoDownsample3d(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        temporal_stride: int = 1,
        spatial_stride: int = 2,
        spatial_padding_mode: str = "reflect",
    ) -> None:
        super().__init__()
        self.spatial_stride = spatial_stride
        self.spatial_padding_mode = spatial_padding_mode
        self.conv = MiniMaxH3VideoCausalConv3d(
            in_channels,
            out_channels,
            kernel_size=3,
            stride=(temporal_stride, spatial_stride, spatial_stride),
            spatial_padding=0,
            temporal_padding=2,
            spatial_padding_mode=spatial_padding_mode,
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if self.spatial_stride == 2:
            hidden_states = F.pad(
                hidden_states, (0, 1, 0, 1, 0, 0), mode=self.spatial_padding_mode
            )
        return self.conv(hidden_states)


class MiniMaxH3VideoDownBlock3d(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        num_layers: int,
        temporal_downsample_factor: int,
        spatial_downsample_factor: int,
        norm_num_groups: int = 32,
        norm_eps: float = 1e-6,
        spatial_padding_mode: str = "reflect",
    ) -> None:
        super().__init__()
        self.resnets = nn.ModuleList(
            [
                MiniMaxH3VideoResnetBlock3d(
                    in_channels=in_channels if i == 0 else out_channels,
                    out_channels=out_channels,
                    norm_num_groups=norm_num_groups,
                    norm_eps=norm_eps,
                    spatial_padding_mode=spatial_padding_mode,
                )
                for i in range(num_layers)
            ]
        )
        self.downsamplers = (
            nn.ModuleList(
                [
                    MiniMaxH3VideoDownsample3d(
                        out_channels,
                        out_channels,
                        temporal_stride=temporal_downsample_factor,
                        spatial_stride=spatial_downsample_factor,
                        spatial_padding_mode=spatial_padding_mode,
                    )
                ]
            )
            if temporal_downsample_factor * spatial_downsample_factor > 1
            else None
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        for resnet in self.resnets:
            hidden_states = resnet(hidden_states)
        if self.downsamplers is not None:
            for downsampler in self.downsamplers:
                hidden_states = downsampler(hidden_states)
        return hidden_states


class MiniMaxH3VideoEncoder3d(nn.Module):
    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 48,
        block_out_channels: tuple[int, ...] = (128, 256, 256, 512, 512, 1024),
        layers_per_block: int = 2,
        spatial_downsample_factors: tuple[int, ...] = (2, 2, 2, 2, 1, 1),
        temporal_downsample_factors: tuple[int, ...] = (1, 2, 2, 1, 1, 1),
        norm_num_groups: int = 32,
        norm_eps: float = 1e-6,
        spatial_padding_mode: str = "reflect",
    ) -> None:
        super().__init__()
        self.conv_in = MiniMaxH3VideoCausalConv3d(
            in_channels,
            block_out_channels[0],
            kernel_size=3,
            spatial_padding=1,
            temporal_padding=2,
            spatial_padding_mode=spatial_padding_mode,
        )
        block_in_channels = (block_out_channels[0],) + tuple(block_out_channels[:-1])
        self.down_blocks = nn.ModuleList(
            [
                MiniMaxH3VideoDownBlock3d(
                    in_channels=block_in_channels[i],
                    out_channels=block_out_channels[i],
                    num_layers=layers_per_block,
                    temporal_downsample_factor=temporal_downsample_factors[i],
                    spatial_downsample_factor=spatial_downsample_factors[i],
                    norm_num_groups=norm_num_groups,
                    norm_eps=norm_eps,
                    spatial_padding_mode=spatial_padding_mode,
                )
                for i in range(len(block_out_channels))
            ]
        )
        self.norm_out = MiniMaxH3VideoGroupNorm(
            norm_num_groups, block_out_channels[-1], eps=norm_eps, affine=True
        )
        self.conv_out = MiniMaxH3VideoCausalConv3d(
            block_out_channels[-1],
            out_channels,
            kernel_size=3,
            spatial_padding=1,
            temporal_padding=2,
            spatial_padding_mode=spatial_padding_mode,
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states = self.conv_in(hidden_states)
        for down_block in self.down_blocks:
            hidden_states = down_block(hidden_states)
        hidden_states = F.silu(self.norm_out(hidden_states))
        return self.conv_out(hidden_states)


class MiniMaxH3VideoRotaryPosEmbed(nn.Module):
    def __init__(self, dim: int, theta: float = 100.0, num_axes: int = 3) -> None:
        super().__init__()
        if dim % (2 * num_axes) != 0:
            raise ValueError(f"`dim` {dim} must be divisible by `2 * num_axes` {2 * num_axes}.")
        inv_freq = 1.0 / theta ** torch.arange(0, 1, 2 * num_axes / dim, dtype=torch.float32)
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, position_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        angles = 2.0 * math.pi * position_ids[:, :, :, None] * self.inv_freq[None, None, None, :]
        angles = angles.flatten(2, 3).tile(2).unsqueeze(2)
        return angles.cos(), angles.sin()


class MiniMaxH3VideoAttention(nn.Module):
    def __init__(
        self, dim: int, heads: int, dim_head: int, eps: float = 1e-5, bias: bool = True
    ) -> None:
        super().__init__()
        self.heads = heads
        self.dim_head = dim_head
        inner_dim = heads * dim_head

        self.norm_q = nn.RMSNorm(dim_head, eps=eps, elementwise_affine=False)
        self.norm_k = nn.RMSNorm(dim_head, eps=eps, elementwise_affine=False)
        self.to_q = nn.Linear(dim, inner_dim, bias=bias)
        self.to_k = nn.Linear(dim, inner_dim, bias=bias)
        self.to_v = nn.Linear(dim, inner_dim, bias=bias)
        self.to_out = nn.ModuleList([nn.Linear(inner_dim, dim, bias=bias), nn.Dropout(0.0)])

    def forward(
        self,
        hidden_states: torch.Tensor,
        rotary_emb: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        query = self.to_q(hidden_states).unflatten(2, (self.heads, -1))
        key = self.to_k(hidden_states).unflatten(2, (self.heads, -1))
        value = self.to_v(hidden_states).unflatten(2, (self.heads, -1))

        query = self.norm_q(query.float()).to(query.dtype)
        key = self.norm_k(key.float()).to(key.dtype)

        if rotary_emb is not None:
            cos, sin = rotary_emb[0].to(query.dtype), rotary_emb[1].to(query.dtype)
            rotary_dim = cos.shape[-1]
            q_rot, q_pass = query[..., :rotary_dim], query[..., rotary_dim:]
            k_rot, k_pass = key[..., :rotary_dim], key[..., rotary_dim:]
            q1, q2 = q_rot.chunk(2, dim=-1)
            k1, k2 = k_rot.chunk(2, dim=-1)
            query = torch.cat([q_rot * cos + torch.cat([-q2, q1], dim=-1) * sin, q_pass], dim=-1)
            key = torch.cat([k_rot * cos + torch.cat([-k2, k1], dim=-1) * sin, k_pass], dim=-1)

        out = F.scaled_dot_product_attention(
            query.transpose(1, 2), key.transpose(1, 2), value.transpose(1, 2)
        ).transpose(1, 2)
        return self.to_out[0](out.flatten(2, 3))


class MiniMaxH3VideoTransformerBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        heads: int,
        dim_head: int,
        ffn_mult: int = 4,
        eps: float = 1e-5,
        bias: bool = True,
    ) -> None:
        super().__init__()
        self.norm1 = nn.RMSNorm(dim, eps=eps, elementwise_affine=True)
        self.attn = MiniMaxH3VideoAttention(dim=dim, heads=heads, dim_head=dim_head, eps=eps, bias=bias)
        self.scale1 = nn.Parameter(torch.zeros(dim))
        self.norm2 = nn.RMSNorm(dim, eps=eps, elementwise_affine=True)
        self.ff = _FeedForward(dim, mult=ffn_mult, bias=bias)
        self.scale2 = nn.Parameter(torch.zeros(dim))

    def forward(
        self,
        hidden_states: torch.Tensor,
        rotary_emb: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        h = self.norm1(hidden_states.float()).to(hidden_states.dtype)
        hidden_states = hidden_states + self.attn(h, rotary_emb) * self.scale1
        h = self.norm2(hidden_states.float()).to(hidden_states.dtype)
        return hidden_states + self.ff(h) * self.scale2


class MiniMaxH3VideoViTDecoder3d(nn.Module):
    def __init__(
        self,
        in_channels: int = 24,
        out_channels: int = 3,
        patch_size: int = 16,
        patch_size_t: int = 4,
        num_layers: int = 36,
        num_attention_heads: int = 32,
        attention_head_dim: int = 64,
        num_register_tokens: int = 4,
        ffn_mult: int = 4,
        rope_theta: float = 100.0,
        rope_dim_ratio: float = 0.75,
        norm_eps: float = 1e-5,
    ) -> None:
        super().__init__()
        dim = num_attention_heads * attention_head_dim
        self.patch_size = patch_size
        self.patch_size_t = patch_size_t
        self.out_channels = out_channels
        self.num_register_tokens = num_register_tokens

        self.rope = MiniMaxH3VideoRotaryPosEmbed(
            int(attention_head_dim * rope_dim_ratio), theta=rope_theta
        )
        self.proj_in = nn.Linear(in_channels, dim)
        self.register_tokens = nn.Parameter(torch.zeros(1, num_register_tokens, dim))
        self.transformer_blocks = nn.ModuleList(
            [
                MiniMaxH3VideoTransformerBlock(
                    dim=dim,
                    heads=num_attention_heads,
                    dim_head=attention_head_dim,
                    ffn_mult=ffn_mult,
                    eps=norm_eps,
                )
                for _ in range(num_layers)
            ]
        )
        self.norm_out = nn.LayerNorm(dim, elementwise_affine=True, eps=norm_eps)
        self.proj_out = nn.Linear(dim, out_channels * patch_size_t * patch_size * patch_size)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        b, c, t, h, w = hidden_states.shape
        x = hidden_states.permute(0, 2, 3, 4, 1).reshape(b, t * h * w, c)
        x = self.proj_in(x)
        num_patches = x.shape[1]

        x = torch.cat([x, self.register_tokens.expand(b, -1, -1), torch.zeros_like(x[:, :1, :])], dim=1)
        grids = [
            2.0 * (torch.arange(0.5, size, dtype=torch.float32, device=x.device) / size) - 1.0
            for size in (t, h, w)
        ]
        pos = torch.stack(torch.meshgrid(*grids, indexing="ij"), dim=-1).flatten(0, 2)
        pos = pos.unsqueeze(0).expand(b, -1, -1)
        pos = torch.cat([pos, pos.new_zeros((b, self.num_register_tokens + 1, 3))], dim=1)
        rotary_emb = self.rope(pos)

        for block in self.transformer_blocks:
            x = block(x, rotary_emb)

        x = self.proj_out(self.norm_out(x))[:, :num_patches, :]
        ps, pt = self.patch_size, self.patch_size_t
        x = x.view(b, t, h, w, self.out_channels, pt, ps, ps)
        return x.permute(0, 4, 1, 5, 2, 6, 3, 7).contiguous().reshape(
            b, self.out_channels, t * pt, h * ps, w * ps
        )


class MiniMaxH3VideoVAE(nn.Module):
    """Pure-PyTorch MiniMax-H3 Video VAE with tiled encode/decode."""

    def __init__(self, config: MiniMaxH3VideoVAEConfig | None = None, **kwargs: Any) -> None:
        super().__init__()
        cfg = config if config is not None else MiniMaxH3VideoVAEConfig(**kwargs)
        self.config = cfg

        self.spatial_compression_ratio = math.prod(cfg.spatial_downsample_factors)
        self.temporal_compression_ratio = math.prod(cfg.temporal_downsample_factors)
        self.encoder = MiniMaxH3VideoEncoder3d(
            in_channels=cfg.in_channels,
            out_channels=2 * cfg.latent_channels,
            block_out_channels=cfg.block_out_channels,
            layers_per_block=cfg.layers_per_block,
            spatial_downsample_factors=cfg.spatial_downsample_factors,
            temporal_downsample_factors=cfg.temporal_downsample_factors,
            norm_num_groups=cfg.norm_num_groups,
            norm_eps=cfg.norm_eps,
            spatial_padding_mode=cfg.spatial_padding_mode,
        )
        self.quant_conv = nn.Conv3d(2 * cfg.latent_channels, 2 * cfg.latent_channels, kernel_size=1)
        self.post_quant_conv = nn.Conv3d(cfg.latent_channels, cfg.latent_channels, kernel_size=1)
        self.decoder = MiniMaxH3VideoViTDecoder3d(
            in_channels=cfg.latent_channels,
            out_channels=cfg.out_channels,
            patch_size=self.spatial_compression_ratio,
            patch_size_t=self.temporal_compression_ratio,
            num_layers=cfg.decoder_num_layers,
            num_attention_heads=cfg.decoder_num_attention_heads,
            attention_head_dim=cfg.decoder_attention_head_dim,
            num_register_tokens=cfg.decoder_num_register_tokens,
            ffn_mult=cfg.decoder_ffn_mult,
            rope_theta=cfg.decoder_rope_theta,
            rope_dim_ratio=cfg.decoder_rope_dim_ratio,
            norm_eps=cfg.decoder_norm_eps,
        )

        self.frame_pre_padding = (-cfg.clip_length) % self.temporal_compression_ratio
        self.tokens_chunk_size = math.ceil(cfg.clip_length / self.temporal_compression_ratio)
        self.token_overlap = (-cfg.token_drop) % self.tokens_chunk_size
        self.frame_overlap = max(
            self.token_overlap * self.temporal_compression_ratio - self.frame_pre_padding, 0
        )

        self.use_tiling = True
        self.tile_sample_min_height = 256
        self.tile_sample_min_width = 256
        self.tile_sample_min_overlap_height = 64
        self.tile_sample_min_overlap_width = 64
        self._encoder_blocks: nn.Module | None = None

    @classmethod
    def from_dir(
        cls,
        model_dir: str | Path,
        *,
        dtype: torch.dtype = torch.float32,
        device: torch.device | str = "cpu",
        compile_encoder: bool = False,
    ) -> MiniMaxH3VideoVAE:
        path = Path(model_dir)
        config_path = path / "config.json"
        cfg = (
            MiniMaxH3VideoVAEConfig.from_json(config_path)
            if config_path.is_file()
            else MiniMaxH3VideoVAEConfig()
        )
        vae = cls(cfg)
        state = CheckpointManager._read_weights(path)
        vae.load_state_dict(state, strict=True)
        vae = vae.to(device=device, dtype=dtype).eval().requires_grad_(False)
        if compile_encoder:
            vae.compile_encoder()
        return vae

    def compile_encoder(self) -> None:
        blocks = nn.Sequential(
            *self.encoder.down_blocks,
            self.encoder.norm_out,
            nn.SiLU(),
        )
        self._encoder_blocks = torch.compile(blocks, mode="reduce-overhead", fullgraph=True)

    def enable_tiling(
        self,
        tile_sample_min_height: int | None = None,
        tile_sample_min_width: int | None = None,
        tile_sample_min_overlap_height: int | None = None,
        tile_sample_min_overlap_width: int | None = None,
    ) -> None:
        self.use_tiling = True
        self.tile_sample_min_height = tile_sample_min_height or self.tile_sample_min_height
        self.tile_sample_min_width = tile_sample_min_width or self.tile_sample_min_width
        self.tile_sample_min_overlap_height = (
            tile_sample_min_overlap_height or self.tile_sample_min_overlap_height
        )
        self.tile_sample_min_overlap_width = (
            tile_sample_min_overlap_width or self.tile_sample_min_overlap_width
        )

    def _split_tiles(
        self, length: int, tile_size: int, min_overlap: int
    ) -> tuple[list[int], list[int], list[int]]:
        if tile_size >= length:
            return [0], [length], []
        num_tiles = math.ceil(length / tile_size)
        while tile_size * num_tiles - min_overlap * (num_tiles - 1) - length < 0:
            num_tiles += 1
        overlaps = [min_overlap] * (num_tiles - 1)
        remaining = tile_size * num_tiles - sum(overlaps) - length
        for i in range(remaining // self.spatial_compression_ratio):
            overlaps[i % (num_tiles - 1)] += self.spatial_compression_ratio
        starts = [0]
        for i in range(num_tiles - 1):
            starts.append(starts[-1] + tile_size - overlaps[i])
        return starts, [tile_size] * num_tiles, overlaps

    def _blend(
        self, a: torch.Tensor, b: torch.Tensor, blend_extent: int, dim: int
    ) -> torch.Tensor:
        blend_extent = min(a.shape[dim], b.shape[dim], blend_extent)
        pos = torch.arange(blend_extent, device=b.device, dtype=b.dtype)
        shape = [1] * a.ndim
        shape[dim] = blend_extent
        wa = (1 - pos / blend_extent).view(shape)
        wb = (pos / blend_extent).view(shape)

        sa, sb = [slice(None)] * a.ndim, [slice(None)] * b.ndim
        sa[dim] = slice(-blend_extent, None)
        sb[dim] = slice(0, blend_extent)
        blended = a[tuple(sa)] * wa + b[tuple(sb)] * wb
        if blend_extent == b.shape[dim]:
            return blended
        sr = [slice(None)] * b.ndim
        sr[dim] = slice(blend_extent, None)
        return torch.cat([blended, b[tuple(sr)]], dim=dim)

    def _stitch_tiles(
        self,
        tiles: list[list[torch.Tensor]],
        height_overlaps: list[int],
        width_overlaps: list[int],
    ) -> torch.Tensor:
        result_rows = []
        for i, row in enumerate(tiles):
            result_row = []
            for j, tile in enumerate(row):
                if i > 0:
                    tile = self._blend(tiles[i - 1][j], tile, height_overlaps[i - 1], dim=-2)
                if j > 0:
                    tile = self._blend(row[j - 1], tile, width_overlaps[j - 1], dim=-1)
                if i < len(tiles) - 1:
                    tile = tile[..., : -height_overlaps[i], :]
                if j < len(row) - 1:
                    tile = tile[..., :, : -width_overlaps[j]]
                result_row.append(tile)
            result_rows.append(torch.cat(result_row, dim=-1))
        return torch.cat(result_rows, dim=-2)

    def _encode_batch(self, pixels: torch.Tensor) -> torch.Tensor:
        hidden = self.encoder.conv_in(pixels)
        if self._encoder_blocks is not None:
            hidden = self._encoder_blocks(hidden)
        else:
            for block in self.encoder.down_blocks:
                hidden = block(hidden)
            hidden = F.silu(self.encoder.norm_out(hidden))
        return self.quant_conv(self.encoder.conv_out(hidden)).float()

    def _encode_clip(self, pixels: torch.Tensor, *, tile_batch_size: int = 4) -> torch.Tensor:
        if not self.use_tiling:
            return self._encode_batch(pixels)
        y, heights, overlaps_y = self._split_tiles(
            pixels.shape[-2], self.tile_sample_min_height, self.tile_sample_min_overlap_height
        )
        x, widths, overlaps_x = self._split_tiles(
            pixels.shape[-1], self.tile_sample_min_width, self.tile_sample_min_overlap_width
        )
        tiles = [
            pixels[..., i : i + h, j : j + w]
            for i, h in zip(y, heights)
            for j, w in zip(x, widths)
        ]
        encoded = []
        for offset in range(0, len(tiles), tile_batch_size):
            batch = torch.cat(tiles[offset : offset + tile_batch_size])
            encoded.extend(self._encode_batch(batch).split(1))
        rows = [encoded[offset : offset + len(x)] for offset in range(0, len(encoded), len(x))]
        ratio = self.spatial_compression_ratio
        return self._stitch_tiles(
            rows, [v // ratio for v in overlaps_y], [v // ratio for v in overlaps_x]
        )

    def encode(self, pixels: torch.Tensor, *, tile_batch_size: int = 4) -> torch.Tensor:
        """Encode normalized ``[B, 3, T, H, W]`` video into unnormalized posterior mean latents."""
        num_frames = pixels.shape[2]
        if num_frames == 1:
            moments = self._encode_clip(pixels, tile_batch_size=tile_batch_size)
        else:
            clip = self.config.clip_length
            chunks = (num_frames + clip - 1) // clip
            tokens = chunks * self.tokens_chunk_size - self.config.token_drop
            parts = []
            for index in range(chunks):
                keep = min(self.tokens_chunk_size, tokens - index * self.tokens_chunk_size)
                if keep <= 0:
                    break
                needed = (keep - 1) * self.temporal_compression_ratio + 1
                chunk = pixels[:, :, index * clip : index * clip + needed]
                if chunk.shape[2] < needed:
                    chunk = torch.cat(
                        [
                            chunk,
                            chunk[:, :, -1:].expand(-1, -1, needed - chunk.shape[2], -1, -1),
                        ],
                        dim=2,
                    )
                parts.append(
                    self._encode_clip(chunk, tile_batch_size=tile_batch_size)[:, :, :keep]
                )
            moments = torch.cat(parts, dim=2)
        return moments[:, : self.config.latent_channels].float()

    def _decode_clip(self, z: torch.Tensor) -> torch.Tensor:
        if not self.use_tiling:
            return self.decoder(self.post_quant_conv(z))
        ratio = self.spatial_compression_ratio
        y_idx, y_len, y_ov = self._split_tiles(
            z.shape[-2] * ratio, self.tile_sample_min_height, self.tile_sample_min_overlap_height
        )
        x_idx, x_len, x_ov = self._split_tiles(
            z.shape[-1] * ratio, self.tile_sample_min_width, self.tile_sample_min_overlap_width
        )
        rows = [
            [
                self.decoder(
                    self.post_quant_conv(
                        z[..., yi // ratio : (yi + yl) // ratio, xi // ratio : (xi + xl) // ratio]
                    )
                )
                for xi, xl in zip(x_idx, x_len)
            ]
            for yi, yl in zip(y_idx, y_len)
        ]
        return self._stitch_tiles(rows, y_ov, x_ov)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        tokens_chunk_size = self.tokens_chunk_size
        token_drop = self.config.token_drop
        temporal_ratio = self.temporal_compression_ratio
        chunk_num_frames = tokens_chunk_size * temporal_ratio

        num_tokens = z.shape[2] + token_drop
        pad_tokens = (-num_tokens) % tokens_chunk_size
        num_chunks = (num_tokens + pad_tokens) // tokens_chunk_size - int(token_drop > 0)
        if pad_tokens > 0:
            z = torch.cat([z, z[:, :, -1:].repeat(1, 1, pad_tokens, 1, 1)], dim=2)

        decoded_chunks, overlap = [], None
        for i in range(num_chunks):
            start = i * tokens_chunk_size
            clip = self._decode_clip(z[:, :, start : start + tokens_chunk_size + self.token_overlap])
            for j in range(int(token_drop > 0) + 1):
                chunk = clip[:, :, j * chunk_num_frames : (j + 1) * chunk_num_frames]
                chunk = chunk[:, :, self.frame_pre_padding :]
                if j == 0:
                    if overlap is not None:
                        chunk = self._blend(overlap, chunk, self.frame_overlap, dim=-3)
                    decoded_chunks.append(chunk)
                else:
                    overlap = chunk
        if overlap is not None:
            decoded_chunks.append(overlap)
        dec = torch.cat(decoded_chunks, dim=2)

        if pad_tokens > 0:
            intra_tail = self.config.clip_length % temporal_ratio
            n_before = z.shape[2] - pad_tokens
            pad_frames = sum(
                intra_tail
                if intra_tail and (n_before + k) % tokens_chunk_size == 0
                else temporal_ratio
                for k in range(pad_tokens)
            )
            dec = dec[:, :, :-pad_frames]
        return dec


__all__ = ["MiniMaxH3VideoVAE", "MiniMaxH3VideoVAEConfig"]

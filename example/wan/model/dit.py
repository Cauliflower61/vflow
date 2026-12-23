import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from torch.distributed.tensor import DTensor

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

try:
    from sageattention import sageattn

    SAGE_ATTN_AVAILABLE = True
except ModuleNotFoundError:
    SAGE_ATTN_AVAILABLE = False

T5_CONTEXT_TOKEN_NUMBER = 512   

def flash_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, head_dim: int, compatibility_mode=False):
    if compatibility_mode or q.device.type != "cuda":
        q = rearrange(q, "b s (n d) -> b n s d", d=head_dim)
        k = rearrange(k, "b s (n d) -> b n s d", d=head_dim)
        v = rearrange(v, "b s (n d) -> b n s d", d=head_dim)
        x = F.scaled_dot_product_attention(q, k, v)
        x = rearrange(x, "b n s d -> b s (n d)", d=head_dim)
    elif FLASH_ATTN_3_AVAILABLE:
        q = rearrange(q, "b s (n d) -> b s n d", d=head_dim)
        k = rearrange(k, "b s (n d) -> b s n d", d=head_dim)
        v = rearrange(v, "b s (n d) -> b s n d", d=head_dim)
        x = flash_attn_interface.flash_attn_func(q, k, v)
        x = rearrange(x, "b s n d -> b s (n d)", d=head_dim)
    elif FLASH_ATTN_2_AVAILABLE:
        q = rearrange(q, "b s (n d) -> b s n d", d=head_dim)
        k = rearrange(k, "b s (n d) -> b s n d", d=head_dim)
        v = rearrange(v, "b s (n d) -> b s n d", d=head_dim)
        x = flash_attn.flash_attn_func(q, k, v)
        x = rearrange(x, "b s n d -> b s (n d)", d=head_dim)
    elif SAGE_ATTN_AVAILABLE:
        q = rearrange(q, "b s (n d) -> b n s d", d=head_dim)
        k = rearrange(k, "b s (n d) -> b n s d", d=head_dim)
        v = rearrange(v, "b s (n d) -> b n s d", d=head_dim)
        x = sageattn(q, k, v)
        x = rearrange(x, "b n s d -> b s (n d)", d=head_dim)
    else:
        q = rearrange(q, "b s (n d) -> b n s d", d=head_dim)
        k = rearrange(k, "b s (n d) -> b n s d", d=head_dim)
        v = rearrange(v, "b s (n d) -> b n s d", d=head_dim)
        x = F.scaled_dot_product_attention(q, k, v)
        x = rearrange(x, "b n s d -> b s (n d)", d=head_dim)
    return x


def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor):
    return (x * (1 + scale) + shift)


def sinusoidal_embedding_1d(dim, position):
    sinusoid = torch.outer(position.type(torch.float64), torch.pow(
        10000, -torch.arange(dim//2, dtype=torch.float64, device=position.device).div(dim//2)))
    x = torch.cat([torch.cos(sinusoid), torch.sin(sinusoid)], dim=1)
    return x.to(position.dtype)


def precompute_freqs_cis_3d(dim: int, end: int = 1024, theta: float = 10000.0):
    # 3d rope precompute
    f_freqs_cis = precompute_freqs_cis(dim - 2 * (dim // 3), end, theta)
    h_freqs_cis = precompute_freqs_cis(dim // 3, end, theta)
    w_freqs_cis = precompute_freqs_cis(dim // 3, end, theta)
    return f_freqs_cis, h_freqs_cis, w_freqs_cis


def precompute_freqs_cis(dim: int, end: int = 1024, theta: float = 10000.0):
    # 1d rope precompute
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2)
                   [: (dim // 2)].double() / dim))
    freqs = torch.outer(torch.arange(end, device=freqs.device), freqs)
    freqs_cis = torch.polar(torch.ones_like(freqs), freqs)  # complex64
    return freqs_cis


def rope_apply(x, freqs, num_heads):
    x = rearrange(x, "b s (n d) -> b s n d", n=num_heads)
    x_out = torch.view_as_complex(x.to(torch.float64).reshape(
        x.shape[0], x.shape[1], x.shape[2], -1, 2))
    x_out = torch.view_as_real(x_out * freqs).flatten(2) # b, s, n, d & b, s, 1, freq_d
    return x_out.to(x.dtype)


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))
        self._tp: TensorParallel | None = None

    def set_tensor_parallel(self, tp: TensorParallel) -> None:
        self._tp = tp
        if tp.enabled:
            self.weight = tp.shard_parameter(
                self.weight.data, dim=0, requires_grad=self.weight.requires_grad
            )

    def norm(self, x):
        sq_mean = x.pow(2).mean(dim=-1, keepdim=True)
        if self._tp is not None and self._tp.enabled:
            sq_mean = self._tp.all_reduce(sq_mean)
        return x * torch.rsqrt(sq_mean + self.eps)

    def forward(self, x):
        dtype = x.dtype
        weight = self.weight.to_local() if isinstance(self.weight, DTensor) else self.weight
        return self.norm(x.float()).to(dtype) * weight


class AttentionModule(nn.Module):
    def __init__(self, head_dim):
        super().__init__()
        self.head_dim = head_dim

    def forward(self, q, k, v, attn_mask: Optional[torch.Tensor] = None):
        if attn_mask is not None:
            qh = rearrange(q, "b s (n d) -> b n s d", d=self.head_dim)
            kh = rearrange(k, "b s (n d) -> b n s d", d=self.head_dim)
            vh = rearrange(v, "b s (n d) -> b n s d", d=self.head_dim)
            x = F.scaled_dot_product_attention(qh, kh, vh, attn_mask=attn_mask)
            return rearrange(x, "b n s d -> b s (n d)", d=self.head_dim)
        return flash_attention(q=q, k=k, v=v, head_dim=self.head_dim)


class SelfAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int, eps: float = 1e-6):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.o = nn.Linear(dim, dim)
        self.norm_q = RMSNorm(dim, eps=eps)
        self.norm_k = RMSNorm(dim, eps=eps)

        self.attn = AttentionModule(self.head_dim)

    def forward(
        self,
        x,
        freqs,
        cp: ContextParallel | None = None,
        attn_mask: Optional[torch.Tensor] = None,
    ):
        q = self.norm_q(self.q(x))
        k = self.norm_k(self.k(x))
        v = self.v(x)
        local_heads = q.shape[-1] // self.head_dim
        q = rope_apply(q, freqs, local_heads)
        k = rope_apply(k, freqs, local_heads)
        if cp is not None and cp.enabled:
            b, s_local = q.shape[0], q.shape[1]
            qh = cp.sequence_to_head(q.view(b, s_local, local_heads, self.head_dim))
            kh = cp.sequence_to_head(k.view(b, s_local, local_heads, self.head_dim))
            vh = cp.sequence_to_head(v.view(b, s_local, local_heads, self.head_dim))
            s_full, h_local = qh.shape[1], qh.shape[2]
            out = self.attn(
                qh.reshape(b, s_full, h_local * self.head_dim),
                kh.reshape(b, s_full, h_local * self.head_dim),
                vh.reshape(b, s_full, h_local * self.head_dim),
                attn_mask=attn_mask,
            )
            out = cp.head_to_sequence(out.view(b, s_full, h_local, self.head_dim))
            x = out.reshape(b, s_local, local_heads * self.head_dim)
        else:
            x = self.attn(q, k, v, attn_mask=attn_mask)
        return self.o(x)


class CrossAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int, eps: float = 1e-6, has_image_input: bool = False):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.o = nn.Linear(dim, dim)
        self.norm_q = RMSNorm(dim, eps=eps)
        self.norm_k = RMSNorm(dim, eps=eps)
        self.has_image_input = has_image_input
        if has_image_input:
            self.k_img = nn.Linear(dim, dim)
            self.v_img = nn.Linear(dim, dim)
            self.norm_k_img = RMSNorm(dim, eps=eps)

        self.attn = AttentionModule(self.head_dim)

    def forward(self, x: torch.Tensor, y: torch.Tensor):
        if self.has_image_input:
            image_context_length = y.shape[1] - T5_CONTEXT_TOKEN_NUMBER
            img = y[:, :image_context_length]
            ctx = y[:, image_context_length:]
        else:
            ctx = y
        q = self.norm_q(self.q(x))
        k = self.norm_k(self.k(ctx))
        v = self.v(ctx)
        x = self.attn(q, k, v)
        if self.has_image_input:
            k_img = self.norm_k_img(self.k_img(img))
            v_img = self.v_img(img)
            y = flash_attention(q, k_img, v_img, head_dim=self.head_dim)
            x = x + y
        return self.o(x)


class GateModule(nn.Module):
    def __init__(self,):
        super().__init__()

    def forward(self, x, gate, residual):
        return x + gate * residual

class DiTBlock(nn.Module):
    def __init__(self, has_image_input: bool, dim: int, num_heads: int, ffn_dim: int, eps: float = 1e-6):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.ffn_dim = ffn_dim

        self.self_attn = SelfAttention(dim, num_heads, eps)
        self.cross_attn = CrossAttention(
            dim, num_heads, eps, has_image_input=has_image_input)
        self.norm1 = nn.LayerNorm(dim, eps=eps, elementwise_affine=False)
        self.norm2 = nn.LayerNorm(dim, eps=eps, elementwise_affine=False)
        self.norm3 = nn.LayerNorm(dim, eps=eps)
        self.ffn = nn.Sequential(nn.Linear(dim, ffn_dim), nn.GELU(
            approximate='tanh'), nn.Linear(ffn_dim, dim))
        self.modulation = nn.Parameter(torch.randn(1, 6, dim) / dim**0.5)
        self.gate = GateModule()

    def forward(
        self,
        x,
        context,
        t_mod,
        freqs,
        cp: ContextParallel | None = None,
        attn_mask: Optional[torch.Tensor] = None,
    ):
        # msa: multi-head self-attention  mlp: multi-layer perceptron
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            self.modulation.unsqueeze(0).to(dtype=t_mod.dtype, device=t_mod.device) + t_mod
        ).chunk(6, dim=2)
        bulk_dtype = self.self_attn.q.weight.dtype

        input_x = modulate(
            self.norm1(x.float()), shift_msa.squeeze(2), scale_msa.squeeze(2)
        ).to(bulk_dtype)
        attn_out = self.self_attn(input_x, freqs, cp=cp, attn_mask=attn_mask)
        x = self.gate(x, gate_msa.squeeze(2), attn_out).to(x.dtype)

        x = x + self.cross_attn(self.norm3(x).to(bulk_dtype), context.to(bulk_dtype))

        input_x = modulate(
            self.norm2(x.float()), shift_mlp.squeeze(2), scale_mlp.squeeze(2)
        ).to(bulk_dtype)
        x = self.gate(x, gate_mlp.squeeze(2), self.ffn(input_x)).to(x.dtype)
        return x

class MLP(torch.nn.Module):
    def __init__(self, in_dim, out_dim, has_pos_emb=False):
        super().__init__()
        self.proj = torch.nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, in_dim),
            nn.GELU(),
            nn.Linear(in_dim, out_dim),
            nn.LayerNorm(out_dim)
        )
        self.has_pos_emb = has_pos_emb
        if has_pos_emb:
            self.emb_pos = torch.nn.Parameter(torch.zeros((1, 514, 1280)))

    def forward(self, x):
        if self.has_pos_emb:
            x = x + self.emb_pos.to(dtype=x.dtype, device=x.device)
        return self.proj(x)


class Head(nn.Module):
    def __init__(self, dim: int, out_dim: int, patch_size: Tuple[int, int, int], eps: float):
        super().__init__()
        self.dim = dim
        self.patch_size = patch_size
        self.norm = nn.LayerNorm(dim, eps=eps, elementwise_affine=False)
        self.head = nn.Linear(dim, out_dim * math.prod(patch_size))
        self.modulation = nn.Parameter(torch.randn(1, 2, dim) / dim**0.5)

    def forward(self, x, t_mod):
        shift, scale = (
            self.modulation.unsqueeze(0).to(dtype=t_mod.dtype, device=t_mod.device)
            + t_mod.unsqueeze(2)
        ).chunk(2, dim=2)
        h = self.norm(x.float()) * (1 + scale.squeeze(2)) + shift.squeeze(2)
        return self.head(h.to(self.head.weight.dtype))

class WanDiT(torch.nn.Module):
    _keep_in_fp32_modules = ("time_embedding", "time_projection")

    def __init__(
        self,
        dim: int,
        in_dim: int,
        ffn_dim: int,
        out_dim: int,
        text_dim: int,
        freq_dim: int,
        eps: float,
        patch_size: Tuple[int, int, int],
        num_heads: int,
        num_layers: int,
        has_image_input: bool,
        has_image_pos_emb: bool,
    ):
        super().__init__()
        self.dim = dim
        self.freq_dim = freq_dim
        self.has_image_input = has_image_input
        self.patch_size = patch_size

        self.patch_embedding = nn.Conv3d(
            in_dim, dim, kernel_size=patch_size, stride=patch_size)
        self.text_embedding = nn.Sequential(
            nn.Linear(text_dim, dim),
            nn.GELU(approximate='tanh'),
            nn.Linear(dim, dim)
        )
        self.time_embedding = nn.Sequential(
            nn.Linear(freq_dim, dim),
            nn.SiLU(),
            nn.Linear(dim, dim)
        )
        self.time_projection = nn.Sequential(
            nn.SiLU(), nn.Linear(dim, dim * 6))
        self.blocks = nn.ModuleList([
            DiTBlock(has_image_input, dim, num_heads, ffn_dim, eps)
            for _ in range(num_layers)
        ])
        
        self.num_layers = num_layers
        self.ffn_dim = ffn_dim
        self.eps = eps
        self.num_heads = num_heads
        self.head = Head(dim, out_dim, patch_size, eps)
        self.head_dim = dim // num_heads
        self.freqs = None

        if has_image_input:
            self.img_emb = MLP(1280, dim, has_pos_emb=has_image_pos_emb)  # clip_feature_dim = 1280
        self.has_image_pos_emb = has_image_pos_emb
        self._cp: ContextParallel | None = None

    def enable_context_parallel(self, cp: ContextParallel) -> "WanDiT":
        self._cp = cp
        return self

    def enable_tensor_parallel(self, tp: TensorParallel) -> "WanDiT":
        if not tp.enabled:
            return self
        for block in self.blocks:
            tp.apply_linear_pair(
                block.self_attn,
                colwise_names=("q", "k", "v"),
                rowwise_names=("o",),
            )
            block.self_attn.norm_q.set_tensor_parallel(tp)
            block.self_attn.norm_k.set_tensor_parallel(tp)

            cross_colwise = (
                ("q", "k", "v", "k_img", "v_img")
                if block.cross_attn.has_image_input
                else ("q", "k", "v")
            )
            tp.apply_linear_pair(
                block.cross_attn,
                colwise_names=cross_colwise,
                rowwise_names=("o",),
            )
            block.cross_attn.norm_q.set_tensor_parallel(tp)
            block.cross_attn.norm_k.set_tensor_parallel(tp)
            if block.cross_attn.has_image_input:
                block.cross_attn.norm_k_img.set_tensor_parallel(tp)

            tp.apply_linear_pair(
                block.ffn,
                colwise_names=("0",),
                rowwise_names=("2",),
            )
        return self

    def patchify(self, x: torch.Tensor):
        x = self.patch_embedding(x)
        grid_size = x.shape[2:]
        x = rearrange(x, 'b c f h w -> b (f h w) c').contiguous()
        return x, grid_size  # x, grid_size: (f, h, w)

    def unpatchify(self, x: torch.Tensor, grid_size: torch.Tensor):
        return rearrange(
            x, 'b (f h w) (x y z c) -> b c (f x) (h y) (w z)',
            f=grid_size[0], h=grid_size[1], w=grid_size[2], 
            x=self.patch_size[0], y=self.patch_size[1], z=self.patch_size[2]
        )

    
    def forward(
        self,
        x: torch.Tensor,
        timestep: torch.Tensor,
        context: torch.Tensor,
        clip_feature: Optional[torch.Tensor] = None,
        y: Optional[torch.Tensor] = None,
        **kwargs,
    ):
        b, c, f, h, w = x.shape
        seq_len = f * h//self.patch_size[-2] * w//self.patch_size[-1]

        timestep = timestep.view(b, f, 1, 1).expand(b, f, h//self.patch_size[-2], w//self.patch_size[-1]).reshape(b, -1)

        t_emb = sinusoidal_embedding_1d(self.freq_dim, timestep.float().flatten()).unflatten(
            0, (b, seq_len)
        )
        t = self.time_embedding(t_emb.to(self.time_embedding[0].weight.dtype))
        t_mod = self.time_projection(t)
        t_mod = t_mod.unflatten(2, (6, self.dim))
        context_emb = self.text_embedding(context.to(self.text_embedding[0].weight.dtype))

        if y is not None:
            x = torch.cat([x, y], dim=1)

        if self.has_image_input:
            if clip_feature is not None:
                clip_embedding = self.img_emb(clip_feature)
                context_emb = torch.cat([clip_embedding, context_emb], dim=1)

        x, (f, h, w) = self.patchify(x.to(self.patch_embedding.weight.dtype))

        if self.freqs is None:
            self.freqs = precompute_freqs_cis_3d(self.head_dim)

        freq_f = self.freqs[0][:f].view(f, 1, 1, -1).expand(f, h, w, -1)
        freq_h = self.freqs[1][:h].view(1, h, 1, -1).expand(f, h, w, -1)
        freq_w = self.freqs[2][:w].view(1, 1, w, -1).expand(f, h, w, -1)
        freqs = torch.cat([freq_f, freq_h, freq_w], dim=-1)

        freqs = freqs.reshape(f * h * w, 1, -1).to(x.device)

        cp = self._cp if (self._cp is not None and self._cp.enabled) else None
        pad_size = 0
        attn_mask: Optional[torch.Tensor] = None
        if cp is not None:
            pad_size = (cp.size - (seq_len % cp.size)) % cp.size
            if pad_size > 0:
                x = F.pad(x, (0, 0, 0, pad_size))
                t = F.pad(t, (0, 0, 0, pad_size))
                t_mod = F.pad(t_mod, (0, 0, 0, 0, 0, pad_size))
                freqs = F.pad(freqs, (0, 0, 0, 0, 0, pad_size))
                key_mask = torch.ones(b, seq_len + pad_size, dtype=torch.bool, device=x.device)
                key_mask[:, seq_len:] = False
                attn_mask = key_mask[:, None, None, :]
            x, t, t_mod = cp.shard(x, t, t_mod, dims=1)
            (freqs,) = cp.shard(freqs, dims=0)

        for block in self.blocks:
            x = block(x, context_emb, t_mod, freqs, cp=cp, attn_mask=attn_mask)

        x = self.head(x, t)
        if cp is not None:
            (x,) = cp.gather(x, dims=1)
            if pad_size > 0:
                x = x[:, :-pad_size]
        x = self.unpatchify(x, (f, h, w))
        return x

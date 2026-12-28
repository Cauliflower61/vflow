from __future__ import annotations

import math

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn
from torch.distributed.tensor import DTensor

from core.distributed import ContextParallel, ExpertParallel, TensorParallel
from example.lingbot_video.config import LingBotModelConfig


class RMSNorm(nn.Module):
    """FP32-accumulated RMSNorm matching LingBot-Video checkpoints."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def reset_parameters(self) -> None:
        nn.init.ones_(self.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        x_fp32 = x.float()
        x_norm = x_fp32 * torch.rsqrt(x_fp32.pow(2).mean(-1, keepdim=True) + self.eps)
        return (self.weight * x_norm).to(orig_dtype)


class SinusoidalTimestepProjection(nn.Module):
    """Zero-diffusers sinusoidal timestep projection (flip_sin_to_cos=True, shift=0)."""

    def __init__(self, freq_dim: int, max_period: float = 10000.0) -> None:
        super().__init__()
        self.freq_dim = freq_dim
        self.max_period = max_period

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        half = self.freq_dim // 2
        exponent = -math.log(self.max_period) * torch.arange(
            0, half, dtype=torch.float32, device=timesteps.device
        )
        freqs = torch.exp(exponent / half)
        args = timesteps.float()[:, None] * freqs[None, :]
        # flip_sin_to_cos=True puts cos first, sin second (matches diffusers Timesteps).
        emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if self.freq_dim % 2 == 1:
            emb = F.pad(emb, (0, 1))
        return emb


class TimestepEmbedder(nn.Module):
    """Matches diffusers TimestepEmbedding weight names (linear_1, linear_2)."""

    def __init__(self, freq_dim: int, hidden_size: int, *, bias: bool = True) -> None:
        super().__init__()
        self.linear_1 = nn.Linear(freq_dim, hidden_size, bias=bias)
        self.linear_2 = nn.Linear(hidden_size, hidden_size, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear_2(F.silu(self.linear_1(x)))


class RotaryEmbedding3D(nn.Module):
    """Complex64 3D RoPE table indexed by (t, h, w) position IDs."""

    def __init__(
        self,
        axes_dims: tuple[int, int, int],
        axes_lens: tuple[int, int, int],
        theta: float,
    ) -> None:
        super().__init__()
        self.axes_dims = tuple(axes_dims)
        self.axes_lens = list(axes_lens)
        self.theta = theta
        self._cache: list[torch.Tensor] | None = None

    @staticmethod
    def _build_tables(
        dims: tuple[int, ...],
        ends: tuple[int, ...],
        theta: float,
    ) -> list[torch.Tensor]:
        tables: list[torch.Tensor] = []
        for dim, end in zip(dims, ends, strict=True):
            inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float64) / dim))
            positions = torch.arange(end, dtype=torch.float64)
            angles = torch.outer(positions, inv_freq).float()
            tables.append(torch.polar(torch.ones_like(angles), angles).to(torch.complex64))
        return tables

    def forward(self, position_ids: torch.Tensor) -> torch.Tensor:
        device = position_ids.device
        max_vals = position_ids.max(dim=0).values.tolist()
        needs_rebuild = self._cache is None or any(
            m >= length for m, length in zip(max_vals, self.axes_lens, strict=True)
        )
        if needs_rebuild:
            for idx, m in enumerate(max_vals):
                if m >= self.axes_lens[idx]:
                    self.axes_lens[idx] = int(m * 1.5) + 1
            self._cache = [
                t.to(device)
                for t in self._build_tables(self.axes_dims, tuple(self.axes_lens), self.theta)
            ]
        elif self._cache[0].device != device:
            self._cache = [t.to(device) for t in self._cache]
        return torch.cat(
            [self._cache[i][position_ids[:, i]] for i in range(len(self.axes_dims))],
            dim=-1,
        )


def make_joint_position_ids(
    text_len: int,
    grid_t: int,
    grid_h: int,
    grid_w: int,
    device: torch.device,
    *,
    text_len_max: int | None = None,
) -> torch.Tensor:
    """Build 3D positions for [video; text]: text t=1..L, video t=L+1..L+grid_t.

    When ``text_len_max`` > ``text_len``, trailing padded text positions are filled with
    ``(0, 0, 0)`` so the returned length matches ``grid_t * grid_h * grid_w + text_len_max``.
    """
    tt = torch.arange(grid_t, device=device, dtype=torch.int32) + (text_len + 1)
    hh = torch.arange(grid_h, device=device, dtype=torch.int32)
    ww = torch.arange(grid_w, device=device, dtype=torch.int32)
    video_pos = torch.stack(torch.meshgrid(tt, hh, ww, indexing="ij"), dim=-1).flatten(0, 2)

    total_text = text_len if text_len_max is None else text_len_max
    text_pos = torch.zeros((total_text, 3), device=device, dtype=torch.int32)
    if text_len > 0:
        text_pos[:text_len, 0] = torch.arange(text_len, device=device, dtype=torch.int32) + 1
    return torch.cat([video_pos, text_pos], dim=0)


def apply_rotary_emb(x: torch.Tensor, freqs_cis: torch.Tensor) -> torch.Tensor:
    """Apply complex 3D RoPE to `(B, S, H, D)` attention projections."""
    with torch.amp.autocast(x.device.type, enabled=False):
        x_complex = torch.view_as_complex(x.float().reshape(*x.shape[:-1], -1, 2))
        out = torch.view_as_real(x_complex * freqs_cis.unsqueeze(2)).flatten(3)
        return out.type_as(x)


class TextEmbedder(nn.Module):
    def __init__(self, text_dim: int, hidden_size: int) -> None:
        super().__init__()
        self.norm = RMSNorm(text_dim, eps=1e-6)
        self.linear_1 = nn.Linear(text_dim, hidden_size, bias=True)
        self.linear_2 = nn.Linear(hidden_size, hidden_size, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear_2(F.silu(self.linear_1(self.norm(x))))


class SwiGLUMLP(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class LingBotAttention(nn.Module):
    """Self-attention supporting Ulysses ContextParallel and Colwise/Rowwise TP."""

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        norm_eps: float,
        qkv_bias: bool,
        out_bias: bool,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.to_q = nn.Linear(hidden_size, hidden_size, bias=qkv_bias)
        self.to_k = nn.Linear(hidden_size, hidden_size, bias=qkv_bias)
        self.to_v = nn.Linear(hidden_size, hidden_size, bias=qkv_bias)
        self.norm_q = RMSNorm(self.head_dim, norm_eps)
        self.norm_k = RMSNorm(self.head_dim, norm_eps)
        self.to_out = nn.Linear(hidden_size, hidden_size, bias=out_bias)

    def forward(
        self,
        x: torch.Tensor,
        rotary_emb: torch.Tensor,
        *,
        attention_mask: torch.Tensor | None = None,
        cp: ContextParallel | None = None,
    ) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        q_proj = self.to_q(x)
        k_proj = self.to_k(x)
        v_proj = self.to_v(x)
        local_heads = q_proj.shape[-1] // self.head_dim

        q = apply_rotary_emb(
            self.norm_q(q_proj.view(bsz, seq_len, local_heads, self.head_dim)), rotary_emb
        )
        k = apply_rotary_emb(
            self.norm_k(k_proj.view(bsz, seq_len, local_heads, self.head_dim)), rotary_emb
        )
        v = v_proj.view(bsz, seq_len, local_heads, self.head_dim)

        if cp is not None and cp.enabled:
            q = cp.sequence_to_head(q)
            k = cp.sequence_to_head(k)
            v = cp.sequence_to_head(v)

        out = F.scaled_dot_product_attention(
            q.transpose(1, 2),
            k.transpose(1, 2),
            v.transpose(1, 2),
            attn_mask=attention_mask,
        ).transpose(1, 2)

        if cp is not None and cp.enabled:
            out = cp.head_to_sequence(out)
        out = out.reshape(bsz, seq_len, -1)
        return self.to_out(out.type_as(x))


class GroupTopKRouter(nn.Module):
    """DeepSeek-V3 style grouped sigmoid/softmax router with bias-free gating weights."""

    def __init__(
        self,
        hidden_size: int,
        num_experts: int,
        top_k: int,
        score_func: str,
        norm_topk_prob: bool,
        n_group: int | None,
        topk_group: int | None,
        route_scale: float,
    ) -> None:
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.score_func = score_func
        self.norm_topk_prob = norm_topk_prob
        self.n_group = n_group
        self.topk_group = topk_group
        self.route_scale = route_scale
        self.weight = nn.Parameter(torch.empty(num_experts, hidden_size))
        self.register_buffer("e_score_correction_bias", torch.zeros(num_experts), persistent=True)
        self._expert_load: torch.Tensor | None = None

    def reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        nn.init.zeros_(self.e_score_correction_bias)
        self._expert_load = None

    def record_load(self, counts: torch.Tensor) -> None:
        """Accumulate per-expert routed token counts during training forwards."""
        if not (self.training and torch.is_grad_enabled()):
            return
        with torch.no_grad():
            counts_fp32 = counts.detach().to(dtype=torch.float32)
            if self._expert_load is None or self._expert_load.device != counts_fp32.device:
                self._expert_load = counts_fp32.clone()
            else:
                self._expert_load.add_(counts_fp32)

    @torch.no_grad()
    def pop_expert_load(self, device: torch.device) -> torch.Tensor:
        """Return and clear the accumulated per-expert token load."""
        if self._expert_load is None:
            return torch.zeros(self.num_experts, device=device, dtype=torch.float32)
        load = self._expert_load
        self._expert_load = None
        return load.to(device=device, dtype=torch.float32)

    def _group_limited_topk(self, scores_for_choice: torch.Tensor) -> torch.Tensor:
        num_tokens = scores_for_choice.shape[0]
        assert self.n_group is not None and self.topk_group is not None
        experts_per_group = self.num_experts // self.n_group
        grouped = scores_for_choice.view(num_tokens, self.n_group, experts_per_group)
        group_scores = grouped.topk(2, dim=-1).values.sum(dim=-1)
        group_idx = torch.topk(group_scores, k=self.topk_group, dim=-1, sorted=False).indices
        group_mask = torch.zeros_like(group_scores)
        group_mask.scatter_(1, group_idx, 1.0)
        score_mask = (
            group_mask.unsqueeze(-1)
            .expand(num_tokens, self.n_group, experts_per_group)
            .reshape(num_tokens, -1)
        )
        masked = scores_for_choice.masked_fill(~score_mask.bool(), float("-inf"))
        return torch.topk(masked, k=self.top_k, dim=-1, sorted=False).indices

    def forward(self, tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.amp.autocast(tokens.device.type, enabled=False):
            logits = F.linear(tokens.float(), self.weight.float())
        scores = F.softmax(logits, dim=-1) if self.score_func == "softmax" else logits.sigmoid()
        scores_for_choice = scores + self.e_score_correction_bias.unsqueeze(0)
        if self.n_group is not None and self.n_group > 1:
            top_indices = self._group_limited_topk(scores_for_choice)
        else:
            top_indices = torch.topk(scores_for_choice, k=self.top_k, dim=-1, sorted=False).indices
        top_scores = scores.gather(1, top_indices)
        if self.top_k > 1 and self.norm_topk_prob:
            top_scores = top_scores / (top_scores.sum(dim=-1, keepdim=True) + 1e-20)
        top_scores = top_scores * self.route_scale
        return top_indices, top_scores.to(tokens.dtype)


class GroupedExperts(nn.Module):
    """Stacked 3D SwiGLU experts (w1, w2, w3) natively shardable on ``ep_mesh``."""

    def __init__(self, num_experts: int, hidden_size: int, intermediate_size: int) -> None:
        super().__init__()
        self.num_experts = num_experts
        self.w1 = nn.Parameter(torch.empty(num_experts, intermediate_size, hidden_size))
        self.w2 = nn.Parameter(torch.empty(num_experts, hidden_size, intermediate_size))
        self.w3 = nn.Parameter(torch.empty(num_experts, intermediate_size, hidden_size))

    def reset_parameters(self) -> None:
        for param in (self.w1, self.w2, self.w3):
            target = param.to_local() if isinstance(param, DTensor) else param
            nn.init.kaiming_uniform_(target, a=math.sqrt(5))

    def _local_weights(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        w1 = self.w1.to_local() if isinstance(self.w1, DTensor) else self.w1
        w2 = self.w2.to_local() if isinstance(self.w2, DTensor) else self.w2
        w3 = self.w3.to_local() if isinstance(self.w3, DTensor) else self.w3
        return w1, w2, w3

    def forward(self, tokens: torch.Tensor, counts: torch.Tensor) -> torch.Tensor:
        w1, w2, w3 = self._local_weights()
        count_list = counts.tolist()
        if sum(count_list) == 0:
            zero_weight = (
                w1.reshape(-1)[:1].sum()
                + w2.reshape(-1)[:1].sum()
                + w3.reshape(-1)[:1].sum()
            ).to(tokens.dtype) * 0.0
            return tokens * 0.0 + zero_weight
        splits = torch.split(tokens, count_list, dim=0)
        outputs: list[torch.Tensor] = []
        for idx, expert_tokens in enumerate(splits):
            if expert_tokens.numel() == 0:
                continue
            w1_i = w1[idx] if w1.dtype == expert_tokens.dtype else w1[idx].to(expert_tokens.dtype)
            w2_i = w2[idx] if w2.dtype == expert_tokens.dtype else w2[idx].to(expert_tokens.dtype)
            w3_i = w3[idx] if w3.dtype == expert_tokens.dtype else w3[idx].to(expert_tokens.dtype)
            h = F.silu(expert_tokens @ w1_i.transpose(-2, -1))
            h = h * (expert_tokens @ w3_i.transpose(-2, -1))
            outputs.append(h @ w2_i.transpose(-2, -1))
        return torch.cat(outputs, dim=0)


class LingBotSparseMoE(nn.Module):
    """Fine-grained Sparse MoE block with native ``ExpertParallel`` all-to-all dispatch."""

    def __init__(self, config: LingBotModelConfig) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size
        self.num_experts = config.num_experts
        self.router = GroupTopKRouter(
            hidden_size=config.hidden_size,
            num_experts=config.num_experts,
            top_k=config.num_experts_per_tok,
            score_func=config.score_func,
            norm_topk_prob=config.norm_topk_prob,
            n_group=config.n_group,
            topk_group=config.topk_group,
            route_scale=config.routed_scaling_factor,
        )
        self.experts = GroupedExperts(
            config.num_experts,
            config.hidden_size,
            config.moe_intermediate_size,
        )
        self.shared_experts = (
            SwiGLUMLP(config.hidden_size, config.moe_intermediate_size * config.n_shared_experts)
            if config.n_shared_experts is not None and config.n_shared_experts > 0
            else None
        )
        self._ep: ExpertParallel | None = None

    def set_expert_parallel(self, ep: ExpertParallel) -> None:
        """Shard 3D expert weights along ``expert_dim=0`` across ``ep_mesh``."""
        self._ep = ep
        if not ep.enabled:
            return
        for attr in ("w1", "w2", "w3"):
            orig = getattr(self.experts, attr)
            sharded = ep.shard_expert_parameter(orig.data, expert_dim=0)
            sharded.requires_grad_(orig.requires_grad)
            setattr(self.experts, attr, sharded)

    def _run_ep_experts(
        self,
        permuted_tokens: torch.Tensor,
        global_counts: torch.Tensor,
    ) -> torch.Tensor:
        assert self._ep is not None and self._ep.mesh is not None
        ep_size = self._ep.size
        local_num_experts = self.num_experts // ep_size

        # Exchange per-expert token counts across ep_mesh to derive all-to-all split sizes.
        counts_per_rank = global_counts.view(ep_size, local_num_experts)
        with torch.no_grad():
            recv_counts = self._ep.all_to_all_equal(counts_per_rank)

        input_splits = counts_per_rank.sum(dim=1).tolist()
        output_splits = recv_counts.sum(dim=1).tolist()

        # Dispatch tokens to the EP rank owning each routed expert.
        dispatched = self._ep.all_to_all_varlen(
            permuted_tokens,
            output_splits=output_splits,
            input_splits=input_splits,
        )

        # Regroup received tokens (ordered by [src_rank, local_expert]) by [local_expert].
        expert_ids_per_chunk = [
            torch.repeat_interleave(
                torch.arange(local_num_experts, device=permuted_tokens.device, dtype=torch.int64),
                recv_counts[src_rank],
            )
            for src_rank in range(ep_size)
        ]
        recv_expert_ids = torch.cat(expert_ids_per_chunk, dim=0)
        local_order = torch.argsort(recv_expert_ids, stable=True)
        local_counts = recv_counts.sum(dim=0)

        local_out = self.experts(dispatched[local_order], local_counts)

        # Restore [src_rank, local_expert] order before combining back across ep_mesh.
        unsorted_local = torch.empty_like(local_out)
        unsorted_local[local_order] = local_out
        return self._ep.all_to_all_varlen(
            unsorted_local,
            output_splits=input_splits,
            input_splits=output_splits,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz, seq_len, dim = hidden_states.shape
        tokens = hidden_states.reshape(-1, dim)
        top_indices, top_scores = self.router(tokens)
        if padding_mask is not None:
            # Zero out padded tokens without re-normalizing (preserves norm_topk_prob=False).
            top_scores = top_scores * padding_mask.unsqueeze(-1).to(top_scores.dtype)

        num_tokens = tokens.shape[0]
        top_k = top_indices.shape[1]
        flat_scores = top_scores.reshape(-1)
        flat_indices = top_indices.reshape(-1)
        active_positions = torch.where(flat_scores != 0)[0]
        active_experts = flat_indices[active_positions]

        counts = torch.zeros(self.num_experts, device=tokens.device, dtype=torch.int64)
        counts.scatter_add_(0, active_experts, torch.ones_like(active_experts, dtype=torch.int64))
        self.router.record_load(counts)

        sort_order = torch.argsort(active_experts, stable=True)
        sorted_positions = active_positions[sort_order]
        permuted_tokens = tokens[sorted_positions // top_k]

        if self._ep is not None and self._ep.enabled:
            expert_output = self._run_ep_experts(permuted_tokens, counts)
        else:
            expert_output = self.experts(permuted_tokens, counts)

        unsorted = torch.zeros(
            (num_tokens * top_k, dim),
            dtype=expert_output.dtype,
            device=expert_output.device,
        )
        unsorted[sorted_positions] = expert_output
        unsorted = unsorted.view(num_tokens, top_k, dim)

        out = (unsorted.float() * top_scores.unsqueeze(-1)).sum(dim=1).to(expert_output.dtype)
        out = out.view(bsz, seq_len, dim)
        if self.shared_experts is not None:
            out = out + self.shared_experts(hidden_states)
        return out


class LingBotBlock(nn.Module):
    def __init__(self, config: LingBotModelConfig, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        h = config.hidden_size
        self.scale_shift_table = nn.Parameter(torch.zeros(1, 6 * h))
        self.norm1 = RMSNorm(h, config.norm_eps)
        self.attn = LingBotAttention(
            h,
            config.num_attention_heads,
            config.norm_eps,
            config.qkv_bias,
            config.out_bias,
        )
        self.norm_post_attn = RMSNorm(h, config.norm_eps)
        self.norm2 = RMSNorm(h, config.norm_eps)
        if config.is_moe_layer(layer_idx):
            self.ffn: nn.Module = LingBotSparseMoE(config)
        else:
            self.ffn = SwiGLUMLP(h, config.intermediate_size)
        self.norm_post_ffn = RMSNorm(h, config.norm_eps)

    def forward(
        self,
        x: torch.Tensor,
        temb6: torch.Tensor,
        rotary_emb: torch.Tensor,
        *,
        attention_mask: torch.Tensor | None = None,
        moe_padding_mask: torch.Tensor | None = None,
        cp: ContextParallel | None = None,
    ) -> torch.Tensor:
        mod = temb6.view(x.shape[0], x.shape[1], -1) + self.scale_shift_table.unsqueeze(0)
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = mod.chunk(6, dim=-1)
        gate_msa, gate_mlp = gate_msa.tanh(), gate_mlp.tanh()
        scale_msa, scale_mlp = 1.0 + scale_msa, 1.0 + scale_mlp

        bulk_dtype = self.attn.to_q.weight.dtype
        attn_in = (self.norm1(x) * scale_msa + shift_msa).to(bulk_dtype)
        attn_out = self.attn(attn_in, rotary_emb, attention_mask=attention_mask, cp=cp)
        x = x + (gate_msa * self.norm_post_attn(attn_out)).to(x.dtype)

        ffn_in = (self.norm2(x) * scale_mlp + shift_mlp).to(bulk_dtype)
        if isinstance(self.ffn, LingBotSparseMoE):
            ffn_out = self.ffn(ffn_in, padding_mask=moe_padding_mask)
        else:
            ffn_out = self.ffn(ffn_in)
        x = x + (gate_mlp * self.norm_post_ffn(ffn_out)).to(x.dtype)
        return x


class LingBotVideoDiT(nn.Module):
    """Pure PyTorch white-box LingBot-Video DiT (supports 30B-A3B MoE & 1.3B Dense).

    Directly loads official ``.safetensors`` checkpoints with zero key conversion and
    composes natively with ``ExpertParallel``, ``ContextParallel``, ``TensorParallel``,
    and ``FSDP``.
    """

    _keep_in_fp32_modules = ("time_embedder", "time_modulation", "norm_out_modulation")

    def __init__(self, config: LingBotModelConfig) -> None:
        super().__init__()
        self.config = config
        head_dim = config.hidden_size // config.num_attention_heads
        if head_dim != sum(config.axes_dims):
            raise ValueError(f"head_dim ({head_dim}) != sum(axes_dims) ({sum(config.axes_dims)})")

        patch_dim = config.in_channels * math.prod(config.patch_size)
        self.patch_embedder = nn.Linear(patch_dim, config.hidden_size, bias=config.patch_embed_bias)
        self.time_proj = SinusoidalTimestepProjection(config.freq_dim)
        self.time_embedder = TimestepEmbedder(
            config.freq_dim, config.hidden_size, bias=config.timestep_mlp_bias
        )
        self.time_modulation = nn.Sequential(
            nn.SiLU(), nn.Linear(config.hidden_size, 6 * config.hidden_size)
        )
        self.text_embedder = TextEmbedder(config.text_dim, config.hidden_size)
        self.rope = RotaryEmbedding3D(config.axes_dims, config.axes_lens, config.rope_theta)
        self.blocks = nn.ModuleList([LingBotBlock(config, i) for i in range(config.depth)])
        self.norm_out = nn.LayerNorm(
            config.hidden_size, elementwise_affine=False, eps=config.norm_eps
        )
        self.norm_out_modulation = nn.Sequential(
            nn.SiLU(), nn.Linear(config.hidden_size, 2 * config.hidden_size)
        )
        self.proj_out = nn.Linear(
            config.hidden_size, math.prod(config.patch_size) * config.out_channels
        )
        self._cp: ContextParallel | None = None

    def reset_parameters(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, (RMSNorm, GroupTopKRouter, GroupedExperts)):
                module.reset_parameters()
        for block in self.blocks:
            nn.init.zeros_(block.scale_shift_table)

    def enable_context_parallel(self, cp: ContextParallel) -> LingBotVideoDiT:
        self._cp = cp
        return self

    def enable_expert_parallel(self, ep: ExpertParallel) -> LingBotVideoDiT:
        for block in self.blocks:
            if isinstance(block.ffn, LingBotSparseMoE):
                block.ffn.set_expert_parallel(ep)
        return self

    def enable_tensor_parallel(self, tp: TensorParallel) -> LingBotVideoDiT:
        if not tp.enabled:
            return self
        for block in self.blocks:
            tp.apply_linear_pair(
                block.attn,
                colwise_names=("to_q", "to_k", "to_v"),
                rowwise_names=("to_out",),
            )
            if isinstance(block.ffn, SwiGLUMLP):
                tp.apply_linear_pair(
                    block.ffn,
                    colwise_names=("gate_proj", "up_proj"),
                    rowwise_names=("down_proj",),
                )
            elif isinstance(block.ffn, LingBotSparseMoE) and block.ffn.shared_experts is not None:
                tp.apply_linear_pair(
                    block.ffn.shared_experts,
                    colwise_names=("gate_proj", "up_proj"),
                    rowwise_names=("down_proj",),
                )
        return self

    def forward(
        self,
        hidden_states: torch.Tensor,
        timestep: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        encoder_attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz, channels, frames, height, width = hidden_states.shape
        pf, ph, pw = self.config.patch_size
        gt, gh, gw = frames // pf, height // ph, width // pw
        n_video = gt * gh * gw
        text_len_max = encoder_hidden_states.shape[1]
        device = hidden_states.device

        if encoder_attention_mask is not None:
            text_lens = encoder_attention_mask.sum(dim=-1).long().tolist()
        else:
            text_lens = [text_len_max] * bsz

        # Patchify: (B, C, T, H, W) -> (B, gt*gh*gw, pf*ph*pw*C)
        patches = hidden_states.reshape(bsz, channels, gt, pf, gh, ph, gw, pw)
        patches = patches.permute(0, 2, 4, 6, 3, 5, 7, 1).reshape(
            bsz, n_video, pf * ph * pw * channels
        )
        video_tokens = self.patch_embedder(patches.to(self.patch_embedder.weight.dtype))
        text_tokens = self.text_embedder(
            encoder_hidden_states.to(self.text_embedder.linear_1.weight.dtype)
        )
        joint = torch.cat([video_tokens, text_tokens], dim=1)
        joint_seq_len = joint.shape[1]

        rotary = torch.stack(
            [
                self.rope(
                    make_joint_position_ids(tl, gt, gh, gw, device, text_len_max=text_len_max)
                )
                for tl in text_lens
            ],
            dim=0,
        )

        key_mask: torch.Tensor | None = None
        if encoder_attention_mask is not None and any(tl < text_len_max for tl in text_lens):
            key_mask = torch.cat(
                [
                    torch.ones(bsz, n_video, dtype=torch.bool, device=device),
                    encoder_attention_mask.bool(),
                ],
                dim=1,
            )

        t_emb = self.time_embedder(self.time_proj(timestep.float()))
        temb_input = t_emb.unsqueeze(1).expand(bsz, joint_seq_len, -1)
        temb6 = self.time_modulation(temb_input.reshape(bsz * joint_seq_len, -1)).reshape(
            bsz, joint_seq_len, -1
        )

        # Ulysses Context Parallel: pad sequence to cp_size multiple and shard along dim 1.
        cp = self._cp if (self._cp is not None and self._cp.enabled) else None
        pad_size = 0
        if cp is not None:
            pad_size = (cp.size - (joint_seq_len % cp.size)) % cp.size
            if pad_size > 0:
                joint = F.pad(joint, (0, 0, 0, pad_size))
                rotary = F.pad(rotary, (0, 0, 0, pad_size))
                temb_input = F.pad(temb_input, (0, 0, 0, pad_size))
                temb6 = F.pad(temb6, (0, 0, 0, pad_size))
                if key_mask is None:
                    key_mask = torch.ones(bsz, joint_seq_len, dtype=torch.bool, device=device)
                key_mask = F.pad(key_mask, (0, pad_size), value=False)
            joint, rotary, temb_input, temb6 = cp.shard(joint, rotary, temb_input, temb6, dims=1)

        attention_mask: torch.Tensor | None = None
        moe_padding_mask: torch.Tensor | None = None
        if key_mask is not None:
            # Ulysses SDPA operates on the full sequence (head-sharded), so attention_mask stays
            # unsharded, while MoE runs on sequence-sharded tokens and needs the local shard.
            attention_mask = key_mask[:, None, None, :]
            local_key_mask = (
                cp.shard(key_mask.float(), dims=1)[0] if cp is not None else key_mask.float()
            )
            moe_padding_mask = local_key_mask.reshape(-1)

        # NOTE: Kept expanded/flattened to stay aligned with official varlen per-token modulation;
        # for per-sample `(B,)` timesteps, `time_modulation(t_emb).unsqueeze(1)` is equivalent.
        temb6_flat = temb6.reshape(temb6.shape[0] * temb6.shape[1], -1)
        for block in self.blocks:
            joint = block(
                joint,
                temb6_flat,
                rotary,
                attention_mask=attention_mask,
                moe_padding_mask=moe_padding_mask,
                cp=cp,
            )

        final_mod = self.norm_out_modulation(
            temb_input.reshape(joint.shape[0] * joint.shape[1], -1)
        )
        shift, scale = final_mod.reshape(joint.shape[0], joint.shape[1], -1).chunk(2, dim=-1)
        final_hidden = self.norm_out(joint.float()) * (1.0 + scale) + shift
        projected = self.proj_out(final_hidden.to(self.proj_out.weight.dtype))

        if cp is not None:
            (projected,) = cp.gather(projected, dims=1)
            if pad_size > 0:
                projected = projected[:, :-pad_size]

        video_out = projected[:, :n_video]
        c_out = self.config.out_channels
        return (
            video_out.reshape(bsz, gt, gh, gw, pf, ph, pw, c_out)
            .permute(0, 7, 1, 4, 2, 5, 3, 6)
            .reshape(bsz, c_out, frames, height, width)
        )

    @torch.no_grad()
    def update_router_bias(self, update_speed: float) -> dict[str, float]:
        """Apply DeepSeek-V3 auxiliary-loss-free load balancing to all MoE router biases."""
        routers = [
            block.ffn.router
            for block in self.blocks
            if isinstance(block.ffn, LingBotSparseMoE)
        ]
        if not routers:
            return {}

        device = routers[0].e_score_correction_bias.device
        loads = torch.stack([router.pop_expert_load(device) for router in routers], dim=0)
        if dist.is_initialized() and dist.get_world_size() > 1:
            dist.all_reduce(loads, op=dist.ReduceOp.SUM)

        has_tokens = loads.sum(dim=-1) > 0
        if not bool(has_tokens.any()):
            return {}

        avg_load = loads.mean(dim=-1, keepdim=True)
        bias_abs_sum = 0.0
        for idx, router in enumerate(routers):
            bias = router.e_score_correction_bias
            bias_local = bias.to_local() if isinstance(bias, DTensor) else bias
            if update_speed > 0.0 and bool(has_tokens[idx]):
                delta = torch.sign(avg_load[idx] - loads[idx]) * update_speed
                bias_local.add_(delta.to(dtype=bias_local.dtype))
            bias_abs_sum += float(bias_local.float().abs().mean().item())

        active_loads = loads[has_tokens]
        active_avg = avg_load[has_tokens].squeeze(-1).clamp_min(1.0)
        load_imbalance = (active_loads.max(dim=-1).values / active_avg).mean().item()
        return {
            "moe/load_max_over_mean": float(load_imbalance),
            "moe/bias_abs_mean": bias_abs_sum / len(routers),
        }


__all__ = [
    "GroupedExperts",
    "GroupTopKRouter",
    "LingBotAttention",
    "LingBotBlock",
    "LingBotSparseMoE",
    "LingBotVideoDiT",
]

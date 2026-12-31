"""Pure-PyTorch white-box MAGI-2 Diffusion Transformer (482B Multi-Head MoE + mHC).

Key design properties aligned with vflow:
- Zero ``diffusers`` dependency; plain ``nn.Module`` initialized from ``Magi2ModelConfig``.
- 1:1 parameter naming with ``sand-ai/MAGI-2`` (856 keys across 41 safetensors shards), with
  ``convert_pretrained_state_dict`` mapping ``*.moe_mlp.W_{gate_up,down}`` into
  ``*.moe_mlp.experts.W_{gate_up,down}`` so FSDP2 cleanly separates FP32 routers from BF16
  routed experts.
- Native DTensor ``ExpertParallel`` (supports head-sharded fixed-size EP when ``ep`` divides
  ``moe_num_heads`` and arbitrary ``ep`` dividing ``moe_num_heads * num_experts``, composing
  cleanly with ``expert_fsdp_mesh``) and Ulysses ``ContextParallel``.
- FlashAttention-3 / FlashAttention-2 with exact O(S) native SDPA attention-with-sinks fallback.
"""

from __future__ import annotations

import math

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn
from torch.distributed.tensor import DTensor

from core.distributed import ContextParallel, ExpertParallel
from example.magi2.config import Magi2ModelConfig

try:
    from flash_attn_interface import flash_attn_func as _flash_attn_func
except ImportError:
    try:
        from flash_attn import flash_attn_func as _flash_attn_func
    except ImportError:
        _flash_attn_func = None

VIDEO, AUDIO, TEXT = 0, 1, 2
NUM_MODALITY = 3


# ---------------------------------------------------------------------------
# Core building blocks
# ---------------------------------------------------------------------------


class ForwardContext:
    """Modality-sorted token permutation and per-modality token counts for one rank."""

    def __init__(self, modality: torch.Tensor, valid_seq_len: int) -> None:
        self.sort_indices = torch.argsort(modality, stable=True)
        self.restore_indices = torch.argsort(self.sort_indices)
        self.modality_counts = torch.bincount(modality, minlength=NUM_MODALITY).tolist()
        self.valid_seq_len = valid_seq_len


def rms_norm(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    modality_counts: list[int],
    eps: float,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """RMSNorm over the last dim with optional per-modality weights ``[num_modality * dim]``."""
    normed = x.float()
    normed = normed * torch.rsqrt(normed.pow(2).mean(-1, keepdim=True) + eps)
    if weight is None:
        return normed.to(out_dtype)
    scale = weight.float().view(-1, x.shape[-1])
    if scale.shape[0] > 1:
        repeats = torch.tensor(modality_counts, device=x.device, dtype=torch.int64)
        scale = scale.repeat_interleave(repeats, dim=0, output_size=x.shape[0])
        scale = scale.view(x.shape[0], *([1] * (x.dim() - 2)), x.shape[-1])
    return (normed * scale).to(out_dtype)


class RMSNorm(nn.Module):
    def __init__(
        self,
        dim: int,
        num_modality: int = 1,
        out_dtype: torch.dtype | None = None,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.num_modality = num_modality
        self.out_dtype = out_dtype
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(num_modality * dim, dtype=torch.float32))

    def reset_parameters(self) -> None:
        nn.init.ones_(self.weight)

    def forward(self, x: torch.Tensor, modality_counts: list[int]) -> torch.Tensor:
        return rms_norm(x, self.weight, modality_counts, self.eps, self.out_dtype or x.dtype)


class GroupedLinear(nn.Module):
    """Bias-free linear layer with one weight per modality ``[num_modality * out, in]``."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        num_modality: int = 1,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.num_modality = num_modality
        self.weight = nn.Parameter(
            torch.empty(num_modality * out_features, in_features, dtype=dtype)
        )

    def reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))

    def forward(
        self, x: torch.Tensor, modality_counts: list[int] | None = None
    ) -> torch.Tensor:
        if x.dtype != self.weight.dtype:
            x = x.to(self.weight.dtype)
        if self.num_modality == 1:
            return F.linear(x, self.weight)
        assert modality_counts is not None
        weight_by_modality = self.weight.view(
            self.num_modality, self.out_features, self.in_features
        )
        outputs: list[torch.Tensor] = []
        for modality_id, modality_tokens in enumerate(x.split(modality_counts)):
            if modality_tokens.shape[0] > 0:
                outputs.append(F.linear(modality_tokens, weight_by_modality[modality_id]))
        return torch.cat(outputs, dim=0)


def swiglu7(x: torch.Tensor) -> torch.Tensor:
    """Clamped SwiGLU in FP32 over concatenated ``[gate | up]`` features."""
    gate, up = x.chunk(2, dim=-1)
    gate_fp32 = gate.float().clamp(max=7.0)
    up_fp32 = up.float().clamp(-7.0, 7.0)
    return gate_fp32 * torch.sigmoid(1.702 * gate_fp32) * (up_fp32 + 1.0)


def apply_rope(
    x: torch.Tensor,
    rope: torch.Tensor,
    *,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Rotate leading ``rope.shape[-1]`` features of ``x [seq_len, heads, head_dim]``."""
    rope_half_dim = rope.shape[-1] // 2
    sin, cos = rope.float()[:, None].tensor_split(2, -1)
    x_fp32 = x.float()
    x_first_half = x_fp32[..., :rope_half_dim]
    x_second_half = x_fp32[..., rope_half_dim : 2 * rope_half_dim]
    x_unrotated = x_fp32[..., 2 * rope_half_dim :]
    rotated = torch.cat(
        [
            x_first_half * cos - x_second_half * sin,
            x_second_half * cos + x_first_half * sin,
            x_unrotated,
        ],
        dim=-1,
    )
    return rotated.to(out_dtype)


# ---------------------------------------------------------------------------
# Attention with sinks (FlashAttention + exact pure-PyTorch fallback)
# ---------------------------------------------------------------------------


def _attention_with_sinks_sdpa(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    sinks: torch.Tensor,
    valid_seq_len: int,
) -> torch.Tensor:
    """Native PyTorch ``scaled_dot_product_attention`` with per-head sink logits (O(S) memory)."""
    seq_len, num_heads_q, head_dim = query.shape
    num_heads_kv = key.shape[1]

    sdpa_query = query[:valid_seq_len].transpose(0, 1).unsqueeze(0)  # [1, H, valid, D]
    sdpa_key = torch.cat(
        [key[:valid_seq_len], key.new_zeros(1, num_heads_kv, head_dim)], dim=0
    )
    sdpa_key = sdpa_key.transpose(0, 1).unsqueeze(0)  # [1, G, valid + 1, D]
    sdpa_value = torch.cat(
        [value[:valid_seq_len], value.new_zeros(1, num_heads_kv, head_dim)], dim=0
    )
    sdpa_value = sdpa_value.transpose(0, 1).unsqueeze(0)  # [1, G, valid + 1, D]

    # Broadcast mask [1, H, 1, valid + 1]: 0 for valid keys, sinks for the zero-KV slot.
    attn_mask = torch.cat(
        [
            query.new_zeros(1, num_heads_q, 1, valid_seq_len),
            sinks.to(query.dtype).view(1, num_heads_q, 1, 1),
        ],
        dim=-1,
    )
    attn_out = F.scaled_dot_product_attention(
        sdpa_query,
        sdpa_key,
        sdpa_value,
        attn_mask=attn_mask,
        enable_gqa=(num_heads_kv != num_heads_q),
    )[0].transpose(0, 1)  # [valid, H, D]
    if valid_seq_len == seq_len:
        return attn_out
    return torch.cat(
        [attn_out, attn_out.new_zeros(seq_len - valid_seq_len, num_heads_q, head_dim)], dim=0
    )


def attention_with_sinks(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    sinks: torch.Tensor,
    valid: int,
    *,
    backend: str = "auto",
) -> torch.Tensor:
    """Softmax attention over the first ``valid`` rows with per-head sink logits."""
    use_flash = (
        backend == "flash"
        or (backend == "auto" and _flash_attn_func is not None and query.is_cuda)
    )
    if use_flash:
        if _flash_attn_func is None:
            raise RuntimeError("flash_attn is required when attention_backend='flash'")
        seq_len, num_heads_q, head_dim = query.shape
        flash_out = _flash_attn_func(
            query[None, :valid],
            key[None, :valid],
            value[None, :valid],
            softmax_scale=head_dim**-0.5,
            return_attn_probs=True,
        )
        attn_out, logsumexp = flash_out[0], flash_out[1]
        sink_scale = torch.sigmoid(logsumexp[0].transpose(0, 1) - sinks.float())
        attn_out = (attn_out[0].float() * sink_scale[..., None]).to(query.dtype)
        if valid == seq_len:
            return attn_out
        return torch.cat(
            [attn_out, attn_out.new_zeros(seq_len - valid, num_heads_q, head_dim)], dim=0
        )
    return _attention_with_sinks_sdpa(query, key, value, sinks, valid)


class Magi2Attention(nn.Module):
    """Grouped-query attention with QK RMSNorm, attention sinks, and sigmoid output gate."""

    def __init__(self, config: Magi2ModelConfig, num_modality: int) -> None:
        super().__init__()
        hidden_size = config.hidden_size
        head_dim = config.head_dim
        self.num_heads_q = config.num_heads_q
        self.num_heads_kv = config.num_heads_kv
        self.head_dim = head_dim
        self.q_size = self.num_heads_q * head_dim
        self.kv_size = self.num_heads_kv * head_dim
        self.attention_backend = config.attention_backend
        self._cp: ContextParallel | None = None

        self.pre_norm = RMSNorm(hidden_size, num_modality)
        self.linear_g = GroupedLinear(
            hidden_size, self.num_heads_q, num_modality, dtype=torch.float32
        )
        self.linear_qkv = GroupedLinear(hidden_size, self.q_size + 2 * self.kv_size, num_modality)
        self.linear_proj = GroupedLinear(self.q_size, hidden_size, num_modality)
        self.sinks = nn.Parameter(torch.zeros(self.num_heads_q, dtype=torch.float32))
        self.q_norm = RMSNorm(head_dim, num_modality, out_dtype=torch.float32)
        self.k_norm = RMSNorm(head_dim, num_modality, out_dtype=torch.float32)

    def reset_parameters(self) -> None:
        self.pre_norm.reset_parameters()
        self.linear_g.reset_parameters()
        self.linear_qkv.reset_parameters()
        self.linear_proj.reset_parameters()
        nn.init.zeros_(self.sinks)
        self.q_norm.reset_parameters()
        self.k_norm.reset_parameters()

    def set_context_parallel(self, cp: ContextParallel) -> None:
        if cp.enabled and self.num_heads_kv % cp.size != 0:
            raise ValueError(
                f"num_heads_kv ({self.num_heads_kv}) must be divisible by cp ({cp.size})"
            )
        self._cp = cp

    def forward(self, x: torch.Tensor, rope: torch.Tensor, ctx: ForwardContext) -> torch.Tensor:
        seq_len = x.shape[0]
        num_heads_q, num_heads_kv, head_dim = self.num_heads_q, self.num_heads_kv, self.head_dim

        normed = self.pre_norm(x, ctx.modality_counts)
        out_gate_logits = self.linear_g(normed.float(), ctx.modality_counts)
        query, key, value = self.linear_qkv(normed, ctx.modality_counts).split(
            [self.q_size, self.kv_size, self.kv_size], dim=1
        )
        attn_dtype = value.dtype

        # Norms run in modality-sorted order; RoPE and attention run in sequence order.
        query = apply_rope(
            self.q_norm(query.reshape(seq_len, num_heads_q, head_dim), ctx.modality_counts)[
                ctx.restore_indices
            ],
            rope,
            out_dtype=attn_dtype,
        )
        key = apply_rope(
            self.k_norm(key.reshape(seq_len, num_heads_kv, head_dim), ctx.modality_counts)[
                ctx.restore_indices
            ],
            rope,
            out_dtype=attn_dtype,
        )
        value = value.reshape(seq_len, num_heads_kv, head_dim)[ctx.restore_indices]

        sinks = self.sinks
        if self._cp is not None and self._cp.enabled:
            assert self._cp.mesh is not None
            query = self._cp.seq_all_to_all(query, scatter_dim=1, gather_dim=0)
            key = self._cp.seq_all_to_all(key, scatter_dim=1, gather_dim=0)
            value = self._cp.seq_all_to_all(value, scatter_dim=1, gather_dim=0)
            sinks = sinks.chunk(self._cp.size, dim=-1)[self._cp.mesh.get_local_rank()]
            attn_out = attention_with_sinks(
                query, key, value, sinks, ctx.valid_seq_len, backend=self.attention_backend
            )
            attn_out = self._cp.seq_all_to_all(attn_out, scatter_dim=0, gather_dim=1)
        else:
            attn_out = attention_with_sinks(
                query, key, value, sinks, ctx.valid_seq_len, backend=self.attention_backend
            )

        out_gate = torch.sigmoid(out_gate_logits).view(seq_len, num_heads_q)
        gated_out = (
            (attn_out[ctx.sort_indices].float() * out_gate.float()[..., None])
            .flatten(1)
            .to(self.linear_proj.weight.dtype)
        )
        return self.linear_proj(gated_out, ctx.modality_counts)


# ---------------------------------------------------------------------------
# Dense MLP & Multi-Head Latent MoE
# ---------------------------------------------------------------------------


class Magi2DenseMLP(nn.Module):
    """Per-modality dense SwiGLU7 MLP used in the first and last layers."""

    def __init__(self, hidden_size: int, intermediate_size: int, num_modality: int) -> None:
        super().__init__()
        self.pre_norm = RMSNorm(hidden_size, num_modality)
        self.gate_up_proj = GroupedLinear(hidden_size, 2 * intermediate_size, num_modality)
        self.down_proj = GroupedLinear(intermediate_size, hidden_size, num_modality)

    def reset_parameters(self) -> None:
        self.pre_norm.reset_parameters()
        self.gate_up_proj.reset_parameters()
        self.down_proj.reset_parameters()

    def forward(self, x: torch.Tensor, ctx: ForwardContext) -> torch.Tensor:
        normed = self.pre_norm(x, ctx.modality_counts)
        hidden = swiglu7(self.gate_up_proj(normed, ctx.modality_counts)).to(
            self.down_proj.weight.dtype
        )
        return self.down_proj(hidden, ctx.modality_counts)


class MultiHeadRouter(nn.Module):
    """FP32 sigmoid multi-head router with aux-loss-free expert load bias."""

    def __init__(
        self,
        num_heads: int,
        num_experts: int,
        head_dim: int,
        top_k: int,
        route_scale: float,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.num_experts = num_experts
        self.total_experts = num_heads * num_experts
        self.head_dim = head_dim
        self.top_k = top_k
        self.route_scale = route_scale
        self.weight = nn.Parameter(
            torch.empty(self.total_experts, head_dim, dtype=torch.float32)
        )
        self.register_buffer(
            "expert_bias", torch.zeros(self.total_experts, dtype=torch.float32), persistent=True
        )
        self._expert_load: torch.Tensor | None = None

    def reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        nn.init.zeros_(self.expert_bias)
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
            return torch.zeros(self.total_experts, device=device, dtype=torch.float32)
        load = self._expert_load
        self._expert_load = None
        return load.to(device=device, dtype=torch.float32)

    def forward(
        self,
        heads: torch.Tensor,
        *,
        head_range: tuple[int, int] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Route ``heads [S, H', D]`` -> ``(topk_weights, topk_expert_ids)`` of ``[H', S, k]``."""
        with torch.amp.autocast(heads.device.type, enabled=False):
            if head_range is None:
                head_start, head_end = 0, self.num_heads
            else:
                head_start, head_end = head_range
            num_local_heads = head_end - head_start
            expert_start = head_start * self.num_experts
            expert_end = head_end * self.num_experts

            router_weight = self.weight[expert_start:expert_end].float().view(
                num_local_heads, self.num_experts, self.head_dim
            )
            router_scores = torch.sigmoid(
                torch.einsum("shd,hed->hse", heads.float(), router_weight)
            )
            bias = self.expert_bias[expert_start:expert_end].to(
                device=router_scores.device, dtype=torch.float32
            )
            biased_scores = router_scores + bias.view(num_local_heads, 1, self.num_experts)
            topk_expert_ids = biased_scores.topk(self.top_k, dim=-1).indices
            topk_weights = (
                F.normalize(router_scores.gather(-1, topk_expert_ids), p=1, dim=-1, eps=1e-12)
                * self.route_scale
            )
        return topk_weights, topk_expert_ids


class MultiHeadGroupedExperts(nn.Module):
    """Stacked 3D SwiGLU7 experts (``W_gate_up``, ``W_down``) shardable on ``ep_mesh``."""

    # Keep chunks <= 64 experts so intermediate [N_chunk, 2 * expert_dim] activations stay small
    # (well below CUTLASS's 1024-group cap and avoiding multi-GiB SwiGLU spikes on 720p / 20s).
    _GROUPED_MM_CHUNK = 64

    def __init__(self, total_experts: int, head_dim: int, expert_dim: int) -> None:
        super().__init__()
        self.total_experts = total_experts
        self.head_dim = head_dim
        self.expert_dim = expert_dim
        self.W_gate_up = nn.Parameter(torch.empty(total_experts, 2 * expert_dim, head_dim))
        self.W_down = nn.Parameter(torch.empty(total_experts, head_dim, expert_dim))

    def reset_parameters(self) -> None:
        for param in (self.W_gate_up, self.W_down):
            target = param.to_local() if isinstance(param, DTensor) else param
            nn.init.kaiming_uniform_(target, a=math.sqrt(5))

    def _local_weights(self) -> tuple[torch.Tensor, torch.Tensor]:
        gate_up_weight = (
            self.W_gate_up.to_local() if isinstance(self.W_gate_up, DTensor) else self.W_gate_up
        )
        down_weight = self.W_down.to_local() if isinstance(self.W_down, DTensor) else self.W_down
        return gate_up_weight, down_weight

    def forward(self, tokens: torch.Tensor, tokens_per_expert: torch.Tensor) -> torch.Tensor:
        """Compute routed SwiGLU7 experts via ``torch._grouped_mm`` (chunked <=512 groups)."""
        gate_up_weight, down_weight = self._local_weights()
        num_local_experts = gate_up_weight.shape[0]
        all_offsets = tokens_per_expert.cumsum(0)
        if num_local_experts <= self._GROUPED_MM_CHUNK:
            gate_up_w = (
                gate_up_weight
                if gate_up_weight.dtype == tokens.dtype
                else gate_up_weight.to(tokens.dtype)
            )
            down_w = (
                down_weight if down_weight.dtype == tokens.dtype else down_weight.to(tokens.dtype)
            )
            expert_offsets = all_offsets.to(torch.int32)
            gate_up_out = torch._grouped_mm(tokens, gate_up_w.transpose(1, 2), offs=expert_offsets)
            hidden = swiglu7(gate_up_out).to(tokens.dtype)
            return torch._grouped_mm(hidden, down_w.transpose(1, 2), offs=expert_offsets)

        chunk_starts = list(range(0, num_local_experts, self._GROUPED_MM_CHUNK))
        chunk_ends = [min(s + self._GROUPED_MM_CHUNK, num_local_experts) for s in chunk_starts]
        tok_ends = all_offsets[[e - 1 for e in chunk_ends]].tolist()
        tok_starts = [0, *tok_ends[:-1]]

        outputs: list[torch.Tensor] = []
        for chunk_start, chunk_end, tok_start, tok_end in zip(
            chunk_starts, chunk_ends, tok_starts, tok_ends, strict=True
        ):
            if tok_start == tok_end:
                continue
            chunk_tokens = tokens[tok_start:tok_end]
            gate_up_w = (
                gate_up_weight[chunk_start:chunk_end]
                if gate_up_weight.dtype == tokens.dtype
                else gate_up_weight[chunk_start:chunk_end].to(tokens.dtype)
            )
            down_w = (
                down_weight[chunk_start:chunk_end]
                if down_weight.dtype == tokens.dtype
                else down_weight[chunk_start:chunk_end].to(tokens.dtype)
            )
            expert_offsets = (all_offsets[chunk_start:chunk_end] - tok_start).to(torch.int32)
            gate_up_out = torch._grouped_mm(
                chunk_tokens, gate_up_w.transpose(1, 2), offs=expert_offsets
            )
            hidden = swiglu7(gate_up_out).to(tokens.dtype)
            del gate_up_out
            outputs.append(torch._grouped_mm(hidden, down_w.transpose(1, 2), offs=expert_offsets))
        return torch.cat(outputs, dim=0)


class MultiHeadMoE(nn.Module):
    """Multi-Head Sparse MoE with head-sharded fixed-size ``ExpertParallel``."""

    def __init__(self, hidden_size: int, config: Magi2ModelConfig) -> None:
        super().__init__()
        if hidden_size % config.moe_num_heads != 0:
            raise ValueError(
                f"MoE hidden {hidden_size} does not split into {config.moe_num_heads} heads"
            )
        self.num_heads = config.moe_num_heads
        self.num_experts = config.num_experts
        self.total_experts = self.num_heads * self.num_experts
        self.top_k = config.top_k
        self.head_dim = hidden_size // self.num_heads
        self.expert_dim = config.expert_intermediate_size
        self._ep: ExpertParallel | None = None

        self.router = MultiHeadRouter(
            num_heads=self.num_heads,
            num_experts=self.num_experts,
            head_dim=self.head_dim,
            top_k=self.top_k,
            route_scale=config.route_scale,
        )
        self.experts = MultiHeadGroupedExperts(
            total_experts=self.total_experts,
            head_dim=self.head_dim,
            expert_dim=self.expert_dim,
        )

    def reset_parameters(self) -> None:
        self.router.reset_parameters()
        self.experts.reset_parameters()

    def set_expert_parallel(self, ep: ExpertParallel) -> None:
        """Shard 3D expert weights along ``expert_dim=0`` across ``ep_mesh`` (by MoE heads)."""
        if ep.enabled and self.num_heads % ep.size != 0:
            raise ValueError(
                f"moe_num_heads ({self.num_heads}) must be divisible by ep ({ep.size})"
            )
        self._ep = ep
        if not ep.enabled:
            return
        for attr in ("W_gate_up", "W_down"):
            orig = getattr(self.experts, attr)
            sharded = ep.shard_expert_parameter(
                orig.data,
                expert_dim=0,
                requires_grad=orig.requires_grad,
            )
            setattr(self.experts, attr, sharded)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq_len = x.shape[0]
        heads = x.view(seq_len, self.num_heads, self.head_dim)
        ep_enabled = self._ep is not None and self._ep.enabled
        ep_size = self._ep.size if ep_enabled else 1
        ep_rank = self._ep.mesh.get_local_rank() if (ep_enabled and self._ep.mesh) else 0
        num_local_heads = self.num_heads // ep_size
        head_start = ep_rank * num_local_heads
        head_end = head_start + num_local_heads
        num_local_experts = num_local_heads * self.num_experts

        # 1. Fixed-size seq -> head all-to-all across ep_mesh (no-op when ep == 1)
        if ep_enabled:
            assert self._ep is not None
            heads_for_ep = (
                heads.view(seq_len, ep_size, num_local_heads, self.head_dim)
                .transpose(0, 1)
                .contiguous()
            )
            local_head_tokens = self._ep.all_to_all_equal(heads_for_ep).reshape(
                ep_size * seq_len, num_local_heads, self.head_dim
            )
        else:
            local_head_tokens = heads

        # 2. Local routing for only this rank's heads
        topk_weights, topk_local_expert_ids = self.router(
            local_head_tokens, head_range=(head_start, head_end)
        )  # [num_local_heads, ep*S, top_k]

        # 3. Purely local grouped-GEMM expert computation (zero cross-rank token dispatch)
        head_offsets = (
            torch.arange(
                num_local_heads, device=x.device, dtype=topk_local_expert_ids.dtype
            )
            * self.num_experts
        )[:, None, None]
        flat_local_expert_ids = (
            (topk_local_expert_ids + head_offsets).transpose(0, 1).reshape(-1)
        )
        flat_topk_weights = topk_weights.transpose(0, 1).reshape(-1)

        sort_by_expert = torch.argsort(flat_local_expert_ids, stable=True)
        source_token_indices = sort_by_expert // self.top_k
        sorted_topk_weights = flat_topk_weights[sort_by_expert]
        tokens_per_local_expert = torch.bincount(
            flat_local_expert_ids, minlength=num_local_experts
        )

        if self.router.training and torch.is_grad_enabled():
            if ep_enabled:
                global_load = torch.zeros(
                    self.total_experts, device=x.device, dtype=tokens_per_local_expert.dtype
                )
                global_load[head_start * self.num_experts : head_end * self.num_experts] = (
                    tokens_per_local_expert
                )
                self.router.record_load(global_load)
            else:
                self.router.record_load(tokens_per_local_expert)

        flat_local_head_tokens = local_head_tokens.reshape(
            ep_size * seq_len * num_local_heads, self.head_dim
        )
        sorted_tokens = flat_local_head_tokens.index_select(0, source_token_indices)
        expert_out = self.experts(sorted_tokens, tokens_per_local_expert)

        local_out = torch.zeros(
            ep_size * seq_len * num_local_heads,
            self.head_dim,
            dtype=torch.float32,
            device=x.device,
        )
        local_out.index_add_(
            0, source_token_indices, expert_out.float() * sorted_topk_weights[:, None]
        )

        # 4. Fixed-size head -> seq all-to-all back across ep_mesh (no-op when ep == 1)
        if ep_enabled:
            assert self._ep is not None
            restored_heads = self._ep.all_to_all_equal(
                local_out.to(x.dtype).view(ep_size, seq_len, num_local_heads, self.head_dim)
            )
            return restored_heads.transpose(0, 1).reshape(seq_len, self.num_heads * self.head_dim)
        return local_out.view(seq_len, self.num_heads * self.head_dim).to(x.dtype)


class Magi2MoELayer(nn.Module):
    """Multi-Head Latent MoE + shared expert + per-modality shared expert."""

    def __init__(self, config: Magi2ModelConfig) -> None:
        super().__init__()
        hidden_size = config.hidden_size
        moe_hidden_size = config.split_merge_intermediate_size or hidden_size
        shared_dim = config.shared_expert_intermediate_size
        modality_dim = config.modality_specific_expert_intermediate_size

        self.pre_norm = RMSNorm(hidden_size, NUM_MODALITY)
        self.split_linear = GroupedLinear(hidden_size, moe_hidden_size)
        self.merge_linear = GroupedLinear(moe_hidden_size, hidden_size)
        self.moe_mlp = MultiHeadMoE(moe_hidden_size, config)
        self.shared_gate_up_proj = GroupedLinear(hidden_size, 2 * shared_dim)
        self.shared_down_proj = GroupedLinear(shared_dim, hidden_size)
        self.modality_gate_up_proj = GroupedLinear(hidden_size, 2 * modality_dim, NUM_MODALITY)
        self.modality_down_proj = GroupedLinear(modality_dim, hidden_size, NUM_MODALITY)

    def reset_parameters(self) -> None:
        self.pre_norm.reset_parameters()
        self.split_linear.reset_parameters()
        self.merge_linear.reset_parameters()
        self.moe_mlp.reset_parameters()
        self.shared_gate_up_proj.reset_parameters()
        self.shared_down_proj.reset_parameters()
        self.modality_gate_up_proj.reset_parameters()
        self.modality_down_proj.reset_parameters()

    def forward(self, x: torch.Tensor, ctx: ForwardContext) -> torch.Tensor:
        normed = self.pre_norm(x, ctx.modality_counts)
        routed_out = self.merge_linear(self.moe_mlp(self.split_linear(normed)))
        shared_hidden = swiglu7(self.shared_gate_up_proj(normed)).to(
            self.shared_down_proj.weight.dtype
        )
        shared_out = self.shared_down_proj(shared_hidden)
        modality_hidden = swiglu7(self.modality_gate_up_proj(normed, ctx.modality_counts)).to(
            self.modality_down_proj.weight.dtype
        )
        modality_out = self.modality_down_proj(modality_hidden, ctx.modality_counts)
        return routed_out + (shared_out + modality_out)


# ---------------------------------------------------------------------------
# Manifold-Constrained Hyper-Connections (mHC) & Transformer Layer
# ---------------------------------------------------------------------------


class HyperConnection(nn.Module):
    """mHC around one residual branch with 20-step Sinkhorn doubly-stochastic mixing."""

    SINKHORN_ITERS = 20
    EPS = 1e-12

    def __init__(self, num_streams: int, hidden_size: int, num_modality: int) -> None:
        super().__init__()
        self.num_streams = num_streams
        out_dim = 2 * num_streams + num_streams * num_streams
        self.proj = GroupedLinear(
            num_streams * hidden_size, out_dim, num_modality, dtype=torch.float32
        )
        self.bias = nn.Parameter(torch.zeros(out_dim, dtype=torch.float32))

    def reset_parameters(self) -> None:
        self.proj.reset_parameters()
        nn.init.zeros_(self.bias)

    def forward(
        self,
        streams: torch.Tensor,
        ctx: ForwardContext,
        *,
        out_dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Mix ``streams [T, N, C]`` into ``(h_post, h_res, branch_input)``."""
        seq_len, num_streams = streams.shape[0], self.num_streams
        with torch.amp.autocast(streams.device.type, enabled=False):
            normed = rms_norm(streams.flatten(1), None, [], 1e-6, torch.float32)
            logits = self.proj(normed, ctx.modality_counts) + self.bias.float()
            pre_logits, post_logits, res_logits = logits.split(
                [num_streams, num_streams, num_streams * num_streams], dim=-1
            )
            h_res = (
                torch.softmax(res_logits.view(seq_len, num_streams, num_streams), dim=-1)
                + self.EPS
            )
            for _ in range(self.SINKHORN_ITERS):
                h_res = h_res / (h_res.sum(dim=-2, keepdim=True) + self.EPS)
                h_res = h_res / (h_res.sum(dim=-1, keepdim=True) + self.EPS)
            h_pre = torch.sigmoid(pre_logits).to(out_dtype).float()
            branch_input = torch.einsum("tn,tnc->tc", h_pre, streams.float())
            h_post = (2.0 * torch.sigmoid(post_logits)).to(out_dtype)
            return h_post, h_res.to(out_dtype), branch_input.to(out_dtype)

    @staticmethod
    def post(
        streams: torch.Tensor,
        branch_out: torch.Tensor,
        h_post: torch.Tensor,
        h_res: torch.Tensor,
    ) -> torch.Tensor:
        branch_spread = torch.einsum("tn,tc->tnc", h_post.float(), branch_out.float())
        residual_mixed = torch.einsum("tij,tjc->tic", h_res.float(), streams.float())
        return (residual_mixed + branch_spread).to(streams.dtype)


class Magi2TransformerLayer(nn.Module):
    """Attention + Dense/MoE MLP, each wrapped by a ``HyperConnection``."""

    def __init__(self, config: Magi2ModelConfig, layer_idx: int) -> None:
        super().__init__()
        num_modality = NUM_MODALITY if config.is_mm_layer(layer_idx) else 1
        self.num_streams = config.num_stream
        self.attention = Magi2Attention(config, num_modality)
        if config.is_moe_layer(layer_idx):
            self.mlp: nn.Module = Magi2MoELayer(config)
        else:
            self.mlp = Magi2DenseMLP(config.hidden_size, config.intermediate_size, num_modality)
        self.mhc_attn = HyperConnection(self.num_streams, config.hidden_size, num_modality)
        self.mhc_mlp = HyperConnection(self.num_streams, config.hidden_size, num_modality)

    def reset_parameters(self) -> None:
        self.attention.reset_parameters()
        self.mlp.reset_parameters()
        self.mhc_attn.reset_parameters()
        self.mhc_mlp.reset_parameters()

    def forward(self, x: torch.Tensor, rope: torch.Tensor, ctx: ForwardContext) -> torch.Tensor:
        stream_dtype = x.dtype
        streams = x.view(x.shape[0], self.num_streams, -1)
        h_post, h_res, attn_in = self.mhc_attn(streams, ctx, out_dtype=stream_dtype)
        streams = HyperConnection.post(
            streams, self.attention(attn_in, rope, ctx), h_post, h_res
        )
        h_post, h_res, mlp_in = self.mhc_mlp(streams, ctx, out_dtype=stream_dtype)
        streams = HyperConnection.post(
            streams, self.mlp(mlp_in, ctx), h_post, h_res
        )
        return streams.reshape(x.shape[0], -1)


# ---------------------------------------------------------------------------
# Adapters & 4-axis Multimodal Fourier RoPE
# ---------------------------------------------------------------------------


def _freq_bands(num_bands: int, device: torch.device) -> torch.Tensor:
    exponent = torch.arange(0, num_bands, dtype=torch.int64, device=device).float() / num_bands
    return 1.0 / (10000.0**exponent)


class FourierRope(nn.Module):
    """3-axis or 4-axis multimodal ``[sin | cos]`` RoPE features (meta-device safe)."""

    def __init__(self, head_dim: int, multimodal: bool) -> None:
        super().__init__()
        self.head_dim = head_dim
        self.multimodal = multimodal
        self.num_bands = head_dim // 8

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        bands = _freq_bands(self.num_bands, device=coords.device)
        spatial_start_col = 1 if self.multimodal else 0
        spatial_coords = coords[:, spatial_start_col : spatial_start_col + 3].float()
        grid_sizes = coords[:, spatial_start_col + 3 : spatial_start_col + 6].float()
        ref_sizes = coords[:, spatial_start_col + 6 : spatial_start_col + 9].float()
        scales = (ref_sizes - 1.0) / (grid_sizes - 1.0)
        scales = torch.where(
            (ref_sizes == 1.0) & (grid_sizes == 1.0), torch.ones_like(scales), scales
        )
        centers = (grid_sizes - 1.0) / 2.0
        centers = torch.cat([torch.zeros_like(centers[:, :1]), centers[:, 1:]], dim=-1)
        normalized_pos = (spatial_coords - centers) * scales
        if self.multimodal:
            normalized_pos = torch.cat([coords[:, :1].float(), normalized_pos], dim=-1)
        angles = normalized_pos.unsqueeze(-1) * bands
        return torch.cat([angles.sin(), angles.cos()], dim=1).flatten(1)


class PreAdapter(nn.Module):
    """Embeds video, audio, and text rows into ``num_stream * hidden_size``."""

    def __init__(self, config: Magi2ModelConfig) -> None:
        super().__init__()
        self.width = config.hidden_size * config.num_stream
        self.text_in_channels = config.text_in_channels
        self.video_embedder = nn.Linear(config.video_in_channels, self.width, dtype=torch.float32)
        self.text_embedder = nn.Linear(config.text_in_channels, self.width, dtype=torch.float32)
        self.audio_embedder = nn.Linear(config.audio_in_channels, self.width, dtype=torch.float32)
        self.rope = FourierRope(
            config.hidden_size // config.num_heads_q, config.use_multimodal_rope
        )

    def reset_parameters(self) -> None:
        self.video_embedder.reset_parameters()
        self.text_embedder.reset_parameters()
        self.audio_embedder.reset_parameters()

    def forward(
        self,
        x: torch.Tensor,
        text: torch.Tensor,
        modality: torch.Tensor,
        *,
        out_dtype: torch.dtype,
    ) -> torch.Tensor:
        out = torch.zeros(x.shape[0], self.width, dtype=out_dtype, device=x.device)
        text_mask = modality == TEXT
        if text_mask.any():
            out[text_mask] = self.text_embedder(text.float()).to(out_dtype)
        for modality_id, embedder in (
            (AUDIO, self.audio_embedder),
            (VIDEO, self.video_embedder),
        ):
            modality_indices = (modality == modality_id).nonzero().flatten()
            if modality_indices.numel() > 0:
                out[modality_indices] = embedder(
                    x[modality_indices, : embedder.in_features].float()
                ).to(out_dtype)
        return out


class PostAdapter(nn.Module):
    """RMS-normalized video and audio rows projected to velocity outputs in FP32."""

    def __init__(self, config: Magi2ModelConfig) -> None:
        super().__init__()
        width = config.hidden_size * config.num_stream
        self.out_dim = max(config.video_in_channels, config.audio_in_channels)
        self.final_linear_video = nn.Linear(
            width, config.video_in_channels, bias=False, dtype=torch.float32
        )
        self.final_linear_audio = nn.Linear(
            width, config.audio_in_channels, bias=False, dtype=torch.float32
        )

    def reset_parameters(self) -> None:
        self.final_linear_video.reset_parameters()
        self.final_linear_audio.reset_parameters()

    def forward(self, x: torch.Tensor, modality: torch.Tensor) -> torch.Tensor:
        out = torch.zeros(x.shape[0], self.out_dim, dtype=torch.float32, device=x.device)
        for modality_id, head_linear in (
            (VIDEO, self.final_linear_video),
            (AUDIO, self.final_linear_audio),
        ):
            modality_indices = (modality == modality_id).nonzero().flatten()
            if modality_indices.numel() > 0:
                normed = rms_norm(x[modality_indices], None, [], 1e-6, torch.float32)
                out[modality_indices, : head_linear.out_features] = F.linear(
                    normed, head_linear.weight.float()
                )
        return out


# ---------------------------------------------------------------------------
# Top-level Model
# ---------------------------------------------------------------------------


class Magi2Block(nn.Module):
    """Matches official checkpoint prefix ``block.layers.<idx>``."""

    def __init__(self, config: Magi2ModelConfig) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            [Magi2TransformerLayer(config, idx) for idx in range(config.num_layers)]
        )


class Magi2Transformer(nn.Module):
    """Pure-PyTorch white-box MAGI-2 Diffusion Transformer."""

    def __init__(self, config: Magi2ModelConfig) -> None:
        super().__init__()
        self.config = config
        self._keep_in_fp32_modules = config.fp32_module_names()
        self._cp: ContextParallel | None = None
        self.pre_adapter = PreAdapter(config)
        self.post_adapter = PostAdapter(config)
        self.block = Magi2Block(config)

    def reset_parameters(self) -> None:
        self.pre_adapter.reset_parameters()
        self.post_adapter.reset_parameters()
        for layer in self.block.layers:
            layer.reset_parameters()

    def set_attention_backend(self, backend: str) -> None:
        for layer in self.block.layers:
            layer.attention.attention_backend = backend

    def enable_expert_parallel(self, ep: ExpertParallel) -> None:
        for layer in self.block.layers:
            if isinstance(layer.mlp, Magi2MoELayer):
                layer.mlp.moe_mlp.set_expert_parallel(ep)

    def enable_context_parallel(self, cp: ContextParallel) -> None:
        self._cp = cp
        for layer in self.block.layers:
            layer.attention.set_context_parallel(cp)

    @staticmethod
    def convert_pretrained_state_dict(
        state_dict: dict[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        """Map official ``*.moe_mlp.W_{gate_up,down}`` keys into ``*.moe_mlp.experts.*``."""
        converted: dict[str, torch.Tensor] = {}
        for key, value in state_dict.items():
            if key.endswith(".moe_mlp.W_gate_up"):
                converted[key[: -len("W_gate_up")] + "experts.W_gate_up"] = value
            elif key.endswith(".moe_mlp.W_down"):
                converted[key[: -len("W_down")] + "experts.W_down"] = value
            else:
                converted[key] = value
        return converted

    @torch.no_grad()
    def update_router_bias(self, update_speed: float) -> dict[str, float]:
        """Apply DeepSeek-V3 auxiliary-loss-free load balancing to all MoE router biases."""
        routers = [
            layer.mlp.moe_mlp.router
            for layer in self.block.layers
            if isinstance(layer.mlp, Magi2MoELayer)
        ]
        if not routers:
            return {}

        device = routers[0].expert_bias.device
        loads = torch.stack([router.pop_expert_load(device) for router in routers], dim=0)
        if dist.is_initialized() and dist.get_world_size() > 1:
            dist.all_reduce(loads, op=dist.ReduceOp.SUM)

        has_tokens = loads.sum(dim=-1) > 0
        if not bool(has_tokens.any()):
            return {}

        bias_abs_sum = 0.0
        imbalance_ratios: list[float] = []
        for idx, router in enumerate(routers):
            bias = router.expert_bias
            bias_local = bias.to_local() if isinstance(bias, DTensor) else bias
            layer_load = loads[idx].view(router.num_heads, router.num_experts)
            avg_load = layer_load.mean(dim=-1, keepdim=True)
            if update_speed > 0.0 and bool(has_tokens[idx]):
                delta = torch.sign(avg_load - layer_load).reshape(-1) * update_speed
                bias_local.add_(delta.to(dtype=bias_local.dtype))
            bias_abs_sum += float(bias_local.float().abs().mean().item())
            if bool(has_tokens[idx]):
                head_ratio = (
                    layer_load.max(dim=-1).values / avg_load.squeeze(-1).clamp_min(1.0)
                ).mean()
                imbalance_ratios.append(float(head_ratio.item()))

        return {
            "moe/load_max_over_mean": sum(imbalance_ratios) / max(len(imbalance_ratios), 1),
            "moe/bias_abs_mean": bias_abs_sum / len(routers),
        }

    def forward(
        self,
        x: torch.Tensor,
        text: torch.Tensor,
        coords: torch.Tensor,
        modality: torch.Tensor,
        time_features: torch.Tensor,
        valid: int,
    ) -> torch.Tensor:
        """Forward pass on one packed sequence ``[L, 64]`` -> velocity ``[L, 64]`` in FP32."""
        cp = self._cp
        if cp is not None and cp.enabled:
            assert cp.mesh is not None
            cp_size = cp.size
            cp_rank = cp.mesh.get_local_rank()
            total_seq_len = x.shape[0]
            if total_seq_len % cp_size != 0:
                raise ValueError(
                    f"sequence length ({total_seq_len}) must be divisible by cp ({cp_size})"
                )
            chunk_len = total_seq_len // cp_size
            rank_start, rank_end = cp_rank * chunk_len, (cp_rank + 1) * chunk_len
            is_text = modality == TEXT
            text_start = int(is_text[:rank_start].sum().item())
            text_end = int(is_text[:rank_end].sum().item())
            text = text[text_start:text_end]
            x = x[rank_start:rank_end]
            coords = coords[rank_start:rank_end]
            modality = modality[rank_start:rank_end]
            time_features = time_features[rank_start:rank_end]

        stream_dtype = self.block.layers[0].attention.linear_qkv.weight.dtype
        rope = self.pre_adapter.rope(coords)
        hidden = self.pre_adapter(x, text, modality, out_dtype=stream_dtype)
        # Out-of-place slice update to remain autograd-safe under activation checkpointing.
        time_dim = time_features.shape[-1]
        hidden = torch.cat([time_features.to(hidden.dtype), hidden[:, time_dim:]], dim=-1)

        ctx = ForwardContext(modality, valid)
        hidden = hidden[ctx.sort_indices]
        for layer in self.block.layers:
            hidden = layer(hidden, rope, ctx)
        hidden = hidden[ctx.restore_indices]

        out = self.post_adapter(hidden, modality)
        if cp is not None and cp.enabled:
            (out,) = cp.gather(out, dims=0)
        return out


__all__ = [
    "AUDIO",
    "ForwardContext",
    "FourierRope",
    "GroupedLinear",
    "HyperConnection",
    "Magi2Attention",
    "Magi2Block",
    "Magi2DenseMLP",
    "Magi2MoELayer",
    "Magi2Transformer",
    "Magi2TransformerLayer",
    "MultiHeadGroupedExperts",
    "MultiHeadMoE",
    "MultiHeadRouter",
    "NUM_MODALITY",
    "PostAdapter",
    "PreAdapter",
    "RMSNorm",
    "TEXT",
    "VIDEO",
    "apply_rope",
    "attention_with_sinks",
    "rms_norm",
    "swiglu7",
]

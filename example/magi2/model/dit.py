"""Pure-PyTorch white-box MAGI-2 Diffusion Transformer (482B Multi-Head MoE + mHC).

Key design properties aligned with vflow:
- Zero ``diffusers`` dependency; plain ``nn.Module`` initialized from ``Magi2ModelConfig``.
- 1:1 parameter naming with ``sand-ai/MAGI-2`` (856 keys across 41 safetensors shards), with
  ``convert_pretrained_state_dict`` mapping ``*.moe_mlp.W_{gate_up,down}`` into
  ``*.moe_mlp.experts.W_{gate_up,down}`` so FSDP2 cleanly separates FP32 routers from BF16
  routed experts.
- Native DTensor ``ExpertParallel`` (supports any ``ep`` dividing ``moe_num_heads * num_experts``
  and composes with ``expert_fsdp_mesh``) and Ulysses ``ContextParallel`` (supports any ``cp``
  dividing ``num_heads_kv``).
- Exact pure-PyTorch attention-with-sinks fallback alongside FlashAttention for CPU/unit testing.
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
    from flash_attn import flash_attn_func as _flash_attn_func
except ImportError:
    _flash_attn_func = None

VIDEO, AUDIO, TEXT = 0, 1, 2
NUM_MODALITY = 3


# ---------------------------------------------------------------------------
# Core building blocks
# ---------------------------------------------------------------------------


class ForwardContext:
    """Modality-sorted row permutation and per-modality slice lengths for one rank."""

    def __init__(self, modality: torch.Tensor, valid: int) -> None:
        self.perm = torch.argsort(modality, stable=True)
        self.inv_perm = torch.argsort(self.perm)
        self.sizes = torch.bincount(modality, minlength=NUM_MODALITY).tolist()
        self.valid = valid


def rms_norm(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    sizes: list[int],
    eps: float,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """RMSNorm over the last dim with optional per-modality weights ``[E * dim]``."""
    normed = x.float()
    normed = normed * torch.rsqrt(normed.pow(2).mean(-1, keepdim=True) + eps)
    if weight is None:
        return normed.to(out_dtype)
    scale = weight.float().view(-1, x.shape[-1])
    if scale.shape[0] > 1:
        repeats = torch.tensor(sizes, device=x.device, dtype=torch.int64)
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

    def forward(self, x: torch.Tensor, sizes: list[int]) -> torch.Tensor:
        return rms_norm(x, self.weight, sizes, self.eps, self.out_dtype or x.dtype)


class GroupedLinear(nn.Module):
    """Bias-free linear layer with one weight per modality ``[E * out, in]`` over sorted rows."""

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

    def forward(self, x: torch.Tensor, sizes: list[int] | None = None) -> torch.Tensor:
        if x.dtype != self.weight.dtype:
            x = x.to(self.weight.dtype)
        if self.num_modality == 1:
            return F.linear(x, self.weight)
        assert sizes is not None
        weight = self.weight.view(self.num_modality, self.out_features, self.in_features)
        chunks: list[torch.Tensor] = []
        for idx, rows in enumerate(x.split(sizes)):
            if rows.shape[0] > 0:
                chunks.append(F.linear(rows, weight[idx]))
        if not chunks:
            return x.new_empty(0, self.out_features)
        return torch.cat(chunks, dim=0)


def swiglu7_pair(gate: torch.Tensor, linear: torch.Tensor) -> torch.Tensor:
    """Clamped SwiGLU in FP32 matching MAGI-2."""
    gate_fp32 = gate.float().clamp(max=7.0)
    linear_fp32 = linear.float().clamp(-7.0, 7.0)
    return gate_fp32 * torch.sigmoid(1.702 * gate_fp32) * (linear_fp32 + 1.0)


def swiglu7(x: torch.Tensor) -> torch.Tensor:
    """Clamped SwiGLU of concatenated ``[gate | linear]`` features."""
    gate, linear = x.chunk(2, dim=-1)
    return swiglu7_pair(gate, linear)


def apply_rope(
    x: torch.Tensor,
    rope: torch.Tensor,
    *,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Rotate leading ``rope.shape[-1]`` features of ``x [rows, heads, head_dim]``."""
    half = rope.shape[-1] // 2
    sin, cos = rope.float()[:, None].tensor_split(2, -1)
    x_fp32 = x.float()
    x1, x2, rest = x_fp32[..., :half], x_fp32[..., half : 2 * half], x_fp32[..., 2 * half :]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin, rest], dim=-1).to(out_dtype)


# ---------------------------------------------------------------------------
# Attention with sinks (FlashAttention + exact pure-PyTorch fallback)
# ---------------------------------------------------------------------------


def _attention_with_sinks_sdpa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    sinks: torch.Tensor,
    valid: int,
) -> torch.Tensor:
    """Native PyTorch ``scaled_dot_product_attention`` with per-head sink logits (O(S) memory)."""
    seq_len, num_heads_q, head_dim = q.shape
    num_heads_kv = k.shape[1]
    if valid == 0:
        return q.new_zeros(seq_len, num_heads_q, head_dim)

    q_sdpa = q[:valid].transpose(0, 1).unsqueeze(0)  # [1, H, valid, D]
    k_sdpa = torch.cat([k[:valid], k.new_zeros(1, num_heads_kv, head_dim)], dim=0)
    k_sdpa = k_sdpa.transpose(0, 1).unsqueeze(0)  # [1, G, valid + 1, D]
    v_sdpa = torch.cat([v[:valid], v.new_zeros(1, num_heads_kv, head_dim)], dim=0)
    v_sdpa = v_sdpa.transpose(0, 1).unsqueeze(0)  # [1, G, valid + 1, D]

    # Broadcast mask [1, H, 1, valid + 1]: 0 for valid keys, sinks for the zero-KV slot.
    attn_mask = torch.cat(
        [
            q.new_zeros(1, num_heads_q, 1, valid),
            sinks.to(q.dtype).view(1, num_heads_q, 1, 1),
        ],
        dim=-1,
    )
    attn_out = F.scaled_dot_product_attention(
        q_sdpa,
        k_sdpa,
        v_sdpa,
        attn_mask=attn_mask,
        enable_gqa=(num_heads_kv != num_heads_q),
    )[0].transpose(0, 1)  # [valid, H, D]
    if valid == seq_len:
        return attn_out
    return torch.cat(
        [attn_out, attn_out.new_zeros(seq_len - valid, num_heads_q, head_dim)], dim=0
    )


def attention_with_sinks(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    sinks: torch.Tensor,
    valid: int,
    *,
    backend: str = "auto",
) -> torch.Tensor:
    """Softmax attention over the first ``valid`` rows with per-head sink logits."""
    use_flash = (
        backend == "flash"
        or (backend == "auto" and _flash_attn_func is not None and q.is_cuda)
    )
    if use_flash:
        if _flash_attn_func is None:
            raise RuntimeError("flash_attn is required when attention_backend='flash'")
        seq_len, num_heads_q, head_dim = q.shape
        out, lse, _ = _flash_attn_func(
            q[None, :valid],
            k[None, :valid],
            v[None, :valid],
            softmax_scale=head_dim**-0.5,
            return_attn_probs=True,
        )
        weight = torch.sigmoid(lse[0].transpose(0, 1) - sinks.float())
        out = (out[0].float() * weight[..., None]).to(q.dtype)
        if valid == seq_len:
            return out
        return torch.cat([out, out.new_zeros(seq_len - valid, num_heads_q, head_dim)], dim=0)
    return _attention_with_sinks_sdpa(q, k, v, sinks, valid)


class Magi2Attention(nn.Module):
    """Grouped-query attention with QK RMSNorm, attention sinks, and sigmoid output gate."""

    def __init__(self, config: Magi2ModelConfig, num_modality: int) -> None:
        super().__init__()
        hidden = config.hidden_size
        head_dim = config.head_dim
        self.num_heads_q = config.num_heads_q
        self.num_heads_kv = config.num_heads_kv
        self.head_dim = head_dim
        self.q_size = self.num_heads_q * head_dim
        self.kv_size = self.num_heads_kv * head_dim
        self.attention_backend = config.attention_backend
        self._cp: ContextParallel | None = None

        self.pre_norm = RMSNorm(hidden, num_modality)
        self.linear_g = GroupedLinear(hidden, self.num_heads_q, num_modality, dtype=torch.float32)
        self.linear_qkv = GroupedLinear(hidden, self.q_size + 2 * self.kv_size, num_modality)
        self.linear_proj = GroupedLinear(self.q_size, hidden, num_modality)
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
        rows = x.shape[0]
        num_heads_q, num_heads_kv, head_dim = self.num_heads_q, self.num_heads_kv, self.head_dim

        normed = self.pre_norm(x, ctx.sizes)
        gate_logits = self.linear_g(normed.float(), ctx.sizes)
        q, k, v = self.linear_qkv(normed, ctx.sizes).split(
            [self.q_size, self.kv_size, self.kv_size], dim=1
        )
        attn_dtype = v.dtype

        # Norms run in modality-sorted order; RoPE and attention run in sequence order.
        q = apply_rope(
            self.q_norm(q.reshape(rows, num_heads_q, head_dim), ctx.sizes)[ctx.inv_perm],
            rope,
            out_dtype=attn_dtype,
        )
        k = apply_rope(
            self.k_norm(k.reshape(rows, num_heads_kv, head_dim), ctx.sizes)[ctx.inv_perm],
            rope,
            out_dtype=attn_dtype,
        )
        v = v.reshape(rows, num_heads_kv, head_dim)[ctx.inv_perm]

        sinks = self.sinks
        if self._cp is not None and self._cp.enabled:
            assert self._cp.mesh is not None
            q = self._cp.seq_all_to_all(q, scatter_dim=1, gather_dim=0)
            k = self._cp.seq_all_to_all(k, scatter_dim=1, gather_dim=0)
            v = self._cp.seq_all_to_all(v, scatter_dim=1, gather_dim=0)
            sinks = sinks.chunk(self._cp.size, dim=-1)[self._cp.mesh.get_local_rank()]
            out = attention_with_sinks(
                q, k, v, sinks, ctx.valid, backend=self.attention_backend
            )
            out = self._cp.seq_all_to_all(out, scatter_dim=0, gather_dim=1)
        else:
            out = attention_with_sinks(
                q, k, v, sinks, ctx.valid, backend=self.attention_backend
            )

        gate = torch.sigmoid(gate_logits).view(rows, num_heads_q)
        out = (
            (out[ctx.perm].float() * gate.float()[..., None])
            .flatten(1)
            .to(self.linear_proj.weight.dtype)
        )
        return self.linear_proj(out, ctx.sizes)


# ---------------------------------------------------------------------------
# Dense MLP & Multi-Head Latent MoE
# ---------------------------------------------------------------------------


class Magi2DenseMLP(nn.Module):
    """Per-modality dense SwiGLU7 MLP used in the first and last layers."""

    def __init__(self, hidden: int, intermediate: int, num_modality: int) -> None:
        super().__init__()
        self.pre_norm = RMSNorm(hidden, num_modality)
        self.gate_up_proj = GroupedLinear(hidden, 2 * intermediate, num_modality)
        self.down_proj = GroupedLinear(intermediate, hidden, num_modality)

    def reset_parameters(self) -> None:
        self.pre_norm.reset_parameters()
        self.gate_up_proj.reset_parameters()
        self.down_proj.reset_parameters()

    def forward(self, x: torch.Tensor, ctx: ForwardContext) -> torch.Tensor:
        normed = self.pre_norm(x, ctx.sizes)
        hidden = swiglu7(self.gate_up_proj(normed, ctx.sizes)).to(self.down_proj.weight.dtype)
        return self.down_proj(hidden, ctx.sizes)


class MultiHeadRouter(nn.Module):
    """FP32 sigmoid multi-head router with aux-loss-free expert load bias."""

    def __init__(
        self,
        num_heads: int,
        num_experts: int,
        d_head: int,
        top_k: int,
        route_scale: float,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.num_experts = num_experts
        self.total_experts = num_heads * num_experts
        self.d_head = d_head
        self.top_k = top_k
        self.route_scale = route_scale
        self.weight = nn.Parameter(torch.empty(self.total_experts, d_head, dtype=torch.float32))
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

    def forward(self, heads: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Route ``heads [S, H, d_head]`` -> ``(probs [H, S, top_k], local_ids [H, S, top_k])``."""
        with torch.amp.autocast(heads.device.type, enabled=False):
            gate = self.weight.float().view(self.num_heads, self.num_experts, self.d_head)
            scores = torch.sigmoid(torch.einsum("shd,hed->hse", heads.float(), gate))
            bias = self.expert_bias.to(device=scores.device, dtype=torch.float32)
            biased = scores + bias.view(self.num_heads, 1, self.num_experts)
            local_ids = biased.topk(self.top_k, dim=-1).indices
            probs = (
                F.normalize(scores.gather(-1, local_ids), p=1, dim=-1, eps=1e-12)
                * self.route_scale
            )
        return probs, local_ids


class MultiHeadGroupedExperts(nn.Module):
    """Stacked 3D SwiGLU7 experts (``W_gate_up``, ``W_down``) shardable on ``ep_mesh``."""

    def __init__(self, total_experts: int, d_head: int, d_expert: int) -> None:
        super().__init__()
        self.total_experts = total_experts
        self.d_head = d_head
        self.d_expert = d_expert
        self.W_gate_up = nn.Parameter(torch.empty(total_experts, 2 * d_expert, d_head))
        self.W_down = nn.Parameter(torch.empty(total_experts, d_head, d_expert))

    def reset_parameters(self) -> None:
        for param in (self.W_gate_up, self.W_down):
            target = param.to_local() if isinstance(param, DTensor) else param
            nn.init.kaiming_uniform_(target, a=math.sqrt(5))

    def _local_weights(self) -> tuple[torch.Tensor, torch.Tensor]:
        w_gate_up = (
            self.W_gate_up.to_local() if isinstance(self.W_gate_up, DTensor) else self.W_gate_up
        )
        w_down = self.W_down.to_local() if isinstance(self.W_down, DTensor) else self.W_down
        return w_gate_up, w_down

    def forward(self, tokens: torch.Tensor, counts: torch.Tensor) -> torch.Tensor:
        w_gate_up, w_down = self._local_weights()
        count_list = counts.tolist()
        if sum(count_list) == 0:
            zero_anchor = (
                w_gate_up.reshape(-1)[:1].sum() + w_down.reshape(-1)[:1].sum()
            ).to(tokens.dtype) * 0.0
            return tokens * 0.0 + zero_anchor

        d_expert = self.d_expert
        splits = torch.split(tokens, count_list, dim=0)
        outputs: list[torch.Tensor] = []
        for idx, expert_tokens in enumerate(splits):
            if expert_tokens.numel() == 0:
                continue
            w_gu_i = (
                w_gate_up[idx]
                if w_gate_up.dtype == expert_tokens.dtype
                else w_gate_up[idx].to(expert_tokens.dtype)
            )
            w_down_i = (
                w_down[idx]
                if w_down.dtype == expert_tokens.dtype
                else w_down[idx].to(expert_tokens.dtype)
            )
            gate = expert_tokens @ w_gu_i[:d_expert].transpose(-2, -1)
            up = expert_tokens @ w_gu_i[d_expert:].transpose(-2, -1)
            hidden = swiglu7_pair(gate, up).to(expert_tokens.dtype)
            outputs.append(hidden @ w_down_i.transpose(-2, -1))
        return torch.cat(outputs, dim=0)


class MultiHeadMoE(nn.Module):
    """Multi-Head Sparse MoE with native ``ExpertParallel`` all-to-all dispatch.

    Each head ``h`` selects ``top_k`` of its own ``num_experts`` experts; flattening to global
    expert IDs ``h * num_experts + e`` enables arbitrary ``ep`` dividing
    ``num_heads * num_experts`` (including ``ep != cp`` and ``EDP > 1`` with ``expert_fsdp_mesh``).
    """

    def __init__(self, hidden: int, config: Magi2ModelConfig) -> None:
        super().__init__()
        if hidden % config.moe_num_heads != 0:
            raise ValueError(
                f"MoE hidden {hidden} does not split into {config.moe_num_heads} heads"
            )
        self.num_heads = config.moe_num_heads
        self.num_experts = config.num_experts
        self.total_experts = self.num_heads * self.num_experts
        self.top_k = config.top_k
        self.d_head = hidden // self.num_heads
        self.d_expert = config.expert_intermediate_size
        self._ep: ExpertParallel | None = None

        self.router = MultiHeadRouter(
            num_heads=self.num_heads,
            num_experts=self.num_experts,
            d_head=self.d_head,
            top_k=self.top_k,
            route_scale=config.route_scale,
        )
        self.experts = MultiHeadGroupedExperts(
            total_experts=self.total_experts,
            d_head=self.d_head,
            d_expert=self.d_expert,
        )

    def reset_parameters(self) -> None:
        self.router.reset_parameters()
        self.experts.reset_parameters()

    def set_expert_parallel(self, ep: ExpertParallel) -> None:
        """Shard 3D expert weights along ``expert_dim=0`` across ``ep_mesh``."""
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

    def _run_ep_experts(
        self,
        permuted_tokens: torch.Tensor,
        global_counts: torch.Tensor,
    ) -> torch.Tensor:
        assert self._ep is not None and self._ep.mesh is not None
        ep_size = self._ep.size
        local_num_experts = self.total_experts // ep_size

        counts_per_rank = global_counts.view(ep_size, local_num_experts)
        with torch.no_grad():
            recv_counts = self._ep.all_to_all_equal(counts_per_rank)

        input_splits = counts_per_rank.sum(dim=1).tolist()
        output_splits = recv_counts.sum(dim=1).tolist()

        dispatched = self._ep.all_to_all_varlen(
            permuted_tokens,
            output_splits=output_splits,
            input_splits=input_splits,
        )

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

        unsorted_local = torch.empty_like(local_out)
        unsorted_local[local_order] = local_out
        return self._ep.all_to_all_varlen(
            unsorted_local,
            output_splits=input_splits,
            input_splits=output_splits,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq_len = x.shape[0]
        heads = x.view(seq_len, self.num_heads, self.d_head)
        probs, local_ids = self.router(heads)  # [H, S, top_k]

        head_offsets = (
            torch.arange(self.num_heads, device=x.device, dtype=local_ids.dtype)
            * self.num_experts
        )[:, None, None]
        global_ids = (local_ids + head_offsets).transpose(0, 1).reshape(-1)  # [S * H * top_k]
        flat_probs = probs.transpose(0, 1).reshape(-1)  # [S * H * top_k]

        order = torch.argsort(global_ids, stable=True)
        head_token_indices = order // self.top_k
        sorted_weights = flat_probs[order]
        global_counts = torch.bincount(global_ids, minlength=self.total_experts)
        self.router.record_load(global_counts)

        flat_heads = heads.reshape(seq_len * self.num_heads, self.d_head)
        permuted_tokens = flat_heads.index_select(0, head_token_indices)

        if self._ep is not None and self._ep.enabled:
            expert_out = self._run_ep_experts(permuted_tokens, global_counts)
        else:
            expert_out = self.experts(permuted_tokens, global_counts)

        out = torch.zeros(
            seq_len * self.num_heads, self.d_head, dtype=torch.float32, device=x.device
        )
        out.index_add_(0, head_token_indices, expert_out.float() * sorted_weights[:, None])
        return out.view(seq_len, self.num_heads * self.d_head).to(x.dtype)


class Magi2MoELayer(nn.Module):
    """Multi-Head Latent MoE + shared expert + per-modality shared expert."""

    def __init__(self, config: Magi2ModelConfig) -> None:
        super().__init__()
        hidden = config.hidden_size
        mid = config.split_merge_intermediate_size or hidden
        shared = config.shared_expert_intermediate_size
        specific = config.modality_specific_expert_intermediate_size

        self.pre_norm = RMSNorm(hidden, NUM_MODALITY)
        self.split_linear = GroupedLinear(hidden, mid)
        self.merge_linear = GroupedLinear(mid, hidden)
        self.moe_mlp = MultiHeadMoE(mid, config)
        self.shared_gate_up_proj = GroupedLinear(hidden, 2 * shared)
        self.shared_down_proj = GroupedLinear(shared, hidden)
        self.modality_gate_up_proj = GroupedLinear(hidden, 2 * specific, NUM_MODALITY)
        self.modality_down_proj = GroupedLinear(specific, hidden, NUM_MODALITY)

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
        normed = self.pre_norm(x, ctx.sizes)
        routed = self.merge_linear(self.moe_mlp(self.split_linear(normed)))
        shared_hidden = swiglu7(self.shared_gate_up_proj(normed)).to(
            self.shared_down_proj.weight.dtype
        )
        shared = self.shared_down_proj(shared_hidden)
        specific_hidden = swiglu7(self.modality_gate_up_proj(normed, ctx.sizes)).to(
            self.modality_down_proj.weight.dtype
        )
        specific = self.modality_down_proj(specific_hidden, ctx.sizes)
        return routed + (shared + specific)


# ---------------------------------------------------------------------------
# Manifold-Constrained Hyper-Connections (mHC) & Transformer Layer
# ---------------------------------------------------------------------------


class HyperConnection(nn.Module):
    """mHC around one residual branch with 20-step Sinkhorn doubly-stochastic mixing."""

    SINKHORN_ITERS = 20
    EPS = 1e-12

    def __init__(self, num_stream: int, hidden_size: int, num_modality: int) -> None:
        super().__init__()
        self.n = num_stream
        out_dim = 2 * num_stream + num_stream * num_stream
        self.proj = GroupedLinear(
            num_stream * hidden_size, out_dim, num_modality, dtype=torch.float32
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
        """Mix ``streams [T, n, c]`` into ``(h_post [T, n], h_res [T, n, n], branch_in [T, c])``."""
        seq_len, num_stream = streams.shape[0], self.n
        with torch.amp.autocast(streams.device.type, enabled=False):
            normed = rms_norm(streams.flatten(1), None, [], 1e-6, torch.float32)
            logits = self.proj(normed, ctx.sizes) + self.bias.float()
            pre_logits, post_logits, res_logits = logits.split(
                [num_stream, num_stream, num_stream * num_stream], dim=-1
            )
            mix = torch.softmax(res_logits.view(seq_len, num_stream, num_stream), dim=-1) + self.EPS
            for _ in range(self.SINKHORN_ITERS):
                mix = mix / (mix.sum(dim=-2, keepdim=True) + self.EPS)
                mix = mix / (mix.sum(dim=-1, keepdim=True) + self.EPS)
            pre_weights = torch.sigmoid(pre_logits).to(out_dtype).float()
            mixed = torch.einsum("tn,tnc->tc", pre_weights, streams.float())
            h_post = (2.0 * torch.sigmoid(post_logits)).to(out_dtype)
            return h_post, mix.to(out_dtype), mixed.to(out_dtype)

    @staticmethod
    def post(
        streams: torch.Tensor,
        branch_out: torch.Tensor,
        h_post: torch.Tensor,
        h_res: torch.Tensor,
    ) -> torch.Tensor:
        spread = torch.einsum("tn,tc->tnc", h_post.float(), branch_out.float())
        mixed = torch.einsum("tij,tjc->tic", h_res.float(), streams.float())
        return (mixed + spread).to(streams.dtype)


class Magi2TransformerLayer(nn.Module):
    """Attention + Dense/MoE MLP, each wrapped by a ``HyperConnection``."""

    def __init__(self, config: Magi2ModelConfig, layer_idx: int) -> None:
        super().__init__()
        num_modality = NUM_MODALITY if config.is_mm_layer(layer_idx) else 1
        self.n = config.num_stream
        self.attention = Magi2Attention(config, num_modality)
        if config.is_moe_layer(layer_idx):
            self.mlp: nn.Module = Magi2MoELayer(config)
        else:
            self.mlp = Magi2DenseMLP(config.hidden_size, config.intermediate_size, num_modality)
        self.mhc_attn = HyperConnection(self.n, config.hidden_size, num_modality)
        self.mhc_mlp = HyperConnection(self.n, config.hidden_size, num_modality)

    def reset_parameters(self) -> None:
        self.attention.reset_parameters()
        self.mlp.reset_parameters()
        self.mhc_attn.reset_parameters()
        self.mhc_mlp.reset_parameters()

    def forward(self, x: torch.Tensor, rope: torch.Tensor, ctx: ForwardContext) -> torch.Tensor:
        stream_dtype = x.dtype
        streams = x.view(x.shape[0], self.n, -1)
        h_post, h_res, attn_in = self.mhc_attn(streams, ctx, out_dtype=stream_dtype)
        streams = HyperConnection.post(
            streams, self.attention(attn_in, rope, ctx), h_post, h_res
        )
        h_post, h_res, mlp_in = self.mhc_mlp(streams, ctx, out_dtype=stream_dtype)
        streams = HyperConnection.post(streams, self.mlp(mlp_in, ctx), h_post, h_res)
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
        first = 1 if self.multimodal else 0
        thw = coords[:, first : first + 3].float()
        sizes = coords[:, first + 3 : first + 6].float()
        refs = coords[:, first + 6 : first + 9].float()
        scales = (refs - 1.0) / (sizes - 1.0)
        scales = torch.where((refs == 1.0) & (sizes == 1.0), torch.ones_like(scales), scales)
        centers = (sizes - 1.0) / 2.0
        centers = torch.cat([torch.zeros_like(centers[:, :1]), centers[:, 1:]], dim=-1)
        pos = (thw - centers) * scales
        if self.multimodal:
            pos = torch.cat([coords[:, :1].float(), pos], dim=-1)
        proj = pos.unsqueeze(-1) * bands
        return torch.cat([proj.sin(), proj.cos()], dim=1).flatten(1)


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
        for mod, linear in ((AUDIO, self.audio_embedder), (VIDEO, self.video_embedder)):
            rows = (modality == mod).nonzero().flatten()
            if rows.numel() > 0:
                out[rows] = linear(x[rows, : linear.in_features].float()).to(out_dtype)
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
        for mod, linear in ((VIDEO, self.final_linear_video), (AUDIO, self.final_linear_audio)):
            rows = (modality == mod).nonzero().flatten()
            if rows.numel() > 0:
                normed = rms_norm(x[rows], None, [], 1e-6, torch.float32)
                out[rows, : linear.out_features] = F.linear(normed, linear.weight.float())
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
            total_rows = x.shape[0]
            if total_rows % cp_size != 0:
                raise ValueError(
                    f"sequence length ({total_rows}) must be divisible by cp ({cp_size})"
                )
            share = total_rows // cp_size
            start, end = cp_rank * share, (cp_rank + 1) * share
            is_text = modality == TEXT
            text_start = int(is_text[:start].sum().item())
            text_end = int(is_text[:end].sum().item())
            text = text[text_start:text_end]
            x = x[start:end]
            coords = coords[start:end]
            modality = modality[start:end]
            time_features = time_features[start:end]

        stream_dtype = self.block.layers[0].attention.linear_qkv.weight.dtype
        rope = self.pre_adapter.rope(coords)
        hidden = self.pre_adapter(x, text, modality, out_dtype=stream_dtype)
        # Out-of-place slice update to remain autograd-safe under activation checkpointing.
        t_dim = time_features.shape[-1]
        hidden = torch.cat([time_features.to(hidden.dtype), hidden[:, t_dim:]], dim=-1)

        ctx = ForwardContext(modality, valid)
        hidden = hidden[ctx.perm]
        for layer in self.block.layers:
            hidden = layer(hidden, rope, ctx)
        hidden = hidden[ctx.inv_perm]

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
    "swiglu7_pair",
]

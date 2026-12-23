"""Multi-GPU CUDA/NCCL distributed integration test suite for refactored vflow core.

Run on a multi-GPU node via torchrun:
    torchrun --standalone --nproc_per_node=2 -m tests.test_gpu_distributed
(Also supports 4 or 8 GPUs automatically.)
"""

from __future__ import annotations

import json
import shutil
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F
from safetensors.torch import save_file
from torch import nn
from torch.distributed.tensor import DTensor, Shard
from torch.utils.data import Dataset

from core.common import (
    EMA,
    CheckpointComponent,
    CheckpointManager,
    LRSchedulerManager,
    ModelManager,
    OptimizerManager,
    disable_lora_adapter,
)
from core.config import (
    ActivationCheckpointConfig,
    CheckpointConfig,
    CompilationConfig,
    DataLoaderConfig,
    DistributedConfig,
    EMAConfig,
    FSDPConfig,
    LoggingConfig,
    LoRAConfig,
    LRSchedulerConfig,
    OptimizerConfig,
    ParallelConfig,
    PPConfig,
    TrainingConfig,
    ValidationConfig,
)
from core.distributed import (
    FSDP,
    ContextParallel,
    DistributedManager,
    ExpertParallel,
    GradNormClipper,
    PipelineParallel,
    TensorParallel,
    build_parallel_meshes,
)
from core.trainer import BaseTrainer


class AttentionBlock(nn.Module):
    def __init__(self, dim: int = 64, num_heads: int = 4) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.norm1 = nn.RMSNorm(dim)
        self.q = nn.Linear(dim, dim, bias=False)
        self.k = nn.Linear(dim, dim, bias=False)
        self.v = nn.Linear(dim, dim, bias=False)
        self.o = nn.Linear(dim, dim, bias=False)
        self.norm2 = nn.RMSNorm(dim)
        self.ffn_in = nn.Linear(dim, dim * 2)
        self.ffn_out = nn.Linear(dim * 2, dim)

    def forward(
        self,
        x: torch.Tensor,
        cp: ContextParallel | None = None,
    ) -> torch.Tensor:
        x = x.to(dtype=self.norm1.weight.dtype)
        h = self.norm1(x)
        q, k, v = self.q(h), self.k(h), self.v(h)
        if cp is not None and cp.enabled:
            q = cp.sequence_to_head(q)
            k = cp.sequence_to_head(k)
            v = cp.sequence_to_head(v)
        bsz, seq_len, width = q.shape
        local_heads = width // self.head_dim
        q = q.view(bsz, seq_len, local_heads, self.head_dim).transpose(1, 2)
        k = k.view(bsz, seq_len, local_heads, self.head_dim).transpose(1, 2)
        v = v.view(bsz, seq_len, local_heads, self.head_dim).transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v)
        attn = attn.transpose(1, 2).contiguous().view(bsz, seq_len, width)
        if cp is not None and cp.enabled:
            attn = cp.head_to_sequence(attn)
        x = x + self.o(attn)
        x = x + self.ffn_out(F.silu(self.ffn_in(self.norm2(x))))
        return x


class SyntheticDiT(nn.Module):
    _keep_in_fp32_modules = ("proj_in", "proj_out")

    def __init__(self, in_dim: int = 16, dim: int = 64, depth: int = 2, heads: int = 4) -> None:
        super().__init__()
        self.proj_in = nn.Linear(in_dim, dim)
        self.draft_proj_in = nn.Linear(in_dim, dim)
        self.blocks = nn.ModuleList([AttentionBlock(dim, heads) for _ in range(depth)])
        self.proj_out = nn.Linear(dim, in_dim)
        self.cp: ContextParallel | None = None

    def reset_parameters(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.RMSNorm):
                nn.init.ones_(module.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.proj_in(x.float()) + self.draft_proj_in(x.float())
        if self.cp is not None and self.cp.enabled:
            (h,) = self.cp.shard(h, dims=1)
        for block in self.blocks:
            h = block(h, cp=self.cp)
        if self.cp is not None and self.cp.enabled:
            (h,) = self.cp.gather(h, dims=1)
        return self.proj_out(h.float())


class SyntheticSeqDataset(Dataset):
    def __init__(self, count: int = 17, seq_len: int = 16, in_dim: int = 16) -> None:
        gen = torch.Generator().manual_seed(2026)
        self.x = torch.randn(count, seq_len, in_dim, generator=gen)
        self.y = torch.roll(self.x, shifts=1, dims=-1) * 0.5

    def __len__(self) -> int:
        return self.x.shape[0]

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        return {"x": self.x[index], "y": self.y[index]}


def _shared_temp_dir(dist_mgr: DistributedManager) -> Path:
    holder = [tempfile.mkdtemp(prefix="vflow_gpu_test_") if dist_mgr.is_master else ""]
    if dist_mgr.world_size > 1:
        dist.broadcast_object_list(holder, src=0, device=dist_mgr.device)
    return Path(holder[0])


def verify_fsdp2_lora_streaming_and_disable_adapter(
    dist_mgr: DistributedManager,
    work_dir: Path,
) -> None:
    ckpt_mgr = CheckpointManager(
        CheckpointConfig(directory=str(work_dir / "lora_ckpts"), load_batch_size=3),
        dist_mgr,
    )
    assembler = ModelManager(dist_mgr, ckpt_mgr)

    # Save 2-shard base model on Rank 0.
    shards_dir = work_dir / "base_shards"
    torch.manual_seed(99)
    ref_base = SyntheticDiT().to(dist_mgr.device)
    if dist_mgr.is_master:
        shards_dir.mkdir(parents=True, exist_ok=True)
        sd = {k: v.cpu() for k, v in ref_base.state_dict().items()}
        keys = list(sd.keys())
        half = len(keys) // 2
        save_file({k: sd[k] for k in keys[:half]}, str(shards_dir / "01.safetensors"))
        save_file({k: sd[k] for k in keys[half:]}, str(shards_dir / "02.safetensors"))
    dist_mgr.barrier()

    lora_cfg = LoRAConfig(
        enabled=True,
        rank=4,
        alpha=8.0,
        target_modules=("q", "k", "v", "o"),
        extra_trainable_modules=("draft_proj_in",),
    )
    parallel_cfg = ParallelConfig(
        fsdp=FSDPConfig(
            enabled=True,
            module_names=("blocks",),
            keep_in_fp32_modules=("proj_in", "draft_proj_in", "proj_out"),
            param_dtype="bfloat16",
            cast_forward_inputs=False,
        ),
        activation_checkpoint=ActivationCheckpointConfig(enabled=True, module_names=("blocks",)),
        compilation=CompilationConfig(enabled=True, module_names=("blocks",), fullgraph=False),
    )

    model = assembler.build(
        SyntheticDiT,
        name="lora_dit",
        meta_init=True,
        dtype="bfloat16",
        lora=lora_cfg,
        parallel=parallel_cfg,
        pretrained_path=shards_dir,
        strict_load=False,
    )

    x = torch.randn(2, 16, 16, device=dist_mgr.device)
    with torch.no_grad():
        ref_out = ref_base(x)
        init_out = model(x)
    assert torch.allclose(init_out, ref_out, atol=2e-2, rtol=2e-2)

    # Perturb LoRA B and verify zero-copy disable_lora_adapter recovers reference base output!
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "lora_B" in name:
                local_p = param.to_local() if isinstance(param, DTensor) else param
                local_p.fill_(0.25)

        policy_out = model(x)
        assert not torch.allclose(policy_out, ref_out, atol=1e-2)
        with disable_lora_adapter(model):
            disabled_out = model(x)
        restored_out = model(x)

    assert torch.allclose(disabled_out, ref_out, atol=2e-2, rtol=2e-2)
    assert torch.allclose(restored_out, policy_out, atol=1e-5)


def verify_context_parallel_gradient_parity(dist_mgr: DistributedManager) -> None:
    if dist_mgr.world_size < 2 or dist_mgr.world_size % 2 != 0:
        return

    cp_degree = 2
    dp_shard = dist_mgr.world_size // cp_degree
    meshes = build_parallel_meshes(
        device_type="cuda",
        world_size=dist_mgr.world_size,
        dp_replicate=1,
        dp_shard=dp_shard,
        cp=cp_degree,
    )
    cp = ContextParallel(meshes.cp)

    torch.manual_seed(1234)
    ref_model = SyntheticDiT(in_dim=16, dim=64, depth=2, heads=4).to(dist_mgr.device)
    torch.manual_seed(1234)
    cp_model = SyntheticDiT(in_dim=16, dim=64, depth=2, heads=4).to(dist_mgr.device)
    cp_model.cp = cp
    cp_model = FSDP(meshes.fsdp).apply(
        cp_model,
        FSDPConfig(
            enabled=True,
            module_names=("blocks",),
            param_dtype="float32",
            reduce_dtype="float32",
            cast_forward_inputs=False,
        ),
    )

    torch.manual_seed(777)
    x = torch.randn(2, 16, 16, device=dist_mgr.device)
    target = torch.randn(2, 16, 16, device=dist_mgr.device)

    ref_loss = F.mse_loss(ref_model(x), target)
    ref_loss.backward()

    cp_loss = F.mse_loss(cp_model(x), target)
    cp_loss.backward()

    assert torch.allclose(ref_loss, cp_loss, atol=1e-5)
    for (name, ref_p), (_, cp_p) in zip(
        ref_model.named_parameters(),
        cp_model.named_parameters(),
        strict=True,
    ):
        cp_grad = cp_p.grad.full_tensor() if isinstance(cp_p.grad, DTensor) else cp_p.grad
        assert torch.allclose(ref_p.grad, cp_grad, atol=1e-4), f"CP grad mismatch on {name}"


def verify_moe_ep_multi_mesh_clip_and_dcp(
    dist_mgr: DistributedManager,
    work_dir: Path,
) -> None:
    if dist_mgr.world_size < 2 or dist_mgr.world_size % 2 != 0:
        return

    ep_degree = 2
    meshes = build_parallel_meshes(
        device_type="cuda",
        world_size=dist_mgr.world_size,
        dp_replicate=1,
        dp_shard=dist_mgr.world_size,
        cp=1,
        ep=ep_degree,
    )
    ep = ExpertParallel(meshes.ep)

    class ToyMoE(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            torch.manual_seed(321)
            global_dense = torch.randn(16, 16, device=dist_mgr.device)
            global_experts = torch.randn(4, 16, 16, device=dist_mgr.device)
            self.dense = nn.Parameter(
                DTensor.from_local(
                    global_dense.chunk(dist_mgr.world_size, dim=0)[dist_mgr.rank].clone(),
                    device_mesh=meshes.fsdp,
                    placements=[Shard(0)],
                )
            )
            ep_rank = meshes.ep.get_local_rank()
            self.experts = nn.Parameter(
                DTensor.from_local(
                    global_experts.chunk(ep_degree, dim=0)[ep_rank].clone(),
                    device_mesh=meshes.ep,
                    placements=[Shard(0)],
                )
            )

    moe = ToyMoE()
    moe.dense.grad = DTensor.from_local(
        torch.full_like(moe.dense.to_local(), 0.5),
        device_mesh=meshes.fsdp,
        placements=[Shard(0)],
    )
    moe.experts.grad = DTensor.from_local(
        torch.full_like(moe.experts.to_local(), 1.0),
        device_mesh=meshes.ep,
        placements=[Shard(0)],
    )
    expected_norm = ((16 * 16 * 0.25) + (4 * 16 * 16 * 1.0)) ** 0.5
    clipper = GradNormClipper(max_norm=2.0)
    measured = clipper.clip(moe)
    assert measured is not None
    assert abs(float(measured.item()) - expected_norm) < 1e-3

    # Verify equal-split EP token all-to-all roundtrip
    tokens = torch.arange(
        8 * 4, device=dist_mgr.device, dtype=torch.float32
    ).view(8, 4) + (dist_mgr.rank * 100.0)
    dispatched = ep.all_to_all_equal(tokens)
    combined = ep.all_to_all_equal(dispatched)
    assert torch.allclose(combined, tokens)

    # Verify DCP save & load_dcp_weights on heterogeneous DTensor meshes
    mgr = CheckpointManager(CheckpointConfig(directory=str(work_dir / "moe_dcp")), dist_mgr)
    saved = mgr.save_checkpoint(
        step=5,
        components={"generator": CheckpointComponent(model=moe)},
        training_state={"global_step": 5},
    )
    moe_restored = ToyMoE()
    with torch.no_grad():
        moe_restored.dense.to_local().zero_()
        moe_restored.experts.to_local().zero_()
    mgr.load_dcp_weights(moe_restored, saved)
    assert torch.allclose(moe_restored.dense.to_local(), moe.dense.to_local())
    assert torch.allclose(moe_restored.experts.to_local(), moe.experts.to_local())


@dataclass(kw_only=True, slots=True)
class GPUTrainerConfig:
    training: TrainingConfig = field(
        default_factory=lambda: TrainingConfig(
            seed=42,
            steps=4,
            grad_accum_steps=2,
            autocast_dtype=None,
            matmul_precision="highest",
            max_grad_norm=1.0,
        )
    )
    validation: ValidationConfig = field(
        default_factory=lambda: ValidationConfig(enabled=True, interval=2, max_batches=4)
    )
    dataloader: DataLoaderConfig = field(
        default_factory=lambda: DataLoaderConfig(batch_size=2, num_workers=0, shuffle=True)
    )
    optimizer: OptimizerConfig = field(
        default_factory=lambda: OptimizerConfig(
            lr=2e-3,
            weight_decay=0.02,
            no_decay_norm_and_bias=True,
            lr_scales=((r"^draft_proj_in\.", 5.0),),
        )
    )
    lr_scheduler: LRSchedulerConfig = field(
        default_factory=lambda: LRSchedulerConfig(warmup_steps=1, decay_steps=3)
    )
    ema: EMAConfig = field(
        default_factory=lambda: EMAConfig(enabled=True, decay=0.95, warmup="linear_rational")
    )
    parallel: ParallelConfig = field(
        default_factory=lambda: ParallelConfig(
            fsdp=FSDPConfig(
                enabled=True,
                module_names=("blocks",),
                keep_in_fp32_modules=("proj_in", "draft_proj_in", "proj_out"),
                param_dtype="bfloat16",
                cast_forward_inputs=False,
            ),
            activation_checkpoint=ActivationCheckpointConfig(
                enabled=True, module_names=("blocks",)
            ),
        )
    )
    distributed: DistributedConfig = field(default_factory=DistributedConfig)
    logging: LoggingConfig = field(
        default_factory=lambda: LoggingConfig(use_tensorboard=False)
    )
    checkpoint: CheckpointConfig = field(
        default_factory=lambda: CheckpointConfig(interval=2, keep_latest=3)
    )


class _PreemptAtStep(Exception):
    pass


class GPUSyntheticTrainer(BaseTrainer):
    def __init__(
        self,
        config: GPUTrainerConfig,
        *,
        dist_mgr: DistributedManager,
        stop_after_step: int | None = None,
    ) -> None:
        super().__init__(config)
        self._injected_dist_ctx = dist_mgr
        self.stop_after_step = stop_after_step

    def _setup_runtime(self) -> None:
        # Reuse existing process group without destroying it between sub-tests.
        self.dist_mgr = self._injected_dist_ctx
        self.context_parallel = ContextParallel(self.dist_mgr.cp_mesh)
        self.expert_parallel = ExpertParallel(self.dist_mgr.ep_mesh)
        self.checkpoint_manager = CheckpointManager(self.config.checkpoint, self.dist_mgr)
        self.grad_clipper = GradNormClipper(self.config.training.max_grad_norm)
        torch.manual_seed(self.config.training.seed)
        torch.cuda.manual_seed_all(self.config.training.seed)
        self.rng = torch.Generator(device=self.dist_mgr.device)
        self.rng.manual_seed(self.config.training.seed + self.dist_mgr.dp_rank)
        torch.set_float32_matmul_precision(self.config.training.matmul_precision)
        from core.common import TrainLogger
        from core.data import DataManager

        self.logger = TrainLogger(self.config.logging, self.dist_mgr)
        self.model_mgr = ModelManager(
            self.dist_mgr, self.checkpoint_manager, self.logger
        )
        self.data_mgr = DataManager(self.dist_mgr, seed=self.config.training.seed)

    def _build_dataloader(self) -> None:
        self.dataloader = self.data_mgr.build_train(
            SyntheticSeqDataset(count=32),
            self.config.dataloader,
        )
        # 7 samples forces uneven tail padding on 2, 4, or 8 GPUs!
        self.val_dataloader, self.val_batch_valid = self.data_mgr.build_val(
            SyntheticSeqDataset(count=7),
            max_batches=self.config.validation.max_batches,
            num_workers=0,
        )

    def _setup_components(self) -> None:
        self.generator = self.model_mgr.build(
            SyntheticDiT,
            name="gpu_dit",
            meta_init=False,
            seed=self.config.training.seed,
            parallel=self.config.parallel,
        )
        self.optimizer = OptimizerManager(self.config.optimizer).build(self.generator)
        self.lr_scheduler = LRSchedulerManager(self.config.lr_scheduler).build(
            self.optimizer,
            total_steps=self.config.training.steps,
        )
        self.ema = EMA(self.generator, config=self.config.ema)
        self._load_resume()

    def _checkpoint_components(self) -> dict[str, CheckpointComponent]:
        return {
            "generator": CheckpointComponent(
                model=self.generator,
                optimizer=self.optimizer,
                ema=self.ema,
            )
        }

    def _prepare_batch(self, batch):
        return {
            "x": batch["x"].to(self.dist_mgr.device, non_blocking=True),
            "y": batch["y"].to(self.dist_mgr.device, non_blocking=True),
        }

    def _train_one_step(self, batch):
        pred = self.generator(batch["x"])
        mse = F.mse_loss(pred.float(), batch["y"].float())
        l1 = F.l1_loss(pred.float(), batch["y"].float())
        return mse, {"loss/l1": l1.detach()}

    def _validate(self) -> dict[str, float]:
        acc = torch.zeros(2, device=self.dist_mgr.device, dtype=torch.float64)
        for batch, is_valid in zip(self.val_dataloader, self.val_batch_valid, strict=True):
            weight = 1.0 if is_valid else 0.0
            x = batch["x"].to(self.dist_mgr.device)
            y = batch["y"].to(self.dist_mgr.device)
            pred = self.generator(x)
            acc[0] += weight * F.l1_loss(pred.float(), y.float()).double()
            acc[1] += weight
        if self.dist_mgr.world_size > 1:
            dist.all_reduce(acc, op=dist.ReduceOp.SUM)
        return {"val/l1": float((acc[0] / acc[1].clamp_min(1.0)).item())}

    def save_checkpoint(self, *, force: bool = False):
        path = super().save_checkpoint(force=force)
        if self.stop_after_step is not None and self.global_step >= self.stop_after_step:
            raise _PreemptAtStep
        return path

    def train_without_destroy(self):
        self._setup()
        self.dataloader.batch_sampler.set_step(self.num_consumed_batches)
        self._data_iterator = iter(self.dataloader)
        val_interval = self.config.validation.interval
        try:
            while self.global_step < self.config.training.steps:
                metrics = self._train_step()
                self.global_step += 1
                self.logger.log_metrics(metrics, step=self.global_step)
                if self.global_step % val_interval == 0:
                    self.run_validation()
                self.save_checkpoint()
            if self.last_validation_step != self.global_step:
                self.run_validation()
            self.save_checkpoint(force=True)
        finally:
            self.logger.close()
        return self


def verify_multi_gpu_trainer_resume_and_validation(
    dist_mgr: DistributedManager,
    work_dir: Path,
) -> None:
    full_cfg = GPUTrainerConfig(
        logging=LoggingConfig(log_dir=str(work_dir / "full_logs"), use_tensorboard=False),
        checkpoint=CheckpointConfig(directory=str(work_dir / "full_ckpts"), interval=2),
    )
    full_trainer = GPUSyntheticTrainer(full_cfg, dist_mgr=dist_mgr).train_without_destroy()

    part1_cfg = GPUTrainerConfig(
        logging=LoggingConfig(log_dir=str(work_dir / "res_logs"), use_tensorboard=False),
        checkpoint=CheckpointConfig(directory=str(work_dir / "res_ckpts"), interval=2),
    )
    part1 = GPUSyntheticTrainer(part1_cfg, dist_mgr=dist_mgr, stop_after_step=2)
    try:
        part1.train_without_destroy()
    except _PreemptAtStep:
        pass

    part2_cfg = GPUTrainerConfig(
        logging=LoggingConfig(log_dir=str(work_dir / "res_logs"), use_tensorboard=False),
        checkpoint=CheckpointConfig(
            directory=str(work_dir / "res_ckpts"),
            interval=2,
            resume="latest",
        ),
    )
    resumed = GPUSyntheticTrainer(part2_cfg, dist_mgr=dist_mgr).train_without_destroy()

    assert resumed.global_step == full_trainer.global_step == 4
    assert resumed.num_consumed_batches == full_trainer.num_consumed_batches == 8

    for (key, p_full), (_, p_res) in zip(
        full_trainer.generator.named_parameters(),
        resumed.generator.named_parameters(),
        strict=True,
    ):
        max_diff = (p_full.to_local().float() - p_res.to_local().float()).abs().max()
        dist.all_reduce(max_diff, op=dist.ReduceOp.MAX)
        assert float(max_diff.item()) < 1e-5, (
            f"GPU resume mismatch on {key}: max_diff={max_diff.item()}"
        )

    if dist_mgr.is_master:
        val_lines = (work_dir / "full_logs" / "val_metrics.jsonl").read_text(
            encoding="utf-8"
        ).splitlines()
        assert len(val_lines) == 2
        assert json.loads(val_lines[-1])["step"] == 4
    dist_mgr.barrier()


def verify_hybrid_8gpu_meshes_and_hsdp(dist_mgr: DistributedManager) -> None:
    if dist_mgr.world_size < 8 or dist_mgr.world_size % 8 != 0:
        return

    # 3D Hybrid + CP + EP: dp_replicate=2, dp_shard=2, cp=2, ep=2 on 8 GPUs!
    meshes = build_parallel_meshes(
        device_type="cuda",
        world_size=8,
        dp_replicate=2,
        dp_shard=2,
        cp=2,
        ep=2,
    )
    assert meshes.fsdp.ndim == 2 and meshes.fsdp.shape == (2, 4)
    assert meshes.cp is not None and meshes.cp.size() == 2
    assert meshes.ep is not None and meshes.ep.size() == 2
    assert meshes.expert_fsdp is not None and meshes.expert_fsdp.shape == (2, 2)

    torch.manual_seed(2027)
    hsdp_model = SyntheticDiT(in_dim=16, dim=64, depth=2, heads=4).to(dist_mgr.device)
    hsdp_model.cp = ContextParallel(meshes.cp)
    hsdp_model = FSDP(meshes.fsdp, expert_mesh=meshes.expert_fsdp).apply(
        hsdp_model,
        FSDPConfig(
            enabled=True,
            module_names=("blocks",),
            keep_in_fp32_modules=("proj_in", "draft_proj_in", "proj_out"),
            param_dtype="bfloat16",
            cast_forward_inputs=False,
        ),
    )
    x = torch.randn(2, 16, 16, device=dist_mgr.device)
    loss = hsdp_model(x).square().mean()
    loss.backward()
    norm = GradNormClipper(max_norm=1.0).clip(hsdp_model)
    assert norm is not None and torch.isfinite(norm)
    torch.cuda.synchronize(dist_mgr.device)
    dist_mgr.barrier()

    # Also validate 5D mesh (PP=2 x DP_shard=2 x CP=1 x TP=2 x EP=2 on 8 GPUs).
    meshes_5d = build_parallel_meshes(
        device_type="cuda",
        world_size=8,
        dp_replicate=1,
        dp_shard=2,
        cp=1,
        tp=2,
        ep=2,
        pp=2,
    )
    assert meshes_5d.pp is not None and meshes_5d.pp.size() == 2
    assert meshes_5d.fsdp.size() == 2
    assert meshes_5d.tp is not None and meshes_5d.tp.size() == 2
    assert meshes_5d.ep is not None and meshes_5d.ep.size() == 2


def verify_pipeline_parallel_1f1b_and_fsdp2(dist_mgr: DistributedManager) -> None:
    if dist_mgr.world_size < 2 or dist_mgr.world_size % 2 != 0:
        return

    pp_degree = 2
    dp_shard = dist_mgr.world_size // pp_degree
    meshes = build_parallel_meshes(
        device_type="cuda",
        world_size=dist_mgr.world_size,
        dp_replicate=1,
        dp_shard=dp_shard,
        cp=1,
        pp=pp_degree,
    )
    pp = PipelineParallel(
        meshes.pp,
        PPConfig(enabled=True, schedule="1f1b", num_microbatches=4),
    )

    torch.manual_seed(9001)
    ref_layers = nn.ModuleList([nn.Linear(32, 32) for _ in range(4)]).to(dist_mgr.device)
    ref_model = nn.Sequential(*ref_layers)
    start, end = pp.split_layer_range(len(ref_layers), pp.rank)
    stage_layers = nn.ModuleList([nn.Linear(32, 32) for _ in range(end - start)]).to(
        dist_mgr.device
    )
    with torch.no_grad():
        for dst, src in zip(stage_layers, ref_layers[start:end], strict=True):
            dst.weight.copy_(src.weight)
            dst.bias.copy_(src.bias)
    stage_module: nn.Module = nn.Sequential(*stage_layers)
    if dp_shard > 1:
        stage_module = FSDP(meshes.fsdp).apply(
            stage_module,
            FSDPConfig(
                enabled=True,
                param_dtype="float32",
                reduce_dtype="float32",
                cast_forward_inputs=False,
            ),
        )

    torch.manual_seed(9002)
    x = torch.randn(8, 32, device=dist_mgr.device)
    target = torch.randn(8, 32, device=dist_mgr.device)

    ref_loss = F.mse_loss(ref_model(x), target)
    ref_loss.backward()
    ref_norm = torch.sqrt(
        sum(p.grad.detach().float().square().sum() for p in ref_model.parameters())
    )

    stage = pp.build_stage(stage_module, device=dist_mgr.device)
    schedule = pp.build_schedule(stage, loss_fn=F.mse_loss)
    losses: list[torch.Tensor] = []
    if pp.is_first_stage:
        schedule.step(x)
    elif pp.is_last_stage:
        schedule.step(target=target, losses=losses)
    else:
        schedule.step()

    stage_loss = (
        torch.stack(losses).mean().detach()
        if pp.is_last_stage
        else torch.zeros((), device=dist_mgr.device, dtype=torch.float32)
    )
    pp.broadcast_from_last_stage(stage_loss)
    assert torch.allclose(stage_loss, ref_loss.detach(), atol=1e-4)

    clipper = GradNormClipper(max_norm=1.0, pp_mesh=meshes.pp)
    measured_norm = clipper.clip(stage_module)
    assert measured_norm is not None
    assert torch.allclose(measured_norm, ref_norm, atol=1e-3)


def verify_tensor_parallel_and_fsdp2_2d_parity(dist_mgr: DistributedManager) -> None:
    if dist_mgr.world_size < 2 or dist_mgr.world_size % 2 != 0:
        return

    tp_degree = 2
    dp_shard = dist_mgr.world_size // tp_degree
    meshes = build_parallel_meshes(
        device_type="cuda",
        world_size=dist_mgr.world_size,
        dp_replicate=1,
        dp_shard=dp_shard,
        cp=1,
        tp=tp_degree,
    )
    tp = TensorParallel(meshes.tp)

    class ToyTPBlock(nn.Module):
        def __init__(self, dim: int = 32, hidden: int = 64) -> None:
            super().__init__()
            self.w1 = nn.Linear(dim, hidden, bias=False)
            self.w2 = nn.Linear(hidden, dim, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.w2(F.silu(self.w1(x)))

    torch.manual_seed(9101)
    ref_model = ToyTPBlock().to(dist_mgr.device)
    tp_model: nn.Module = ToyTPBlock().to(dist_mgr.device)
    tp_model.load_state_dict(ref_model.state_dict())

    # 2D Parallelism order: TP first, then FSDP2 on the orthogonal fsdp mesh.
    tp.apply_linear_pair(tp_model, colwise_names=("w1",), rowwise_names=("w2",))
    if dp_shard > 1:
        tp_model = FSDP(meshes.fsdp).apply(
            tp_model,
            FSDPConfig(
                enabled=True,
                param_dtype="float32",
                reduce_dtype="float32",
                cast_forward_inputs=False,
            ),
        )

    torch.manual_seed(9102)
    x = torch.randn(4, 8, 32, device=dist_mgr.device)
    target = torch.randn(4, 8, 32, device=dist_mgr.device)

    ref_loss = F.mse_loss(ref_model(x), target)
    ref_loss.backward()
    ref_norm = torch.sqrt(
        sum(p.grad.detach().float().square().sum() for p in ref_model.parameters())
    )

    tp_loss = F.mse_loss(tp_model(x), target)
    tp_loss.backward()
    assert torch.allclose(tp_loss.detach(), ref_loss.detach(), atol=1e-4)

    for (name, ref_p), (_, tp_p) in zip(
        ref_model.named_parameters(), tp_model.named_parameters(), strict=True
    ):
        tp_grad = tp_p.grad.full_tensor() if isinstance(tp_p.grad, DTensor) else tp_p.grad
        assert torch.allclose(tp_grad, ref_p.grad, atol=1e-4), f"2D TP+FSDP grad mismatch: {name}"

    measured = GradNormClipper(max_norm=1.0).clip(tp_model)
    assert measured is not None
    assert torch.allclose(measured, ref_norm, atol=1e-3)


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("tests.test_gpu_distributed requires CUDA GPUs")

    dist_mgr = DistributedManager.init(DistributedConfig())
    work_dir = _shared_temp_dir(dist_mgr)
    try:
        if dist_mgr.is_master:
            print(
                f"[1/7] Verifying FSDP2 + LoRA + Streaming Load + disable_lora_adapter "
                f"on {dist_mgr.world_size} GPU(s)...",
                flush=True,
            )
        verify_fsdp2_lora_streaming_and_disable_adapter(dist_mgr, work_dir)
        dist_mgr.barrier()

        if dist_mgr.is_master:
            print(
                "[2/7] Verifying Ulysses ContextParallel + FSDP2 gradient parity...",
                flush=True,
            )
        verify_context_parallel_gradient_parity(dist_mgr)
        dist_mgr.barrier()

        if dist_mgr.is_master:
            print(
                "[3/7] Verifying MoE ExpertParallel + Multi-Mesh GradNormClipper + DCP...",
                flush=True,
            )
        verify_moe_ep_multi_mesh_clip_and_dcp(dist_mgr, work_dir)
        dist_mgr.barrier()

        if dist_mgr.is_master:
            print(
                "[4/7] Verifying Multi-GPU BaseTrainer FSDP2 Validation + DCP Preempt/Resume...",
                flush=True,
            )
        verify_multi_gpu_trainer_resume_and_validation(dist_mgr, work_dir)
        dist_mgr.barrier()

        if dist_mgr.is_master:
            print(
                "[5/7] Verifying 8-GPU 3D/5D Hybrid Sharding (HSDP + CP + TP + EP + PP)...",
                flush=True,
            )
        verify_hybrid_8gpu_meshes_and_hsdp(dist_mgr)
        dist_mgr.barrier()

        if dist_mgr.is_master:
            print(
                "[6/7] Verifying PipelineParallel (1F1B) + FSDP2 + Cross-PP GradNormClipper...",
                flush=True,
            )
        verify_pipeline_parallel_1f1b_and_fsdp2(dist_mgr)
        dist_mgr.barrier()

        if dist_mgr.is_master:
            print(
                "[7/7] Verifying 2D TensorParallel + FSDP2 gradient & GradNormClipper parity...",
                flush=True,
            )
        verify_tensor_parallel_and_fsdp2_2d_parity(dist_mgr)
        dist_mgr.barrier()

        if dist_mgr.is_master:
            print("ALL MULTI-GPU DISTRIBUTED TESTS PASSED!", flush=True)
    finally:
        dist_mgr.barrier()
        if dist_mgr.is_master:
            shutil.rmtree(work_dir, ignore_errors=True)
        dist_mgr.destroy()


if __name__ == "__main__":
    main()

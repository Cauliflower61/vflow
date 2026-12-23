from __future__ import annotations

import json
import os
import socket
from dataclasses import dataclass, field
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from safetensors.torch import save_file
from torch import nn
from torch.distributed.tensor import DTensor, Shard
from torch.utils.data import Dataset

from core.common import (
    EMA,
    ActivationCheckpointer,
    CheckpointComponent,
    CheckpointManager,
    LoRAManager,
    LRSchedulerManager,
    OptimizerManager,
    disable_lora_adapter,
)
from core.config import (
    ActivationCheckpointConfig,
    CheckpointConfig,
    DataLoaderConfig,
    DistributedConfig,
    EMAConfig,
    FSDPConfig,
    GRPOConfig,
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
    DistributedManager,
    ExpertParallel,
    GradNormClipper,
    PipelineParallel,
    TensorParallel,
    build_parallel_meshes,
)
from core.trainer import BaseTrainer, GRPOTrainer


class TinyBlock(nn.Module):
    def __init__(self, dim: int = 16) -> None:
        super().__init__()
        self.norm = nn.RMSNorm(dim)
        self.q = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        return x + self.q(h) + self.v(h)


class TinyModel(nn.Module):
    def __init__(self, dim: int = 16, depth: int = 2) -> None:
        super().__init__()
        self.blocks = nn.ModuleList([TinyBlock(dim) for _ in range(depth)])
        self.draft_head = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, 1)

    def reset_parameters(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.RMSNorm):
                nn.init.ones_(module.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x + self.draft_head(x)
        for block in self.blocks:
            h = block(h)
        return self.out_proj(h)


class RegressionDataset(Dataset):
    def __init__(self, count: int = 13, dim: int = 16) -> None:
        gen = torch.Generator().manual_seed(123)
        self.inputs = torch.randn(count, 4, dim, generator=gen)
        self.targets = self.inputs.sum(dim=-1, keepdim=True) * 0.25

    def __len__(self) -> int:
        return self.inputs.shape[0]

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        return {"x": self.inputs[index], "y": self.targets[index]}


def test_distributed_config_ep_validation() -> None:
    cfg = DistributedConfig(pp=2, dp_replicate=2, dp_shard=2, cp=2, tp=2, ep=2)
    assert cfg.resolve_dp_shard(world_size=32) == 2

    cfg_no_pp = DistributedConfig(dp_replicate=2, dp_shard=4, cp=2, ep=4)
    assert cfg_no_pp.resolve_dp_shard(world_size=16) == 4

    bad_ep = DistributedConfig(dp_replicate=2, dp_shard=4, cp=1, ep=3)
    with pytest.raises(ValueError, match="must divide dp_shard \\* cp"):
        bad_ep.resolve_dp_shard(world_size=8)

    with pytest.raises(ValueError, match="stages_per_rank == 1"):
        PPConfig(enabled=True, schedule="1f1b", stages_per_rank=2)
    with pytest.raises(ValueError, match="stages_per_rank == 2"):
        PPConfig(enabled=True, schedule="dualpipe_v", stages_per_rank=1)

    pp_helper = PipelineParallel(mesh=None)
    assert [pp_helper.split_layer_range(10, i, num_stages=3) for i in range(3)] == [
        (0, 4),
        (4, 7),
        (7, 10),
    ]


def test_batched_streaming_load_weights_and_dcp_extract(tmp_path: Path) -> None:
    dist_mgr = DistributedManager.init(DistributedConfig())
    ckpt_dir = tmp_path / "ckpts"
    manager = CheckpointManager(
        CheckpointConfig(directory=str(ckpt_dir), load_batch_size=2),
        dist_mgr,
    )

    source = TinyModel(dim=8, depth=2)
    raw_state = source.state_dict()
    keys = list(raw_state.keys())
    mid = len(keys) // 2
    shards_dir = tmp_path / "sharded_safetensors"
    shards_dir.mkdir()
    save_file({k: raw_state[k] for k in keys[:mid]}, str(shards_dir / "part-01.safetensors"))
    save_file({k: raw_state[k] for k in keys[mid:]}, str(shards_dir / "part-02.safetensors"))
    index = {
        "weight_map": {
            **{k: "part-01.safetensors" for k in keys[:mid]},
            **{k: "part-02.safetensors" for k in keys[mid:]},
        }
    }
    (shards_dir / "model.safetensors.index.json").write_text(json.dumps(index), encoding="utf-8")

    target = TinyModel(dim=8, depth=2)
    for param in target.parameters():
        nn.init.zeros_(param)
    manager.load_weights(target, shards_dir, strict=True, batch_size=2)
    for key, val in raw_state.items():
        assert torch.allclose(target.state_dict()[key], val)

    # Strict mode rejects unexpected keys.
    extra_file = tmp_path / "extra.safetensors"
    save_file({**raw_state, "unexpected.weight": torch.ones(2, 2)}, str(extra_file))
    with pytest.raises(ValueError, match="unexpected 1 keys"):
        manager.load_weights(target, extra_file, strict=True)

    # Save DCP checkpoint with distinct EMA weights, then extract model vs EMA directly.
    ema = EMA(target, decay=0.5)
    with torch.no_grad():
        for param in target.parameters():
            param.add_(3.0)
    ema.step(target, step=1)
    optimizer = torch.optim.AdamW(target.parameters(), lr=1e-3)
    saved_step = manager.save_checkpoint(
        step=10,
        components={"generator": CheckpointComponent(model=target, optimizer=optimizer, ema=ema)},
        training_state={"global_step": 10},
    )
    assert manager.is_dcp_checkpoint(saved_step)

    loaded_raw = TinyModel(dim=8, depth=2)
    manager.load_dcp_weights(loaded_raw, saved_step, use_ema=False)
    for key, val in target.state_dict().items():
        assert torch.allclose(loaded_raw.state_dict()[key], val)

    loaded_ema = TinyModel(dim=8, depth=2)
    manager.load_dcp_weights(loaded_ema, "latest", use_ema=True)
    ema_sd = ema.state_dict()
    for key, val in ema_sd.items():
        assert torch.allclose(loaded_ema.state_dict()[key], val)


def test_lora_extra_trainable_and_zero_copy_disable_adapter(tmp_path: Path) -> None:
    dist_mgr = DistributedManager.init(DistributedConfig())
    manager = CheckpointManager(CheckpointConfig(directory=str(tmp_path / "ckpt")), dist_mgr)

    base = TinyModel(dim=8, depth=2)
    base_path = tmp_path / "base.safetensors"
    manager.save_weights(base, base_path)

    lora_cfg = LoRAConfig(
        enabled=True,
        rank=4,
        alpha=8.0,
        target_modules=("q", "v"),
        extra_trainable_modules=("draft_head",),
    )
    lora_mgr = LoRAManager(lora_cfg)

    with torch.device("meta"):
        model = TinyModel(dim=8, depth=2)
        model = lora_mgr.apply(model)
    model = ActivationCheckpointer(
        ActivationCheckpointConfig(enabled=True, module_names=("blocks",))
    ).apply(model)
    model.to_empty(device=torch.device("cpu"))
    lora_mgr.reset_parameters(model)
    manager.load_weights(
        model,
        base_path,
        strict=False,
        key_mapping=lora_mgr.base_key_mapping(model),
    )

    trainable_names = {n for n, p in model.named_parameters() if p.requires_grad}
    assert any("draft_head.weight" in n for n in trainable_names)
    assert not any("out_proj.weight" in n for n in trainable_names)

    x = torch.randn(2, 3, 8)
    base_out = base(x)
    # Initial LoRA B is zero, so output matches base.
    assert torch.allclose(model(x), base_out, atol=1e-6)

    # Perturb LoRA B weights so policy diverges from reference base.
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "lora_B" in name:
                param.fill_(0.5)

    policy_out = model(x)
    assert not torch.allclose(policy_out, base_out)

    # Zero-copy Reference Policy evaluation via disable_lora_adapter.
    with disable_lora_adapter(model):
        ref_out = model(x)
        assert torch.allclose(ref_out, base_out, atol=1e-6)

    # Adapter re-enabled cleanly after context exit.
    assert torch.allclose(model(x), policy_out, atol=1e-6)


def test_optimizer_builder_and_ema_warmup_offload() -> None:
    model = TinyModel(dim=8, depth=1)
    opt_cfg = OptimizerConfig(
        lr=1e-3,
        weight_decay=0.05,
        no_decay_norm_and_bias=True,
        lr_scales=((r"^draft_head\.", 10.0),),
    )
    optimizer = OptimizerManager(opt_cfg).build(model)
    assert optimizer.param_groups[0]["lr"] == pytest.approx(1e-3)
    scaled_lrs = {round(group["lr"], 6) for group in optimizer.param_groups}
    assert scaled_lrs == {0.001, 0.01}
    wds = {group["weight_decay"] for group in optimizer.param_groups}
    assert wds == {0.0, 0.05}

    ema_cfg = EMAConfig(
        enabled=True,
        decay=0.99,
        warmup="power",
        power_gamma=7.0,
        cpu_offload=True,
    )
    ema = EMA(model, config=ema_cfg)
    assert next(iter(ema.ema_params.values())).device.type == "cpu"
    d1 = ema.step(model, step=1)
    assert d1 == pytest.approx(0.0)
    d4 = ema.step(model, step=4)
    assert 0.0 < d4 <= 0.99

    before = model.out_proj.weight.detach().clone()
    with torch.no_grad():
        model.out_proj.weight.add_(5.0)
    mutated = model.out_proj.weight.detach().clone()
    with ema.average_parameters(model):
        assert torch.allclose(model.out_proj.weight, before, atol=1e-5)
    assert torch.allclose(model.out_proj.weight, mutated, atol=1e-6)


@dataclass(kw_only=True, slots=True)
class DummyTrainConfig:
    training: TrainingConfig = field(
        default_factory=lambda: TrainingConfig(
            seed=7,
            steps=4,
            grad_accum_steps=2,
            autocast_dtype=None,
            max_grad_norm=1.0,
        )
    )
    validation: ValidationConfig = field(
        default_factory=lambda: ValidationConfig(enabled=True, interval=2, max_batches=3)
    )
    dataloader: DataLoaderConfig = field(
        default_factory=lambda: DataLoaderConfig(batch_size=2, num_workers=0, shuffle=True)
    )
    optimizer: OptimizerConfig = field(
        default_factory=lambda: OptimizerConfig(lr=5e-3, no_decay_norm_and_bias=True)
    )
    lr_scheduler: LRSchedulerConfig = field(
        default_factory=lambda: LRSchedulerConfig(warmup_steps=1, decay_steps=2)
    )
    ema: EMAConfig = field(
        default_factory=lambda: EMAConfig(enabled=True, decay=0.9, warmup="linear_rational")
    )
    parallel: ParallelConfig = field(
        default_factory=lambda: ParallelConfig(
            fsdp=FSDPConfig(enabled=False),
            activation_checkpoint=ActivationCheckpointConfig(enabled=False),
        )
    )
    distributed: DistributedConfig = field(default_factory=DistributedConfig)
    logging: LoggingConfig = field(
        default_factory=lambda: LoggingConfig(use_tensorboard=False)
    )
    checkpoint: CheckpointConfig = field(
        default_factory=lambda: CheckpointConfig(interval=2, keep_latest=2)
    )


class DummyCodecTrainer(BaseTrainer):
    def __init__(self, config: DummyTrainConfig, *, stop_after_step: int | None = None) -> None:
        super().__init__(config)
        self.stop_after_step = stop_after_step

    def save_checkpoint(self, *, force: bool = False):
        path = super().save_checkpoint(force=force)
        if self.stop_after_step is not None and self.global_step >= self.stop_after_step:
            raise _SimulatedPreemption
        return path

    def _build_dataloader(self) -> None:
        self.dataloader = self.data_mgr.build_train(
            RegressionDataset(count=12, dim=8),
            self.config.dataloader,
        )
        self.val_dataloader, self.val_batch_valid = self.data_mgr.build_val(
            RegressionDataset(count=5, dim=8),
            max_batches=self.config.validation.max_batches,
            num_workers=0,
        )

    def _setup_components(self) -> None:
        self.generator = self.model_mgr.build(
            lambda: TinyModel(dim=8, depth=2),
            name="tiny_codec",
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

    def _train_one_step(self, batch):
        pred = self.generator(batch["x"])
        mse = nn.functional.mse_loss(pred, batch["y"])
        l1 = nn.functional.l1_loss(pred, batch["y"])
        return mse, {"l1": l1.detach()}

    def _validate(self) -> dict[str, float]:
        total = 0.0
        count = 0.0
        for batch, is_valid in zip(self.val_dataloader, self.val_batch_valid, strict=True):
            weight = 1.0 if is_valid else 0.0
            pred = self.generator(batch["x"][0])
            total += weight * float(nn.functional.l1_loss(pred, batch["y"][0]).item())
            count += weight
        return {"val/l1": total / max(count, 1.0)}


class _SimulatedPreemption(Exception):
    pass


def test_base_trainer_validation_and_exact_resume_parity(tmp_path: Path) -> None:
    # Run uninterrupted for 4 steps.
    full_cfg = DummyTrainConfig(
        logging=LoggingConfig(log_dir=str(tmp_path / "full_logs"), use_tensorboard=False),
        checkpoint=CheckpointConfig(
            directory=str(tmp_path / "full_ckpts"),
            interval=2,
            keep_latest=3,
        ),
    )
    full_trainer = DummyCodecTrainer(full_cfg).train()
    val_jsonl = tmp_path / "full_logs" / "val_metrics.jsonl"
    records = [json.loads(line) for line in val_jsonl.read_text(encoding="utf-8").splitlines()]
    assert [r["step"] for r in records] == [2, 4]

    # Run 4-step job, preempt right after step-2 checkpoint, and resume to step 4.
    part1_cfg = DummyTrainConfig(
        logging=LoggingConfig(log_dir=str(tmp_path / "res_logs"), use_tensorboard=False),
        checkpoint=CheckpointConfig(
            directory=str(tmp_path / "res_ckpts"),
            interval=2,
            keep_latest=3,
        ),
    )
    preempted = DummyCodecTrainer(part1_cfg, stop_after_step=2)
    with pytest.raises(_SimulatedPreemption):
        preempted.train()
    preempted.logger.close()

    part2_cfg = DummyTrainConfig(
        logging=LoggingConfig(log_dir=str(tmp_path / "res_logs"), use_tensorboard=False),
        checkpoint=CheckpointConfig(
            directory=str(tmp_path / "res_ckpts"),
            interval=2,
            keep_latest=3,
            resume="latest",
        ),
    )
    resumed_trainer = DummyCodecTrainer(part2_cfg).train()

    assert resumed_trainer.global_step == full_trainer.global_step == 4
    assert resumed_trainer.num_consumed_batches == full_trainer.num_consumed_batches == 8
    for (name, p_full), (_, p_res) in zip(
        full_trainer.generator.named_parameters(),
        resumed_trainer.generator.named_parameters(),
        strict=True,
    ):
        assert torch.allclose(p_full, p_res, atol=1e-6), f"mismatch on {name}"

    # Verify elastic world_size RNG fallback logs warning instead of crashing.
    ckpt_state_file = tmp_path / "res_ckpts" / "step_0000004" / "training_state.pt"
    saved_state = torch.load(ckpt_state_file, map_location="cpu", weights_only=True)
    saved_state["rng_states"] = [saved_state["rng_states"][0]] * 4
    torch.save(saved_state, ckpt_state_file)
    elastic_cfg = DummyTrainConfig(
        training=TrainingConfig(
            seed=7,
            steps=5,
            grad_accum_steps=2,
            autocast_dtype=None,
            max_grad_norm=1.0,
        ),
        logging=LoggingConfig(log_dir=str(tmp_path / "elastic_logs"), use_tensorboard=False),
        checkpoint=CheckpointConfig(
            directory=str(tmp_path / "res_ckpts"),
            interval=5,
            resume=str(tmp_path / "res_ckpts" / "step_0000004"),
        ),
    )
    elastic_trainer = DummyCodecTrainer(elastic_cfg).train()
    assert elastic_trainer.global_step == 5


def _multi_mesh_ep_worker(rank: int, world_size: int, port: int) -> None:
    torch.set_num_threads(1)
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    try:
        meshes = build_parallel_meshes(
            device_type="cpu",
            world_size=world_size,
            dp_replicate=1,
            dp_shard=world_size,
            cp=1,
            ep=2,
        )
        assert meshes.ep is not None and meshes.ep.size() == 2
        assert meshes.expert_fsdp is not None and meshes.expert_fsdp.size() == 2

        # Dense parameter sharded across full 4-rank fsdp mesh; Expert parameter sharded on ep=2.
        torch.manual_seed(42)
        global_dense = torch.randn(8, 4)
        global_expert = torch.randn(4, 6)

        dense_param = nn.Parameter(
            DTensor.from_local(
                global_dense.chunk(world_size, dim=0)[rank].clone(),
                device_mesh=meshes.fsdp,
                placements=[Shard(0)],
            )
        )
        ep_helper = ExpertParallel(meshes.ep)
        expert_param = ep_helper.shard_expert_parameter(global_expert.clone(), expert_dim=0)

        # Populate matching sharded gradients and verify GradNormClipper matches global L2 norm!
        dense_grad_global = torch.full_like(global_dense, 0.5)
        expert_grad_global = torch.full_like(global_expert, 1.0)
        ep_local_rank = meshes.ep.get_local_rank()

        dense_param.grad = DTensor.from_local(
            dense_grad_global.chunk(world_size, dim=0)[rank].clone(),
            device_mesh=meshes.fsdp,
            placements=[Shard(0)],
        )
        expert_param.grad = DTensor.from_local(
            expert_grad_global.chunk(2, dim=0)[ep_local_rank].clone(),
            device_mesh=meshes.ep,
            placements=[Shard(0)],
        )

        expected_norm = (
            dense_grad_global.square().sum() + expert_grad_global.square().sum()
        ).sqrt()
        clipper = GradNormClipper(max_norm=1.0)
        measured = clipper.clip([dense_param, expert_param])
        assert measured is not None
        assert torch.allclose(measured, expected_norm, atol=1e-5)

        # Clipped combined norm must now be <= 1.0.
        measured_after = clipper.clip([dense_param, expert_param], max_norm=100.0)
        assert measured_after is not None
        assert torch.allclose(measured_after, torch.tensor(1.0), atol=1e-4)
    finally:
        dist.destroy_process_group()


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def test_multi_mesh_ep_and_grad_clipper() -> None:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    port = _find_free_port()
    mp.spawn(_multi_mesh_ep_worker, args=(4, port), nprocs=4, join=True)


def _pipeline_1f1b_worker(rank: int, world_size: int, port: int) -> None:
    torch.set_num_threads(1)
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    try:
        meshes = build_parallel_meshes(
            device_type="cpu",
            world_size=world_size,
            dp_replicate=1,
            dp_shard=1,
            cp=1,
            pp=world_size,
        )
        assert meshes.pp is not None and meshes.pp.size() == world_size
        pp_cfg = PPConfig(enabled=True, schedule="1f1b", num_microbatches=2)
        pp = PipelineParallel(meshes.pp, pp_cfg)
        assert pp.stage_indices(stages_per_rank=2, style="loop") == (rank, rank + world_size)
        assert pp.stage_indices(stages_per_rank=2, style="v") == (
            rank,
            2 * world_size - 1 - rank,
        )

        # Build identical 4-layer reference model and split across 2 PP stages.
        torch.manual_seed(123)
        ref_layers = nn.ModuleList([nn.Linear(8, 8) for _ in range(4)])
        ref_model = nn.Sequential(*ref_layers)
        start, end = pp.split_layer_range(len(ref_layers), pp.rank)
        stage_module = nn.Sequential(*[ref_layers[i] for i in range(start, end)])
        # Clone weights so stage_module is decoupled from ref_model.
        stage_module = nn.Sequential(*[nn.Linear(8, 8) for _ in range(end - start)])
        with torch.no_grad():
            for dst, src in zip(stage_module, ref_layers[start:end], strict=True):
                dst.weight.copy_(src.weight)
                dst.bias.copy_(src.bias)

        torch.manual_seed(456)
        x = torch.randn(4, 8)
        target = torch.randn(4, 8)

        # Reference full forward/backward.
        ref_loss = nn.functional.mse_loss(ref_model(x), target)
        ref_loss.backward()
        ref_norm = torch.sqrt(
            sum(p.grad.detach().float().square().sum() for p in ref_model.parameters())
        )

        stage = pp.build_stage(stage_module, device=torch.device("cpu"))
        schedule = pp.build_schedule(stage, loss_fn=nn.functional.mse_loss)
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
            else torch.zeros((), dtype=torch.float32)
        )
        pp.broadcast_from_last_stage(stage_loss)
        assert torch.allclose(stage_loss, ref_loss.detach(), atol=1e-5)

        # Check local stage gradients match reference and GradNormClipper matches global L2 norm.
        for dst, src in zip(stage_module, ref_layers[start:end], strict=True):
            assert torch.allclose(dst.weight.grad, src.weight.grad, atol=1e-5)
            assert torch.allclose(dst.bias.grad, src.bias.grad, atol=1e-5)

        clipper = GradNormClipper(max_norm=1.0, pp_mesh=meshes.pp)
        measured_norm = clipper.clip(stage_module)
        assert measured_norm is not None
        assert torch.allclose(measured_norm, ref_norm, atol=1e-5)
    finally:
        dist.destroy_process_group()


def test_pipeline_parallel_1f1b_and_grad_clipper() -> None:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    port = _find_free_port()
    mp.spawn(_pipeline_1f1b_worker, args=(2, port), nprocs=2, join=True)


class _TinyTPMLP(nn.Module):
    def __init__(self, dim: int = 16, hidden: int = 32) -> None:
        super().__init__()
        self.w1 = nn.Linear(dim, hidden, bias=False)
        self.w2 = nn.Linear(hidden, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(nn.functional.silu(self.w1(x)))


def _tensor_parallel_worker(rank: int, world_size: int, port: int) -> None:
    torch.set_num_threads(1)
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    try:
        meshes = build_parallel_meshes(
            device_type="cpu",
            world_size=world_size,
            dp_replicate=1,
            dp_shard=1,
            cp=1,
            tp=world_size,
        )
        assert meshes.tp is not None and meshes.tp.size() == world_size
        tp = TensorParallel(meshes.tp)

        torch.manual_seed(321)
        ref_model = _TinyTPMLP(dim=16, hidden=32)
        tp_model = _TinyTPMLP(dim=16, hidden=32)
        tp_model.load_state_dict(ref_model.state_dict())
        tp.apply_linear_pair(tp_model, colwise_names=("w1",), rowwise_names=("w2",))

        torch.manual_seed(654)
        x = torch.randn(2, 4, 16)
        target = torch.randn(2, 4, 16)

        ref_loss = nn.functional.mse_loss(ref_model(x), target)
        ref_loss.backward()
        ref_norm = torch.sqrt(
            sum(p.grad.detach().float().square().sum() for p in ref_model.parameters())
        )

        tp_loss = nn.functional.mse_loss(tp_model(x), target)
        tp_loss.backward()
        assert torch.allclose(tp_loss.detach(), ref_loss.detach(), atol=1e-5)

        for (name, ref_p), (_, tp_p) in zip(
            ref_model.named_parameters(), tp_model.named_parameters(), strict=True
        ):
            tp_grad = tp_p.grad.full_tensor() if isinstance(tp_p.grad, DTensor) else tp_p.grad
            assert torch.allclose(tp_grad, ref_p.grad, atol=1e-5), f"TP grad mismatch on {name}"

        measured = GradNormClipper(max_norm=1.0).clip(tp_model)
        assert measured is not None
        assert torch.allclose(measured, ref_norm, atol=1e-5)
    finally:
        dist.destroy_process_group()


def test_tensor_parallel_linear_pair_and_grad_clipper() -> None:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    port = _find_free_port()
    mp.spawn(_tensor_parallel_worker, args=(2, port), nprocs=2, join=True)


@dataclass(kw_only=True, slots=True)
class DummyGRPOTrainConfig(DummyTrainConfig):
    grpo: GRPOConfig = field(
        default_factory=lambda: GRPOConfig(
            group_size=4,
            ppo_epochs=2,
            clip_eps=0.2,
            kl_coef=0.05,
            use_lora_reference=True,
        )
    )
    lora: LoRAConfig = field(
        default_factory=lambda: LoRAConfig(
            enabled=True,
            rank=4,
            alpha=8.0,
            target_modules=("q", "v"),
        )
    )


class DummyGRPOTrainer(GRPOTrainer):
    def _build_dataloader(self) -> None:
        self.dataloader = self.data_mgr.build_train(
            RegressionDataset(count=8, dim=8),
            self.config.dataloader,
        )

    def _setup_components(self) -> None:
        self.generator = self.model_mgr.build(
            lambda: TinyModel(dim=8, depth=1),
            name="grpo_policy",
            meta_init=False,
            seed=self.config.training.seed,
            lora=self.config.lora,
            parallel=self.config.parallel,
        )
        self.optimizer = OptimizerManager(self.config.optimizer).build(self.generator)
        self.lr_scheduler = LRSchedulerManager(self.config.lr_scheduler).build(
            self.optimizer,
            total_steps=self.config.training.steps * self.config.grpo.ppo_epochs,
        )

    def _checkpoint_components(self) -> dict[str, CheckpointComponent]:
        return {
            "generator": CheckpointComponent(
                model=self.generator,
                optimizer=self.optimizer,
                trainable_only=True,
            )
        }

    def _rollout_group(self, batch):
        x = batch["x"]
        y = batch["y"]
        group_size = self.config.grpo.group_size
        trajectories = []
        rewards = []
        base_pred = self.generator(x)
        for idx in range(group_size):
            action = base_pred + (idx - 1.5) * 0.1
            old_lp = -((action - base_pred) ** 2).mean(dim=(1, 2))
            reward = -nn.functional.mse_loss(action, y)
            trajectories.append({"x": x, "action": action.detach(), "old_lp": old_lp.detach()})
            rewards.append(reward)
        return trajectories, torch.stack(rewards), {"rl/dummy_metric": 1.0}

    def _compute_policy_loss(self, trajectory, advantage):
        pred = self.generator(trajectory["x"])
        log_probs = -((trajectory["action"] - pred) ** 2).mean(dim=(1, 2))
        with self.reference_policy_context(), torch.no_grad():
            ref_pred = self.generator(trajectory["x"])
        kl = 0.5 * ((pred - ref_pred.detach()) ** 2).mean()
        return self.compute_grpo_loss(
            log_probs,
            trajectory["old_lp"],
            advantage,
            kl=kl,
        )


def test_grpo_trainer_zero_copy_lora_kl_and_multi_epoch(tmp_path: Path) -> None:
    adv = GRPOTrainer.compute_group_advantages(torch.tensor([1.0, 2.0, 3.0, 4.0]))
    assert torch.allclose(adv.mean(), torch.tensor(0.0), atol=1e-5)
    assert adv[0] < adv[-1]

    cfg = DummyGRPOTrainConfig(
        training=TrainingConfig(
            seed=11,
            steps=2,
            grad_accum_steps=1,
            autocast_dtype=None,
            max_grad_norm=1.0,
        ),
        validation=ValidationConfig(enabled=False),
        logging=LoggingConfig(log_dir=str(tmp_path / "grpo_logs"), use_tensorboard=False),
        checkpoint=CheckpointConfig(directory=str(tmp_path / "grpo_ckpts"), interval=2),
    )
    trainer = DummyGRPOTrainer(cfg).train()
    assert trainer.global_step == 2
    assert trainer.num_consumed_batches == 2


def test_downstream_configs_and_trainers_cli_compatibility() -> None:
    import tyro

    from example.lingbot_video.config import LingBotGRPOConfig, LingBotSFTConfig
    from example.minimax_h3.config import H3SFTConfig
    from example.wan.config import WanGRPOConfig, WanSFTConfig

    wan_sft = tyro.cli(WanSFTConfig, args=["--training.steps", "10", "--distributed.dp-shard", "8"])
    assert wan_sft.training.steps == 10
    assert wan_sft.distributed.ep == 1
    assert wan_sft.dataset.num_frames == 81
    assert wan_sft.parallel.fsdp.keep_in_fp32_modules == ("time_embedding", "time_projection")

    wan_grpo = tyro.cli(WanGRPOConfig, args=["--grpo.group-size", "4"])
    assert wan_grpo.grpo.group_size == 4 and wan_grpo.lora.enabled

    h3_sft = tyro.cli(H3SFTConfig, args=[])
    assert h3_sft.training.autocast_dtype is None
    assert h3_sft.generator.checkpoint_path == ""
    assert h3_sft.encoder.text_fsdp_shard_size == 0
    assert h3_sft.prompt_dropout_prob == 0.1
    assert h3_sft.parallel.fsdp.keep_in_fp32_modules == (
        "proj_in",
        "audio_proj_in",
        "time_embedder",
        "proj_out",
        "audio_proj_out",
    )

    lb_sft = tyro.cli(LingBotSFTConfig, args=["--distributed.ep", "8"])
    assert lb_sft.distributed.ep == 8
    assert len(lb_sft.parallel.fsdp.expert_module_names) == 48
    lb_grpo = tyro.cli(LingBotGRPOConfig, args=["--grpo.group-size", "4"])
    assert lb_grpo.grpo.group_size == 4 and lb_grpo.lora.enabled


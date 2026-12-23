# vflow

**A Minimal, Pure-PyTorch 5D/6D Distributed Training Framework for Large Video & Multimodal Generation Models (Dense DiT, MoE, Distillation & RL).**

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.6+](https://img.shields.io/badge/PyTorch-2.6+-ee4c2c.svg)](https://pytorch.org/)
[![Code style: ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)

`vflow` is designed for researchers and infra engineers who want **full visibility into model architecture and distributed collectives** without heavy wrapper layers (no Accelerate, DeepSpeed, FSDP1, or `diffusers` black-box pipelines). It combines **PyTorch 2.x native `DeviceMesh` + `FSDP2` + `DTensor` + `DCP` + `pipelining` + `tensor.parallel`** with a clean, class-first object composition design.

---

## Core Design Philosophy

1. **Composition over Inheritance**: Thin training engines (`BaseTrainer` and single-level paradigm subclasses) compose focused, independent modules instead of deep inheritance trees, callbacks, or registries.
2. **Pure PyTorch Native Parallelism**: Built directly on PyTorch 2.x `DeviceMesh`, `FSDP2`, `DTensor`, `DCP`, `pipelining`, and `tensor.parallel`—supporting 5D/6D parallelism (PP, HSDP, CP, TP, EP) without third-party wrappers.
3. **White-Box Models (Zero `diffusers`)**: `core/` stays 100% model-agnostic; models are plain `torch.nn.Module`s initialized from typed dataclasses, cleanly decoupled from weight I/O and distributed sharding.
4. **End-to-End Post-Training**: Covers the full post-training spectrum across supervised fine-tuning (SFT), distillation, and reinforcement learning (RL).

---

## Repository Structure

```text
vflow/
├── core/               # Model-agnostic distributed training framework
│   ├── distributed/    # 5D/6D parallelism (FSDP2, PP, TP, CP, EP) and gradient clipping
│   ├── common/         # Model assembly, checkpointing, EMA, LoRA, optimization, and logging
│   ├── data/           # Resumable distributed samplers and dataloader builders
│   ├── rl/             # Reusable RL primitives (advantage normalization, SDE math, rollouts)
│   └── trainer/        # Training engines (Base, SFT, DMD, GRPO, NFT)
├── example/            # End-to-end model implementations, training recipes, and inference
│   ├── wan/            # Wan2.1 T2V (1.3B / 14B)
│   ├── lingbot_video/  # LingBot-Video (MoE 30B-A3B / Dense 1.3B)
│   └── minimax_h3/     # MiniMax-H3 (31B)
├── eval/               # Evaluation prompt sets
├── tests/              # CPU/Gloo unit tests and multi-GPU CUDA/NCCL integration tests
├── docs/               # Architecture and module documentation
└── AGENTS.md           # Repository conventions and development guidelines
```

---

## Quick Start & Verification

### Installation
```bash
pip install -e ".[dev]"
```

### Run CPU / Multi-Process Gloo Unit Tests (22 tests, no GPU required)
```bash
pytest --ignore=tests/test_gpu_distributed.py -v
```

### Run Multi-GPU CUDA / NCCL Distributed Integration Tests (7 tests, 2/4/8 GPUs)
```bash
torchrun --standalone --nproc_per_node=8 tests/test_gpu_distributed.py
```

### Launch Distributed Training
All training entry points use `torchrun` with `tyro` CLI configs (any field can be overridden from the command line):
```bash
torchrun --standalone --nproc_per_node=8 -m example.wan.trainer.sft \
    --generator.path /path/to/Wan2.1-T2V-1.3B \
    --dataset.path /path/to/videos.parquet \
    --training.steps 10000 \
    --distributed.dp-shard 8 \
    --logging.log-dir runs/wan_sft/logs \
    --checkpoint.directory runs/wan_sft/checkpoints
```

---

## Documentation

| Document | Scope | Description |
| :--- | :--- | :--- |
| [docs/core.md](docs/core.md) | `core/` | Parallelism (`DeviceMesh`, FSDP2, PP/TP/CP/EP), `ModelManager`, `CheckpointManager`, `core/rl/`, and trainers |
| [docs/wan.md](docs/wan.md) | `example/wan/` | Wan2.1 T2V (1.3B / 14B) SFT, Flow-GRPO, DiffusionNFT, and inference/eval |
| [docs/lingbot_video.md](docs/lingbot_video.md) | `example/lingbot_video/` | LingBot-Video-MoE-30B-A3B / Dense-1.3B (EP + FSDP2 + CP + TP), SFT, Flow-GRPO, and eval |
| [docs/minimax_h3.md](docs/minimax_h3.md) | `example/minimax_h3/` | MiniMax-H3 (31B) T2V Flow-Matching SFT |
| [docs/tests.md](docs/tests.md) | `tests/` | CPU/Gloo unit tests and multi-GPU CUDA/NCCL distributed integration tests |
| [AGENTS.md](AGENTS.md) | Repo-wide | Architecture principles, coding style, naming rules, and MoE/RL checklists |

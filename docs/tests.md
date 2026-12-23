# 测试套件文档 (`tests/`)

> 返回总览：[README.md](../README.md)

`tests/` 包含两套互补的回归测试：CPU/Gloo 单元测试（无 GPU 环境即可快速运行）与多卡 CUDA/NCCL 分布式集成测试（支持 2 / 4 / 8 GPU 自动适配）。

---

## 目录索引

1. [tests/test_core_refactor.py](#1-teststest_core_refactorpy) — CPU & 多进程 Gloo 单元测试（10 个用例）
2. [tests/test_nft.py](#2-teststest_nftpy) — DiffusionNFT 引擎与断点续训单元测试（8 个用例）
3. [tests/test_wan_nft.py](#3-teststest_wan_nftpy) — Wan2.1 NFT / GRPO 端到端策略更新测试（4 个用例）
4. [tests/test_gpu_distributed.py](#4-teststest_gpu_distributedpy) — 多卡 CUDA/NCCL 分布式集成测试（7 个用例）

---

## 1. `tests/test_core_refactor.py`

### 文件定位
无 GPU 环境下验证 `core/` 全栈核心能力与下游 `example/wan`、`example/minimax_h3` 配置 CLI 兼容性的 `pytest` 测试套件。

### 使用方法
```bash
# 运行全部 22 条 CPU/Gloo 单测
pytest --ignore=tests/test_gpu_distributed.py -v
```

### 辅助测试夹具
- `TinyBlock` / `TinyModel`：轻量级网络（包含 `blocks`、`draft_head`、`out_proj` 和 `reset_parameters()`），模拟标准白盒模型契约。
- `RegressionDataset`：确定性种子生成的合成回归数据集。
- `DummyTrainConfig` / `DummyCodecTrainer`：最小 `BaseTrainer` 子类，通过覆写 `save_checkpoint` 抛出 `_SimulatedPreemption` 来模拟训练中途抢占/中断。

### 10 个测试用例逻辑说明

| 测试函数 | 覆盖模块 | 核心验证逻辑 |
| :--- | :--- | :--- |
| `test_distributed_config_ep_validation` | `core.config.DistributedConfig`、`PPConfig`、`PipelineParallel` | 验证 `pp * dp_replicate * dp_shard * cp * tp == world_size`、`ep` 整除 `dp_shard * cp`、`PPConfig` 调度与 `stages_per_rank` 约束以及 `split_layer_range` 均衡分层。 |
| `test_batched_streaming_load_weights_and_dcp_extract` | `core.common.CheckpointManager`、`EMA` | 将权重切分为 2 个 safetensors 分片 + `model.safetensors.index.json`，验证分批流式 `load_weights(batch_size=2)` 精确加载；验证 `strict=True` 拒绝多余 key；保存含独立 EMA 权重的 DCP checkpoint，验证 `load_dcp_weights(..., use_ema=False/True)` 分别精确还原原始权重与 EMA 权重。 |
| `test_lora_extra_trainable_and_zero_copy_disable_adapter` | `core.common.LoRAManager`、`ActivationCheckpointer`、`disable_lora_adapter` | 在 `torch.device("meta")` 下依次执行 `LoRAManager.apply` → `ActivationCheckpointer.apply` → `to_empty` → `reset_parameters` → `load_weights(key_mapping=base_key_mapping)`；验证 `extra_trainable_modules=("draft_head",)` 解冻生效、`out_proj` 保持冻结；修改 `lora_B` 后验证 `with disable_lora_adapter(model)` 零拷贝恢复基座输出，退出上下文后恢复策略输出。 |
| `test_optimizer_builder_and_ema_warmup_offload` | `core.common.OptimizerManager`、`EMA` | 验证 `no_decay_norm_and_bias=True` 与正则 `lr_scales=((r"^draft_head\.", 10.0),)` 正确拆分 `param_groups`（LR 为 `{0.001, 0.01}`，WD 为 `{0.0, 0.05}`）；验证 `EMA(warmup="power", cpu_offload=True)` 的权重留在 CPU、`step=1` 时 `decay == 0.0`，以及 `ema.average_parameters(model)` 的临时切换与自动还原。 |
| `test_base_trainer_validation_and_exact_resume_parity` | `core.trainer.BaseTrainer`、`DataManager` | 1) 无中断跑 4 步，验证 `val_metrics.jsonl` 在 step 2、4 记录；2) 第 2 步保存后注入 `_SimulatedPreemption` 中断，再以 `resume="latest"` 续训到第 4 步，验证 `global_step`、`num_consumed_batches` 与全部模型参数和无中断训练完全一致（`atol=1e-6`）；3) 篡改 `training_state.pt` 中 `rng_states` 长度模拟弹性扩缩容（world_size 变更），验证降级打印警告而不崩溃。 |
| `test_multi_mesh_ep_and_grad_clipper` | `core.distributed.build_parallel_meshes`、`ExpertParallel`、`GradNormClipper` | `mp.spawn` 启动 4 进程 Gloo 集群，构造 `dp_shard=4, ep=2` 的双视图网格（Dense 参数切分在 4 卡 `meshes.fsdp`，Expert 参数切分在 2 卡 `meshes.ep`）；验证 `GradNormClipper` 在跨异构 DTensor 网格上的全局 L2 范数计算与裁剪结果与数学真值完全一致。 |
| `test_pipeline_parallel_1f1b_and_grad_clipper` | `core.distributed.PipelineParallel`、`GradNormClipper` | `mp.spawn` 启动 2 进程 Gloo 集群（`pp=2`），用 `PipelineParallel` 切分 4 层网络并构建 `Schedule1F1B(n_microbatches=2)`；验证末级 loss 广播、各 Stage 梯度以及跨 PP Stage 的 `GradNormClipper(pp_mesh=meshes.pp)` 全局 L2 范数与单进程参考模型精确一致。 |
| `test_tensor_parallel_linear_pair_and_grad_clipper` | `core.distributed.TensorParallel`、`GradNormClipper` | `mp.spawn` 启动 2 进程 Gloo 集群（`tp=2`），对 2 层 MLP 施加 `TensorParallel.apply_linear_pair`（`w1` Colwise + `w2` Rowwise）；验证前向 loss、全量还原梯度与 `GradNormClipper` 全局 L2 范数与单进程参考模型完全一致。 |
| `test_grpo_trainer_zero_copy_lora_kl_and_multi_epoch` | `core.trainer.GRPOTrainer`、`GRPOConfig`、`disable_lora_adapter` | 验证组内优势归一化、`ppo_epochs=2` 多轮策略更新、PPO-clip 目标以及通过 `reference_policy_context()` 实现的零拷贝 LoRA KL 参考策略前向。 |
| `test_downstream_configs_and_trainers_cli_compatibility` | `example.wan.config`、`example.lingbot_video.config`、`example.minimax_h3.config` | 用 `tyro.cli` 解析 `WanSFTConfig`、`H3SFTConfig`、`LingBotSFTConfig` 与 `LingBotGRPOConfig`，确保所有下游 CLI 参数、默认值和 `__post_init__` 约束无回归。 |

---

## 2. `tests/test_nft.py`

验证 `NFTTrainer`、`NFTConfig` 与 `core.rl`（`NFTSample`、`compute_group_advantages`）的核心行为：
- `test_nft_gradient_and_reference`：验证正/负镜像速度与 `ref_coef` MSE 正则的数值与梯度解析解一致；
- `test_nft_resume`：验证含 EMA 的 DCP 断点续训 bit-exact 一致性，以及 rollout 抛异常时 EMA 权重与 `.train()` 状态安全回滚；
- `test_invalid_nft_config`：验证 `NFTConfig` 非法超参 Fail-Fast；
- `test_nft_adaptive_weights_per_sample`：验证 `_adaptive_x0_loss` 按样本独立 L1 缩放；
- `test_nft_lora_reference`：验证 `reference_policy_context()` 在 LoRA 模型下零拷贝切换回基座输出；
- `test_nft_group_advantages`：验证组内优势归一化无梯度泄露且零方差组输出 0。

---

## 3. `tests/test_wan_nft.py`

在无外部大权重/无 GPU 条件下端到端验证 Wan2.1 RL 训练链路：
- `test_wan_nft_cli`：验证 `tyro.cli(WanNFTConfig)` 参数解析与 EMA 必选校验；
- `test_wan_policy_update`（参数化覆盖 `WanNFTTrainer` 与 `WanGRPOTrainer`）：用极小真实 `WanDiT` + `.safetensors` + LoRA + CFG 跑完完整 `_train_step()` 并校验参数更新与指标；
- `test_wan_nft_online_rollout`：验证 `rollout_flow_nft` 的 shifted sigma 调度、Euler ODE 采样与在线 reward 接口对接。

---

## 4. `tests/test_gpu_distributed.py`

### 文件定位
真实多卡 CUDA + NCCL 分布式集成测试脚本，覆盖 FSDP2、LoRA、`torch.compile`、Ulysses CP、MoE EP、DCP 断点续训、不均匀验证集 padding 与 8 卡 3D 混合并行（HSDP + CP + EP）。

### 使用方法
```bash
# 2 / 4 / 8 卡均可自动适配（8 卡可完整运行全部 7 项，2/4 卡会自动跳过 8 卡 3D 混合并行）
torchrun --standalone --nproc_per_node=8 tests/test_gpu_distributed.py
```
> **注意**：请直接传脚本路径 `tests/test_gpu_distributed.py`，不要用 `-m tests.test_gpu_distributed`——部分环境中第三方包（如 `ultralytics`）在 `site-packages` 中安装了顶层 `tests` 包，会遮蔽仓库内的 `tests` 目录。

### 辅助测试模型与 Trainer
- `AttentionBlock` / `SyntheticDiT`：带 `_keep_in_fp32_modules = ("proj_in", "proj_out")` 与可选 `ContextParallel`（`shard` / `sequence_to_head` / `head_to_sequence` / `gather`）的合成 DiT 模型。
- `GPUSyntheticTrainer`：复用全局进程组（不销毁 NCCL 进程组以串联 5 项子测试），包含 FSDP2、激活检查点、不均匀验证集（7 条样本在 2/4/8 卡上强制触发尾批 padding）以及抢占续训逻辑。

### 7 个集成测试项逻辑说明

| 序号 | 函数名 | 最低卡数 | 核心验证逻辑 |
| :--- | :--- | :---: | :--- |
| **[1/7]** | `verify_fsdp2_lora_streaming_and_disable_adapter` | 1 | Rank 0 写出 2 分片 safetensors；使用 `ModelManager` 执行 `meta_init=True` + LoRA（含 `extra_trainable_modules=("draft_proj_in",)`）+ 激活检查点 + `torch.compile(module_names=("blocks",))` + FSDP2（`bfloat16` + FP32 例外层）+ 流式权重加载；验证初始输出与基座一致，扰动 `lora_B` 后验证 `disable_lora_adapter` 在 FSDP2 + compiled 模型下零拷贝恢复基座输出且不破坏梯度状态。 |
| **[2/7]** | `verify_context_parallel_gradient_parity` | 2（偶数） | 构造 `cp=2` 的 `ContextParallel` + FSDP2（FP32）模型与单卡无并行参考模型，对比相同输入下的 loss 与所有参数 `full_tensor()` 梯度，断言 `atol=1e-4` 内完全一致。 |
| **[3/7]** | `verify_moe_ep_multi_mesh_clip_and_dcp` | 2（偶数） | 构造同时包含 `meshes.fsdp`（Dense）与 `meshes.ep`（Expert，`ep=2`）的 `ToyMoE`：1) 验证 `GradNormClipper` 全局范数与解析解一致；2) 验证 `ExpertParallel.all_to_all_equal` 在 NCCL 上的双向往返无损；3) 验证 `CheckpointManager` 对异构 DTensor 网格的 DCP 保存与 `load_dcp_weights` 精确还原。 |
| **[4/7]** | `verify_multi_gpu_trainer_resume_and_validation` | 1+ | 运行 4 步全量 FSDP2 训练（每 2 步执行一次 7 样本不均匀验证集评估，验证 `reset_fsdp_forward_state` 在 `no_grad` 验证后不引发 FSDP2 `all_gather_stream` 竞态）对比第 2 步中断后 `resume="latest"` 续训至第 4 步；在所有卡上 `all_reduce(MAX)` 校验全部参数分片与无中断训练误差 `< 1e-5`。 |
| **[5/7]** | `verify_hybrid_8gpu_meshes_and_hsdp` | 8（8 的倍数） | 构造 8 卡 3D 混合并行网格 `dp_replicate=2, dp_shard=2, cp=2, ep=2` 并执行 HSDP + CP 前向/反向与 `GradNormClipper`；同时校验 8 卡 5D 网格 `pp=2, dp_shard=2, cp=1, tp=2, ep=2` 的各维度形状。 |
| **[6/7]** | `verify_pipeline_parallel_1f1b_and_fsdp2` | 2（偶数） | 在 2/4/8 卡上构造 `pp=2, dp_shard=world_size//2` 的 `PipelineParallel`（`Schedule1F1B`, `n_microbatches=4`）+ `FSDP(meshes.fsdp)`，验证 loss 广播与跨 PP+FSDP2 的 `GradNormClipper(pp_mesh=meshes.pp)` 全局范数与单卡参考模型完全一致。 |
| **[7/7]** | `verify_tensor_parallel_and_fsdp2_2d_parity` | 2（偶数） | 在 2/4/8 卡上构造 `tp=2, dp_shard=world_size//2` 的 2D 并行（先施加 `TensorParallel.apply_linear_pair`，再在正交 `meshes.fsdp` 上施加 `FSDP`），验证前向 loss、还原后的全量梯度与 `GradNormClipper` 全局 L2 范数与单卡参考模型精确一致。 |

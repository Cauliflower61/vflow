# `core/` 核心框架模块详解

`core/` 是**完全模型无关**的 PyTorch 原生分布式训练工具库，按职责分为 6 块：`config.py`、`utils.py`、`distributed/`、`common/`、`data/`、`trainer/`。

---

## 1. 顶层基础模块

### `core/config.py`
- **代码逻辑**：
  - 使用 `@dataclass(kw_only=True, slots=True)` 声明全框架共享的配置数据结构，按 **Training & Runtime / Data / Optimization & Finetuning / Distributed & Parallelism / Reinforcement Learning** 五个分区组织，并在 `__post_init__` 中做尽早失败（Fail-Fast）参数合法性校验：
    - `TrainingConfig`：训练步数 `steps`、梯度累积 `grad_accum_steps`、`autocast_dtype`（默认 `None`，优先交由 FSDP2 `MixedPrecisionPolicy` 管理）、`matmul_precision`（默认 `"high"`，H100/A100 走 TF32）、`max_grad_norm`。
    - `ValidationConfig`：验证开关 `enabled`、间隔 `interval`、单卡最大批数 `max_batches`、是否使用 EMA 权重 `use_ema`、输出文件名 `metrics_file`。
    - `LoggingConfig` / `CheckpointConfig`：日志目录（默认 `"logs"`）、TensorBoard 开关、DCP 保存间隔与 `keep_latest`（默认 `10`）轮转、断点路径 `resume`、流式加载批大小 `load_batch_size`。
    - `DataLoaderConfig`：`batch_size`、`num_workers`（默认 `4`）、`prefetch_factor`（默认 `2`）、`shuffle`、`pin_memory`、`drop_last`。
    - `OptimizerConfig` / `LRSchedulerConfig`：AdamW 超参、Norm/Bias 免权重衰减开关 `no_decay_norm_and_bias`（默认 `True`）、按参数名正则匹配的学习率倍率 `lr_scales`；Warmup-Stable-Decay 调度配置（单位均为 Optimizer Step，`min_lr_ratio` 默认 `0.1`）。
    - `EMAConfig`：支持常数衰减（`warmup="none"`）、幂律预热（`warmup="power"` 默认，`power_gamma=7.0`）与线性有理预热（`warmup="linear_rational"`）及可选 `cpu_offload`。
    - `LoRAConfig`：PEFT LoRA 秩/缩放/目标模块，及 `extra_trainable_modules`（LoRA 注入后需保持可训练的额外头）。
    - `DistributedConfig`：六维逻辑并行度 `(pp, dp_replicate, dp_shard, cp, tp, ep)`，`resolve_dp_shard(world_size)` 自动推导 `dp_shard = world_size // (pp * dp_replicate * cp * tp)` 并校验 `ep` 必须整除 `dp_shard * cp`。
    - `PPConfig`：PyTorch 原生流水线并行调度配置，支持 `schedule`（`"1f1b" | "gpipe" | "interleaved_1f1b" | "looped_bfs" | "zbv_zero_bubble" | "dualpipe_v"`）、`num_microbatches`、`stages_per_rank`、`scale_grads`，并在 `__post_init__` 中校验调度策略与 `stages_per_rank` 的合法组合。
    - `TPConfig`：PyTorch 原生 DTensor 张量并行配置（`enabled`、`enable_sequence_parallel`、`enable_async_tp`）。
    - `FSDPConfig` / `ActivationCheckpointConfig` / `CompilationConfig`（`fullgraph` 默认 `False`）/ `PPConfig` / `TPConfig` / `ParallelConfig` / `GRPOConfig`。
- **使用方法**：
  - 在下游项目的 `config/*.py` 中以组合字段方式嵌入顶层配置类，并交给 `tyro.cli(MyConfig)` 自动生成命令行参数：
    ```python
    from dataclasses import dataclass, field
    from core.config import DistributedConfig, OptimizerConfig, TrainingConfig

    @dataclass(kw_only=True, slots=True)
    class MyTrainConfig:
        training: TrainingConfig = field(
            default_factory=lambda: TrainingConfig(autocast_dtype=None, matmul_precision="highest")
        )
        optimizer: OptimizerConfig = field(
            default_factory=lambda: OptimizerConfig(
                lr=1e-4, no_decay_norm_and_bias=True, lr_scales=((r"^head\.", 5.0),)
            )
        )
        distributed: DistributedConfig = field(default_factory=DistributedConfig)
    ```

### `core/utils.py`
- **代码逻辑**：
  - `set_seed(seed)`：同步设置 Python `random`、NumPy、PyTorch CPU/CUDA 种子，并关闭 `cudnn.benchmark` 保证确定性。
  - `resolve_dtype(dtype)`：统一将字符串（如 `"bfloat16"`）或 `torch.dtype` 解析并校验为合法 `torch.dtype`。
  - `autocast_context(device, dtype)`：接受 `str | torch.dtype | None`，当 `dtype is None` 时返回 `nullcontext()`，否则返回对应设备的 `torch.autocast`。
  - `track_step(device)`：上下文管理器；在 CUDA 上前后各做一次 `torch.cuda.synchronize(device)` 并重置/读取 `max_memory_allocated`，将 `step_time`（秒）和 `peak_memory`（GiB）写入产出字典。
- **使用方法**：
  ```python
  from core.utils import autocast_context, track_step

  with track_step(device) as stats:
      with autocast_context(device, "bfloat16"):
          loss = model(x)
  # stats == {"step_time": ..., "peak_memory": ...}
  ```

---

## 2. `core/distributed/` 分布式并行层

### `core/distributed/runtime.py`
- **代码逻辑**：
  - `DistributedManager`（不可变 `dataclass`）：封装 `device`、`rank`、`local_rank`、`world_size`、`pp_size`、`pp_rank`、`dp_rank`、`dp_size`、`tp_size`、`tp_rank`、`ep_size`、`expert_dp_shard_size` 以及多套正交 `DeviceMesh`（`world_mesh`、`pp_mesh`、`fsdp_mesh`、`cp_mesh`、`tp_mesh`、`ep_mesh`、`expert_fsdp_mesh`），提供 `init(config)`、`is_master`、`is_first_pp_stage`、`is_last_pp_stage`、`barrier()`、`destroy()`。
  - `build_parallel_meshes(...)`：从同一根 1D `world` `DeviceMesh` 通过 `_unflatten` 派生多套正交视图：
    - **Dense 视图**：`logical = (pp, dp_replicate, dp_shard, cp, tp)`（`tp` 位于最内层紧贴 NVLink）；在每个 `(pp, tp)` 切片内将 `cp` 折入 FSDP 分片维形成 `fsdp_mesh`（单机 1D，跨机 2D HSDP）；`dp_rank/dp_size` 仅包含 `(dp_replicate, dp_shard)`，同一 DP 副本下的所有 PP/CP/TP Rank 自动读取同一批次数据。
    - **Expert 视图**：`ep == 1` 时 `expert_fsdp_mesh = fsdp_mesh`；`ep > 1` 时在每个 `(pp, tp)` 内把 `dp_shard * cp` 拆分为 `(expert_dp_shard, ep)`，分别产出 `ep_mesh` 与 `expert_fsdp_mesh`（跨机 HSDP + 满 EP 时自动保留 `edp_replicate`）。
  - `DistributedManager.init(config)`：读取 `WORLD_SIZE`/`LOCAL_RANK`，单进程直接返回无 Mesh 的本地上下文；多进程下以 `device_id=device` 绑定 NCCL 通信组。
- **使用方法**：
  ```python
  from core.config import DistributedConfig
  from core.distributed import DistributedManager

  dist_mgr = DistributedManager.init(DistributedConfig(dp_replicate=1, dp_shard=-1, cp=1, ep=1))
  ```

### `core/distributed/fsdp.py`
- **代码逻辑**：
  - `FSDP(mesh, expert_mesh=None).apply(model, config)`：按**由内向外分层认领**顺序施加 PyTorch FSDP2 `fully_shard`：
    1. 若配置了 `config.expert_module_names`：`expert_mesh is not None` 时用 `expert_mesh` 对专家分片；`expert_mesh is None`（满 EP，无需 FSDP 切专家）时将专家参数加入 `ignored_params`，防止被外层 Dense Block 误认领；
    2. 再用独立 FP32 `MixedPrecisionPolicy` 对 `config.keep_in_fp32_modules` 分片；
    3. 再对 `config.module_names`（支持 `nn.ModuleList` 逐块展开）分片；
    4. 最后对根模型 `model` 施加 `fully_shard`。
    单进程（`mesh is None`）或 `enabled=False` 时自动 no-op。
  - `reset_fsdp_forward_state(model)`：遍历模型内所有 `FSDPModule`，执行 `reshard()` 并清空 `comm_ctx.post_forward_order`、`_modules_to_run_forward` 及 `param_group.finalize_backward()`。用于修复 PyTorch 2.11 FSDP2 在 `@torch.no_grad()` 验证或 RL Rollout 后残留陈旧预取索引导致下一步 `grad_accum` 异步竞态的问题。
- **使用方法**：
  ```python
  from core.distributed import FSDP, reset_fsdp_forward_state

  model = FSDP(dist_mgr.fsdp_mesh, expert_mesh=dist_mgr.expert_fsdp_mesh).apply(
      model, config.parallel.fsdp
  )
  # 在 @torch.no_grad() 验证结束后：
  reset_fsdp_forward_state(model)
  ```

### `core/distributed/context_parallel.py`
- **代码逻辑**：
  - `ContextParallel(cp_mesh)`：基于 `DTensor` `redistribute` 实现 Ulysses 序列并行变换：
    - `shard(*tensors, dims=1)` / `gather(*tensors, dims=1)`：将完整序列切分到 `cp_mesh` 或收集回复制态，并注册反向梯度 Hook（`grad / cp_size` 与 `grad * cp_size`）补偿 FSDP 在 `dp_shard * cp` 维上的梯度平均。
    - `sequence_to_head(tensor)` / `head_to_sequence(tensor)`：调用 `seq_all_to_all` 在序列维（dim 1）与头/通道维（dim 2）之间执行 `all-to-all`。
- **使用方法**：
  ```python
  cp = ContextParallel(dist_mgr.cp_mesh)
  (x,) = cp.shard(x, dims=1)
  q, k, v = cp.sequence_to_head(q), cp.sequence_to_head(k), cp.sequence_to_head(v)
  attn = F.scaled_dot_product_attention(...)
  attn = cp.head_to_sequence(attn)
  (out,) = cp.gather(out, dims=1)
  ```

### `core/distributed/expert_parallel.py`
- **代码逻辑**：
  - `ExpertParallel(ep_mesh)`：提供 MoE 专家并行原语：
    - `shard_expert_parameter(weight, expert_dim=0)`：将专家参数包装为 `ep_mesh` 上的 `DTensor([Shard(expert_dim)])`（使用 `weight.chunk(...)[local_rank]`，兼容 `meta`/CPU/CUDA），保证与 PyTorch DCP 检查点无缝兼容。
    - `all_to_all_equal(tensor)`：定长 Token 分发/汇聚（基于 `dist.nn.functional.all_to_all_single` 沿 `dim=0` 均匀切分交换，支持变长路由前的 `input_splits → output_splits` 交换）。
    - `all_to_all_varlen(tokens, output_splits, input_splits)`：变长路由 Token 的 `dist.nn.functional.all_to_all_single` 分发/汇聚。
- **使用方法**：
  ```python
  ep = ExpertParallel(dist_mgr.ep_mesh)
  self.w1 = ep.shard_expert_parameter(global_w1, expert_dim=0)
  dispatched = ep.all_to_all_varlen(tokens, output_splits=out_s, input_splits=in_s)
  ```

### `core/distributed/pipeline_parallel.py`
- **代码逻辑**：
  - `PipelineParallel(pp_mesh, config=None)`：封装 PyTorch 原生 `torch.distributed.pipelining`，与 FSDP2 / Ulysses CP / MoE EP 无缝正交组合：
    - 属性：`enabled`、`size`、`rank`、`is_first_stage`、`is_last_stage`、`group`。
    - `stage_indices(stages_per_rank=None, style=None)`：计算当前 PP rank 负责的全局 Stage 编号，支持 `"loop"`（Interleaved 1F1B / Looped BFS）与 `"v"`（ZBV Zero-Bubble / DualPipeV）。
    - `split_layer_range(num_layers, stage_index, num_stages=None)`：将 `num_layers` 层均衡切分为当前 Stage 的 `[start, end)` 区间。
    - `build_stage(module, device=..., ...)`：将局部子模型包装为 `PipelineStage` 并绑定 `pp_mesh` 通信组。
    - `build_schedule(stages, config=..., n_microbatches=..., loss_fn=..., ...)`：按配置构建 `Schedule1F1B`、`ScheduleGPipe`、`ScheduleInterleaved1F1B`、`ScheduleLoopedBFS`、`ScheduleZBVZeroBubble` 或 `ScheduleDualPipeV`。
    - `broadcast_from_last_stage(tensor)`：将末级 Stage 计算的标量 loss/指标广播到 `pp_mesh` 内所有 Stage。
- **使用方法**：
  ```python
  from core.config import PPConfig
  from core.distributed import PipelineParallel

  pp = PipelineParallel(dist_mgr.pp_mesh, PPConfig(enabled=True, schedule="1f1b", num_microbatches=4))
  start, end = pp.split_layer_range(num_layers=32, stage_index=pp.rank)
  stage = pp.build_stage(local_stage_module, device=dist_mgr.device)
  schedule = pp.build_schedule(stage, loss_fn=F.mse_loss)
  if pp.is_first_stage:
      schedule.step(x)
  elif pp.is_last_stage:
      schedule.step(target=y, losses=losses)
  else:
      schedule.step()
  ```

### `core/distributed/tensor_parallel.py`
- **代码逻辑**：
  - `TensorParallel(tp_mesh, config=None)`：封装 PyTorch 原生 `torch.distributed.tensor.parallel`（DTensor TP），可与 FSDP2 / PP / CP / EP 正交组合（2D/3D+ Parallelism）：
    - 属性：`enabled`、`size`、`rank`、`group`、`sequence_parallel_enabled`。
    - `apply(model, plan)`：对子模块施加任意 `ParallelStyle` 映射（支持可选 `enable_async_tp` 开启对称内存与 `inductor_config._micro_pipeline_tp = True`）；单卡或 `tp == 1` 时自动 no-op。
    - `apply_linear_pair(module, colwise_names=..., rowwise_names=..., sequence_parallel_names=..., ...)`：一键对 Megatron 风格的 Attention/FFN 线性层对施加 `ColwiseParallel` → `RowwiseParallel`（及可选 `SequenceParallel`，默认统一 `use_local_output=True` 兼容 FlashAttention / RoPE / adaLN，亦可分别覆写 `colwise_use_local_output` / `rowwise_use_local_output`）。
    - `shard_sequence(tensor, dim=1)` / `gather_sequence(tensor, dim=1)`：可微分的 SP 入口切分（`Replicate → Shard(dim)`）与出口聚合（`Shard(dim) → Replicate`），免去业务层手写 `DTensor` 样板代码。
    - `loss_parallel_context()`：启用 TP 时返回 `torch.distributed.tensor.parallel.loss_parallel()`，否则返回 `nullcontext()`。
- **使用方法**：
  ```python
  from core.distributed import TensorParallel

  tp = TensorParallel(dist_mgr.tp_mesh, config.parallel.tensor_parallel)
  for block in model.blocks:
      tp.apply_linear_pair(
          block,
          colwise_names=("q", "k", "v", "ffn_in"),
          rowwise_names=("o", "ffn_out"),
      )
  ```

### `core/distributed/grad_clip.py`
- **代码逻辑**：
  - `GradNormClipper(max_norm=1.0, eps=1e-6, pp_mesh=None).clip(model_or_params)`：解决原生 `clip_grad_norm_` 无法混合裁剪不同 `DeviceMesh` 上 `DTensor`（及跨 PP Stage 异构参数）的问题。
  - 将梯度按 `(id(device_mesh), shard_dims)` 分组，在 FP32 下用融合内核 `torch._foreach_norm` 计算局部平方范数，沿各组自身的 `Shard` 维做 `dist.all_reduce(SUM)`，当 `pp_mesh.size() > 1` 时再沿 `pp_mesh` 汇总各 Stage 的平方范数得到全局 `total_norm`，最后按 `(device, dtype)` 分桶调用 `torch._foreach_mul_` 原地缩放（缩放阶段零 CPU-GPU 同步）。
- **使用方法**：
  ```python
  clipper = GradNormClipper(max_norm=1.0, pp_mesh=dist_mgr.pp_mesh)
  grad_norm = clipper.clip(model)
  ```

---

## 3. `core/common/` 通用训练组件

### `core/common/model_manager.py`
- **代码逻辑**：
  - `ModelManager(dist_mgr, checkpoint_manager, logger=None).build(build_fn, ...)`：将单个大模型的构建标准化为 6 步管线：
    1. **建图**：`meta_init=True` 时在 `meta` 设备建图；`meta_init=False` 时用 `fork_rng` 固定种子在 CPU 确定性初始化；
    2. **精度标记**：按 `dtype` 与 `keep_in_fp32_modules`（自动合并模型的 `_keep_in_fp32_modules`）设置子模块精度；
    3. **LoRA / 冻结**：注入 `LoRAManager` 并解冻 `extra_trainable_modules`，非训练模型置 `.requires_grad_(False).eval()`；
    4. **并行与编译**：按 **`PP -> EP -> TP -> CP -> ActivationCheckpointer -> FSDP -> ModuleCompiler`** 顺序包裹（支持 `pipeline_parallel_fn`、`expert_parallel_fn`、`tensor_parallel_fn`、`context_parallel_fn` 钩子）；
    5. **物化与重置**：`to_empty(device)` / `to(device)`，重置 LoRA 参数并执行可选 `post_materialize_fn`；
    6. **流式加载底座权重**：调用 `checkpoint_manager.load_weights(...)`。
- **使用方法**：
  ```python
  teacher = self.model_mgr.build(
      self._build_dit,
      name="teacher",
      meta_init=True,
      dtype="bfloat16",
      trainable=False,
      parallel=self.config.parallel,
      pretrained_path=teacher_path,
      strict_load=True,
  )
  ```

### `core/common/checkpointer.py`
- **代码逻辑**：
  - `CheckpointComponent`：封装需一起存入 DCP 的 `(model, optimizer, ema, trainable_only)`。
  - `CheckpointManager(config, dist_mgr)`：
    - `load_weights(model, path, strict=True, key_mapping=None, batch_size=None)`：Rank 0 逐分片文件读取（支持单文件 `.safetensors`/`.pt`、目录、`*.safetensors.index.json`），按 `batch_size`（默认 32）小批次转换 dtype 并通过 `set_model_state_dict(..., full_state_dict=True, broadcast_from_rank0=...)` 流式广播写入，全卡同步校验缺失/多余键。
    - `load_dcp_weights(model, path, component="generator", use_ema=False, prefix="", trainable_only=False, strict=True)`：直接从 DCP 目录读取 `model` 或 `ema` 权重（支持前缀裁剪与 `"latest"`），无需构造优化器或临时 `EMA` 对象。
    - `save_weights(model, path, trainable_only=False)`：收集干净键名（剥离 `_orig_mod.` / `_checkpoint_wrapped_module.`）在 Rank 0 导出 `.safetensors` 或 `.pt`。
    - `save_checkpoint(...)` / `load_checkpoint(...)`：原子目录写入（`.step_XXXXXXX.tmp` → `rename`）、`keep_latest` 自动清理、加载时按 metadata 过滤 Adam 惰性状态避免空状态报错。
    - `is_dcp_checkpoint(path, component="generator")`：快速判断路径是否为 DCP 目录。
- **使用方法**：
  ```python
  # 流式加载预训练底座
  manager.load_weights(model, "/path/to/transformer", strict=True)
  # 跨阶段或推理直接提取上一阶段的 EMA 权重
  manager.load_dcp_weights(model, "runs/exp/checkpoints/step_0001000", use_ema=True)
  ```

### `core/common/lora.py`
- **代码逻辑**：
  - `LoRAManager(config)`：
    - `apply(model)`：使用 PEFT `get_peft_model` 注入 LoRA，并对 `config.extra_trainable_modules` 匹配的模块/参数恢复 `requires_grad_(True)`（未匹配时立即抛 `ValueError`）。
    - `reset_parameters(model)`：在 `meta` 模型物化后调用各 `LoraLayer.reset_lora_parameters`。
    - `base_key_mapping(model)`：生成原始权重键名到 PEFT 内部 canonical 键名的映射字典（不含 `lora_*`）。
  - `disable_lora_adapter(model)`：上下文管理器，直接切换每个 `LoraLayer._disable_adapters = True` 并在退出时恢复，**不修改 `requires_grad`**，在 FSDP2 + AC 下可安全实现 RL/DPO 的零显存拷贝 Reference Policy。
- **使用方法**：
  ```python
  from core.common import LoRAManager, disable_lora_adapter

  with disable_lora_adapter(policy_model):
      with torch.no_grad():
          ref_logits = policy_model(inputs)
  ```

### `core/common/ema.py`
- **代码逻辑**：
  - `EMA(model, decay=0.9999, *, config=None, ...)`：仅追踪 `requires_grad=True` 的参数；支持 `warmup`（`"none"` / `"power"` / `"linear_rational"`）和 `cpu_offload=True`（把本地 `DTensor` 分片存放在 CPU 并在 `state_dict()` 时还原 `DTensor` 视图）。
  - `step(model, step=None)`：根据当前更新步计算有效衰减率并原地 `lerp_`。
  - `average_parameters(model)`：`store -> copy_to -> try yield finally restore` 上下文管理器；`restore` 带 `DTensor`/shape 安全检查，防止异常中止时掩盖原错误。
- **使用方法**：
  ```python
  ema = EMA(model, config=self.config.ema)
  ema.step(model, step=self.global_step + 1)
  with ema.average_parameters(model):
      val_out = model(val_x)
  ```

### `core/common/optimization.py`
- **代码逻辑**：
  - `OptimizerManager(config)`：传入 `nn.Module` 时通过 `build_param_groups(model)` 自动剥离包装前缀，按 `lr_scales` 正则匹配学习率倍率、按 `no_decay_norm_and_bias` 将 1D/bias/Norm 层 weight decay 置 0，并保证基础学习率组始终位于 `param_groups[0]`。
  - `LRSchedulerManager(config).build(optimizer, total_steps=...)`：构建 `LambdaLR` 实现 Warmup（从 0 线性上升）→ Stable（1.0）→ Decay（`cosine` 或 `linear` 降至 `min_lr_ratio`）。
- **使用方法**：
  ```python
  optimizer = OptimizerManager(self.config.optimizer).build(self.generator)
  scheduler = LRSchedulerManager(self.config.lr_scheduler).build(optimizer, total_steps=10000)
  ```

### `core/common/activation_checkpointing.py` & `core/common/compilation.py`
- **代码逻辑**：
  - `ActivationCheckpointer(config).apply(model)`：对 `config.module_names` 指向的子模块或 `nn.ModuleList` 中每个元素套上 `checkpoint_wrapper(..., preserve_rng_state=...)`。
  - `ModuleCompiler(config).apply(model)`：在 FSDP2 之后对 `config.module_names` 的每个子模块/Block 调用 `child.compile(backend=..., fullgraph=...)`。
- **使用方法**：通常由 `ModelManager` 自动调用，也可单独 `ActivationCheckpointer(cfg).apply(model)`。

### `core/common/logger.py`
- **代码逻辑**：
  - `TrainLogger(config, dist_mgr)`：仅 Master Rank 生效，避免多卡刷屏；初始化彩色终端日志（`ColoredFormatter`）、文件日志（`train.log`）与可选 TensorBoard `SummaryWriter`（日志方法带 `stacklevel=2`，打印真实调用方文件名与行号）。
  - 提供 `log_config`（自动导出 `config.yaml`）、`log_distributed_info`（含 DP/CP/EP/FSDP 拓扑）、`log_data_info`、`log_parameter_info`、`log_metrics`、`close()`。
- **使用方法**：由 `BaseTrainer._setup_runtime()` 自动创建为 `self.logger`。

### `core/common/cpu_gpu_task.py`
- **代码逻辑**：
  - `CPUGPUTask(num_gpus, cpu_workers, queue_size)`：面向离线特征/Latent 提取的通用生产者-消费者框架。
  - 主进程用 `ThreadPoolExecutor` 并发调用子类 `prepare(job)`（CPU 解码/读盘）写入有界 `mp.Queue`；同时通过 `mp.get_context("spawn")` 启动 `num_gpus` 个常驻子进程，各自执行一次 `setup_gpu(gpu_id)` 加载模型并循环调用 `process(item)` 消费队列，内置子进程异常快速感知与优雅退出。
- **使用方法**：继承 `CPUGPUTask` 实现 `iter_jobs`、`prepare`、`setup_gpu`、`process`，单进程调用 `MyTask(...).run()`（不可用 `torchrun` 启动）。

---

## 4. `core/data/` 数据采样与加载

### `core/data/sampler.py`
- **代码逻辑**：
  - `ResumableDistributedBatchSampler(dataset_size, batch_size, dp_size, dp_rank, ...)`：无限循环的分布式 Batch 采样器，以 `self.step` 记录已消费的 Batch 序号。每次迭代用 `epoch, batch_offset = divmod(step, num_batches_per_dp_rank)` 确定当前 epoch 与偏移，用独立局部 `torch.Generator().manual_seed(seed + epoch)` 生成全卡一致的随机排列再按 `dp_rank::dp_size` 切分。调用 `set_step(num_consumed_batches)` 即可在任意步精确续训。
  - `DistributedEvalSampler(dataset_size, dp_size, dp_rank, max_samples_per_dp_rank=None)`：有限遍顺序验证采样器；按与训练一致的 `dp_rank::dp_size` 步长切片，超出数据集长度的尾槽用索引 `0` 补齐并输出不可变 `valid_mask: tuple[bool, ...]`，确保 FSDP2 下所有 DP Rank 前向次数严格一致且指标聚合时忽略 padding 样本。
- **使用方法**：由 `DataManager.build_train` / `build_val` 自动挂载，或在 `TaskBatchSampler` 中继承扩展。

### `core/data/dataloader.py`
- **代码逻辑**：
  - `DataManager(dist_mgr, seed=42)`：
    - `build_train(dataset, config, batch_sampler=None)`：默认绑定 `ResumableDistributedBatchSampler` 构建训练 `DataLoader`。
    - `build_val(dataset, max_batches=None, num_workers=2, pin_memory=True)`：绑定 `DistributedEvalSampler` 并返回 `(val_loader, sampler.valid_mask)`。
- **使用方法**：
  ```python
  self.dataloader = self.data_mgr.build_train(train_ds, self.config.dataloader)
  self.val_dataloader, self.val_batch_valid = self.data_mgr.build_val(val_ds, max_batches=16)
  ```

---

## 5. `core/rl/` 模型无关 RL 纯函数与样本结构

### `core/rl/advantage.py`
- `compute_global_std(reward_groups, *, device, world_size)`：跨卡 `all_reduce` 聚合所有累积 prompt 组的去均值平方和，计算全局组内标准差 `global_std`。
- `compute_group_advantages(rewards, *, norm_mode="group", global_std=None, eps=1e-6, clip=None)`：统一支持 `"group"`（组内 std）、`"global"`（跨卡全局 std）和 `"none"`（仅减均值）三种优势归一化模式。

### `core/rl/sde.py`
- `sde_step_mean_std(velocity, x_t, sigma, dt, sigma_max, *, noise_level)`：Flow-GRPO 逆向 SDE 漂移（含 Tweedie score 修正）与扩散标准差。
- `gaussian_log_prob(x_next, mean, std)`：对非 batch 维求均值的高斯转移对数概率。
- `closed_form_gaussian_kl(mean, ref_mean, std)`：Flow-GRPO 闭式高斯解析 KL $\frac{1}{2\sigma^2}\text{mean}((\mu - \mu_{\text{ref}})^2)$。

### `core/rl/rollout.py`
- `GRPOSample` / `NFTSample`：轻量 `@dataclass(slots=True)` 样本结构，明确承载策略更新所需的全部字段（`batch`、`x_t`/`x_next` 或 `clean`/`noisy`、`sigma`、`old_log_prob` / `old_velocity`、`reward`、`ref_velocity`）。
- `rollout_flow_sde(...)`：封装 MixGRPO / Flow-GRPO 逆向 SDE-ODE 采样循环、shared init noise、随机时间步抽取与可选 `ref_velocity` 缓存，返回 `(list[GRPOSample], rewards, extras)`。
- `rollout_flow_nft(...)`：封装 DiffusionNFT 确定性 Euler ODE 采样、前向随机加噪与 `old_velocity` / `ref_velocity` 缓存，返回 `(list[NFTSample], rewards, extras)`。

---

## 6. `core/trainer/` 训练引擎

### `core/trainer/base.py`
- **代码逻辑**：
  - `BaseTrainer`：范式与模型无关的核心训练引擎。
  - `_setup_runtime()`：一次性初始化 `dist_mgr`、`pipeline_parallel`、`tensor_parallel`、`context_parallel`、`expert_parallel`、`checkpoint_manager`、`grad_clipper`、`rng`、`matmul_precision`、`logger`、`model_mgr`、`data_mgr`，并提供 4 个 Fail-Fast 并行钩子 `_apply_model_{pipeline,expert,tensor,context}_parallel`。
  - **原子步进原语**（供标准 SFT、多分支蒸馏、以及未来 RL/GRPO 自由编排）：
    - `next_batch()`：读取数据并独立递增 `num_consumed_batches`。
    - `backward_microstep(loss, *, model, grad_accum_steps, sync_grad)`：设置 FSDP2 梯度同步开关、校验标量有限性并缩放反传。
    - `optimizer_step(model, optimizer, lr_scheduler, ema)`：执行多 Mesh 梯度裁剪、参数更新、LR 步进与 EMA 更新。
    - `reduce_metrics(micro_metrics)`：打包为单个 1D Tensor 做一次跨卡 `all_reduce`。
  - `_train_step()`：默认串联上述原语，支持 `_train_one_step(batch)` 返回 `loss` 或 `(loss, metrics_dict)`。
  - `run_validation()`：按 `validation.interval` 自动调度，托管 EMA 权重切换/恢复、`.eval()`/`.train()` 切换、`reset_fsdp_forward_state` 清理、写入 `val_metrics.jsonl` 与 TensorBoard。
  - `save_checkpoint()` / `_load_resume()`：多组件 DCP 存档与恢复；当续训 `world_size` 变化时，自动降级为 Warning 并重新派生 `rng` 种子支持弹性续训。

### `core/trainer/sft.py`
- **代码逻辑**：
  - `SFTTrainer(BaseTrainer)`：面向标准单生成模型微调的薄便捷层（~104 行），`_build_models()` 直接委托 `self.model_mgr.build(...)` 完成 6 步分布式装配与流式权重加载，`_setup_components` 串联 `_build_models -> _build_optimizers -> _build_lr_scheduler -> _build_noise_scheduler -> _build_ema -> _load_resume`。
- **使用方法**：标准单 DiT 监督微调（如 `WanSFTTrainer`、`LingBotSFTTrainer`、`MiniMaxH3SFTTrainer`）直接继承 `SFTTrainer` 并实现 `_build_dataloader`、`_build_dit`、`_prepare_batch`、`_train_one_step`。

### `core/trainer/dmd.py`
- **代码逻辑**：
  - `DMDTrainer(BaseTrainer)`：面向三模型分布匹配蒸馏（`generator`、`fake_score`、冻结 `real_score`）的薄便捷层，三个模型统一由 `self.model_mgr.build(...)` 装配。
  - 在 `_train_step()` 中根据 `global_step % gen_update_ratio == 0` 交替激活 `generator` 或 `fake_score`（含各自优化器、LR 调度器，仅在更新 `generator` 时步进 EMA），并覆写 `_checkpoint_components` / `_checkpoint_training_state` / `_restore_training_state` 保存两个模型的 DCP 状态与双调度器。
- **使用方法**：继承 `DMDTrainer`，实现 `_build_dataloader`、`_build_dit`、`_build_noise_scheduler`、`_build_dmd_state`、`_prepare_batch` 与 `_train_one_step(batch, *, train_generator)`。

### `core/trainer/grpo.py`
- **代码逻辑**：
  - `GRPOTrainer(BaseTrainer)`：面向视频生成 Flow-GRPO / MixGRPO 与通用 GRPO 的薄强化学习引擎。
  - 两阶段 `_train_step()`：
    1. **Rollout 阶段**：在 `eval()` + `@torch.no_grad()` 下循环采集 `grad_accum_steps` 组 `(group_trajectories, group_rewards)`，在 `finally` 中调用 `reset_fsdp_forward_state` 清理 FSDP2 预取队列；随后调用 `core.rl.compute_global_std`（`adv_norm == "global"` 时）与 `compute_group_advantages` 组装 `buffer`；
    2. **多轮策略更新阶段**：在 `buffer` 上执行 `ppo_epochs` 轮策略更新，复用 `BaseTrainer` 原子原语（`backward_microstep(..., grad_accum_steps=total_samples)`、`optimizer_step`、`reduce_metrics`），每个外层步结束后更新一次 EMA。
  - 内置 `compute_grpo_loss(log_prob, old_log_prob, advantage, *, kl=None)`（支持对称/非对称 PPO-clip 与外部传入的精确 `kl`）及 `reference_policy_context()`（基于 `disable_lora_adapter` 实现零拷贝 Reference Policy）。
- **使用方法**：继承 `GRPOTrainer`，实现 `_build_dataloader`、`_setup_components`、`_rollout_group(batch)` 与 `_compute_policy_loss(sample, advantage)`（Flow-GRPO 直接组合调用 `core.rl.rollout_flow_sde` 与 `closed_form_gaussian_kl`）。

### `core/trainer/nft.py`
- **代码逻辑**：
  - `NFTTrainer(BaseTrainer)`：与 `GRPOTrainer` 1:1 对称的 DiffusionNFT 强化学习引擎（配置见 `core/config.py` 中的 `NFTConfig`）。
  - 两阶段 `_train_step()`：
    1. **Rollout 阶段**：在 `eval()` + `with self.ema.average_parameters(self.generator):` + `@torch.no_grad()` 下采集 `grad_accum_steps` 组 `(group_samples, group_rewards)`（内层 `finally` 先 `reset_fsdp_forward_state` 再恢复 `.train()`，外层 `with` 退出时自动 `ema.restore`），随后调用 `core.rl.compute_global_std` 与 `compute_group_advantages` 组装 `buffer`；
    2. **策略更新阶段**：逆序 `pop()` 消费 `buffer`（边反传边释放缓存显存），调用 `_compute_policy_loss(sample, advantage)` 与 `backward_microstep`，完成后统一执行 `optimizer_step` 并更新 EMA。
  - 内置 `compute_nft_loss(clean, noisy, sigma, velocity, old_velocity, advantage, reference=None)`（以 `old_velocity` 为锚点做正/负镜像，通过 `_adaptive_x0_loss` 计算自适应 $x_0$ 重建损失，可选 `ref_coef` 参考速度 MSE 正则）及 `reference_policy_context()`。
- **使用方法**：继承 `NFTTrainer`，实现 `_build_dataloader`、`_setup_components`、`_rollout_group(batch)` 与 `_compute_policy_loss(sample, advantage)`（DiffusionNFT 直接组合调用 `core.rl.rollout_flow_nft`）。

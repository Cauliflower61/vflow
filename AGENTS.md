# vflow 开发规范与架构指南

`vflow` 是一个面向视频/多模态生成（SFT、蒸馏、强化学习）的纯 PyTorch 分布式训练框架。目标很简单：**代码透明、好读好改、能直接拉起 14B/31B 多机多卡训练**。

这份文档是日常开发和 AI 助手写代码时共同遵守的约定。

---

## 1. 五条核心原则

1. **用“组合”代替“深层继承”**
   - 不写臃肿的 Callback 链、字符串注册表，也不要搞多层继承或多继承。
   - 把每项独立功能封装成小类，作为成员变量挂在 `Trainer` 上按需调用（例如 `BaseTrainer` 自己只管训练循环，其它能力都由 `self.dist_mgr`、`self.model_mgr`、`self.checkpoint_manager`、`self.grad_clipper`、`self.data_mgr`、`self.ema` 各自负责）。
   - 子类 Trainer 只单继承对应的核心引擎（如 `WanGRPOTrainer(GRPOTrainer)`、`WanNFTTrainer(NFTTrainer)`），不要在中间硬塞多层父类或 Mixin。
2. **只用 PyTorch 原生分布式**
   - 统一基于 `DeviceMesh` + **FSDP2 (`fully_shard`)** + `DTensor` + **DCP (`torch.distributed.checkpoint`)**。
   - 不引入 FSDP1、DeepSpeed 或 Accelerate 这类二次封装。
3. **`core/` 与 `example/` 边界清楚**
   - `core/` 放**所有模型都能用的通用能力**，严禁 `import example.*`，也不能假设模型里一定有 `DiT`、`VAE` 或 `text_encoder`。
   - `example/<project>/` 放具体模型的实现和训练入口；只要同一套底层机制在 **2 个及以上项目**重复出现（如流式加载权重、验证集补齐、Flow-RL 采样与优势归一化），就下沉到 `core/`。
4. **模型全白盒，彻底去掉 `diffusers`**
   - `DiT`、`VAE`、`NoiseScheduler` 全部用纯 `torch.nn.Module` 实现，不继承 `diffusers` 的 `ModelMixin` / `ConfigMixin` / `DiffusionPipeline`。
   - 只有冻结的文本/多模态编码器和分词器（如 `UMT5`、`Qwen3-VL`、`AutoTokenizer`）允许依赖 `transformers`。
5. **以真实落地效果为准**
   - 加新算法或新开关前，先确认它在真实训练中对显存、速度、收敛或画质有明确收益；验证没收益的实验代码果断清理，保持主干精简。

---

## 2. 目录结构

```text
vflow/
├── AGENTS.md                 # 仓库架构与开发规范（本文件）
├── pyproject.toml            # 依赖配置与 Ruff 规则
├── core/                     # 模型无关的核心框架（严禁 import example.*）
│   ├── config.py             # 通用配置 Dataclass（Training / Distributed / FSDP / Optim / EMA / LoRA / GRPO / NFT）
│   ├── utils.py              # 随机种子、autocast、shift_sigmas、单步耗时与显存统计
│   ├── common/               # CheckpointManager、ModelManager、TrainLogger、EMA、LoRA、Optim、AC、Compile、CPUGPUTask
│   ├── data/                 # 可续训 DistributedBatchSampler、验证集对齐 Sampler、DataManager
│   ├── distributed/          # 5D/6D DeviceMesh、FSDP2、PP、TP、CP、EP、多 Mesh 梯度裁剪
│   ├── rl/                   # RL 通用纯函数与样本结构（advantage、sde、rollout、GRPOSample、NFTSample）
│   └── trainer/              # BaseTrainer、SFTTrainer、DMDTrainer、GRPOTrainer、NFTTrainer
├── example/                  # 具体模型项目
│   ├── wan/                  # Wan2.1 T2V (1.3B/14B) SFT、Flow-GRPO、DiffusionNFT 与推理评测
│   ├── lingbot_video/        # LingBot-Video-MoE-30B-A3B / Dense-1.3B SFT、Flow-GRPO 与推理评测
│   └── minimax_h3/           # MiniMax-H3 (31B) T2V Flow-Matching SFT
├── eval/                     # 通用评测 Prompt 集（如 realistic_30.jsonl）
├── docs/                     # 各模块详细文档
├── tests/                    # CPU/Gloo 单元测试与多卡 CUDA/NCCL 集成测试（不含私有路径）
├── scripts/                  # [Git 忽略] 本地集群启动脚本
└── runs/                     # [Git 忽略] 训练日志与 checkpoint 产物
```

---

## 3. Trainer 与模型装配

### 3.1 `BaseTrainer` 与各范式子类
- **`BaseTrainer`** 负责通用基础设施（分布式初始化、日志、checkpoint、验证调度、随机数 `self.rng`），并提供 4 个可直接组合的单步方法：
  - `next_batch()`：取一个 batch 并独立推进 `num_consumed_batches`（绝不能靠 `global_step * grad_accum_steps` 反推）；
  - `backward_microstep(loss, *, model, grad_accum_steps, sync_grad)`：处理 FSDP2 梯度同步开关、`NaN/Inf` 检查和缩放反传；
  - `optimizer_step(model, optimizer, lr_scheduler=None, ema=None)`：跨 Mesh 梯度裁剪、参数更新、LR 步进和 EMA 更新；
  - `reduce_metrics(micro_metrics)`：打包跨卡求均值。
- **子类选型**：
  - 标准单模型 SFT 继承 `SFTTrainer`；三模型蒸馏继承 `DMDTrainer`；RL 继承 `GRPOTrainer` 或 `NFTTrainer`；
  - 不符合上述结构的任务直接继承 `BaseTrainer`，不要为了套用 `SFTTrainer` 写一堆返回 `None` 的空方法。
- **单步前向与验证**：
  - `_train_one_step(batch)` 返回标量 `loss` 或 `(loss, metrics_dict)`，禁止用 `self._last_step_extras` 之类的隐藏属性传指标；
  - 验证逻辑写在 `_validate() -> dict[str, float]`，EMA 切换、`.eval()/.train()` 恢复、`reset_fsdp_forward_state` 和指标落盘统一由 `BaseTrainer.run_validation()` 托管。

### 3.2 `ModelManager` 六步装配顺序（严禁打乱）
所有大模型统一通过 `self.model_mgr.build(...)` 构建，严格按以下 6 步执行：

1. **建图**：预训练大模型用 `torch.device("meta")` 零内存建图；从零初始化的小模型在 CPU 上用 `fork_rng` 固定种子初始化，保证各卡初始权重一致。
2. **设精度**：分片前按 `keep_in_fp32_modules` 把敏感层（如时间嵌入、MoE router）标成 `float32`，其余设为目标精度。
3. **挂 LoRA / 冻结**：注入 LoRA 并解冻 `extra_trainable_modules`；推理或教师模型直接 `.requires_grad_(False).eval()`。
4. **加并行与编译（由内向外）**：`PP → EP → TP → CP → Activation Checkpointing → FSDP2（先专家、再 FP32 子模块、最后外层 Block 与根模型）→ torch.compile`。
5. **物化与重置**：`meta` 模型调 `.to_empty(device)`，随后立刻重置 LoRA 参数与自定义初始化层。
6. **加载权重**：**必须先加载预训练底座权重，再恢复 DCP 训练检查点**（因为 `trainable_only=True` 的 DCP 不含冻结底座权重）。

### 3.3 白盒模型编写规则
- 直接用 `Model(config)` 实例化，不在模型类上写 `from_pretrained` / `from_config` / `save_pretrained`，也不用 `BaseOutput` 包装返回值（多返回值直接用元组或 `@dataclass(slots=True)`）。
- 模型类只管计算图，绝不碰磁盘路径和权重读取；权重读写统一交给 `CheckpointManager`。
- 模型子模块命名尽量对齐官方 `.safetensors` 键名（或传 `key_mapping`），做到零离线转换直读权重。
- 支持 `meta` 设备初始化：所有需要初始化的参数或派生 buffer 统一收敛在 `reset_parameters()` 或按设备懒加载。
- 迁写外部模型为纯 PyTorch 后，上线前必须在 FP32 下与参考实现做单步前向对齐（最大误差 `< 1e-5`）。

---

## 4. 分布式、混合精度与随机数

- **并行拓扑**：通过 `DistributedConfig(pp, dp_replicate, dp_shard, cp, tp, ep)` 配置，要求 `pp * dp_replicate * dp_shard * cp * tp == world_size` 且 `ep` 整除 `dp_shard * cp`。
- **数据分片**：DataLoader 一律按 `dist_mgr.dp_rank` / `dist_mgr.dp_size` 切分（不含 `cp` 维），保证同一 CP 组内各卡读同一条样本。
- **FSDP2 对称执行**：所有卡的 forward / backward 次数必须完全一致。验证集不能被 `dp_size` 整除时，用 `DataManager.build_val` 自动补齐尾批，并用 `valid_mask` 剔除填充样本，防止 NCCL 死锁。
- **混合精度二选一（不要混用打架）**：
  - **FSDP2 `MixedPrecisionPolicy` 主导**（推荐用于 H3 / MoE 等含 FP32 敏感层的模型）：设 `autocast_dtype=None`，靠 `FSDPConfig(param_dtype="bfloat16", keep_in_fp32_modules=..., cast_forward_inputs=False)` 控制精度，并在输入/输出层显式 `.to(weight.dtype)`。注意不要把输出直接进 `bf16` 层的 norm（如 `norm_q`、`norm_k`）加进 `keep_in_fp32_modules`，否则会报 dtype 冲突。
  - **`torch.autocast` 主导**：开启 `autocast_dtype="bfloat16"`，但噪声调度、RoPE 和最终 loss 计算必须显式 `.float()`。
- **随机数可复现**：训练期所有随机采样都必须显式传 `generator=self.rng`（种子 `seed + dp_rank`），禁止裸调全局 `torch.randn`；验证期用独立局部 `val_rng`，不污染训练流 RNG。

---

## 5. Checkpoint 与权重 I/O

- **DCP 训练断点**：原子写入（先写 `.step_XXXXXXX.tmp` 再 `rename`），按 `keep_latest` 自动清理旧目录；跨卡数续训时 DCP 自动重分片，RNG 长度变化时打印警告并重新派生种子继续训练。
- **大模型流式加载**：`CheckpointManager.load_weights` 在 rank 0 逐分片、按小批次（`load_batch_size`）读取并广播，避免 30B+ 模型撑爆 CPU 内存。
- **提取推理/热启动权重**：直接调 `CheckpointManager.load_dcp_weights(..., component=..., use_ema=...)`，不要在业务代码里手写 `dcp.load`。
- **产物目录**：训练日志与 checkpoint 统一输出到 `runs/<exp_id>/`（Git 忽略）。

---

## 6. 配置与命令行（CLI）

- 所有 Config 统一用 `@dataclass(kw_only=True, slots=True)`，用 Python 3.10+ 类型注解（`str | None`、`tuple[int, ...]`），集合默认值用不可变 `tuple`，嵌套 Config 用 `field(default_factory=...)`，合法性校验写在 `__post_init__` 里尽早报错。
- 命令行入口保持极简：`XxxTrainer(tyro.cli(XxxConfig)).train()`。
- 所有步数配置（`training.steps`、`lr_scheduler`、`checkpoint.interval`、`log_interval`、`validation.interval`）统一以 **Optimizer Update Step（`global_step`）** 为单位。

---

## 7. 代码风格、命名、测试与 Git

- **格式化与静态检查**：Python 3.10+，统一用 **Ruff**，行宽上限 `100` 字符。
- **什么时候写 `class`、什么时候写 `def`**：
  - 需要绑定配置/运行时上下文、持有状态或多次复用上下文的模块，封装成 `class`（如 `ModelManager`、`CheckpointManager`、`EMA`、`NoiseScheduler`），避免到处透传一长串参数；
  - 无状态的纯数学小变换（如 `shift_sigmas`、`sde_step_mean_std`、`compute_group_advantages`）、`@contextmanager` 语法糖、配置工厂函数和 CLI `main()` 直接用轻量 `def`。
- **命名清晰（见名知意）**：
  - 公开模块必须声明 `__all__`；
  - 所有变量、参数、函数名和类名都要一看就明白含义，禁止含糊占位名（如 `raw_groups`、`pair`、`data`、`item`、`rec`）和晦涩缩写（如 `old_lp`、`ref_vel`），直接写全称（如 `group_trajectories`、`group_rewards`、`old_log_prob`、`ref_velocity`、`GRPOSample`）；
  - 避免单字母魔术变量（仅局部张量算子里标注 shape 后允许用 `b, c, t, h, w`）。
- **日志与报错**：训练代码统一用 `self.logger.info / warning / error`，禁止裸 `print()`（独立推理/评测脚本除外）；遇到 `NaN/Inf`、并行度不匹配、缺权重 key 时立刻抛出明确异常（Fail-Fast）。
- **测试要求**：改动 `core/` 核心模块后必须跑通 `pytest --ignore=tests/test_gpu_distributed.py -v` 和 `ruff check core/ tests/`；`tests/` 中严禁写入私有路径或大模型权重。
- **Git 提交与安全红线**：
  - Commit 格式：`<type>: <summary>`（全小写前缀：`feat:` / `fix:` / `refactor:` / `trivial:` / `docs:` / `test:`）；
  - 严禁把任何机器 IP、私有挂载路径、个人目录或内部数据路径提交进仓库，本地启动脚本一律放进 `.gitignore` 忽略的 `scripts/`。

---

## 8. MoE / EP 与 RL 关键避坑清单

### 8.1 MoE 与专家并行（EP）
- 路由专家权重必须表示为 `ep_mesh` 上的 `DTensor`（`Shard(0)`），不要手写按 rank 截断的普通 `nn.Parameter`，这样 DCP 存盘和弹性续训零额外适配。
- 当 `expert_dp_shard > 1`（存在 `expert_fsdp_mesh`）时，EP 分发后必须通过 `self.experts(tokens, counts)` 触发 `nn.Module.__call__`，禁止绕过 `forward` 直接访问 `w1/w2/w3`，否则 FSDP2 的 AllGather hook 不会触发。
- `set_expert_parallel` 重建参数时必须保留 `orig.requires_grad`（避免把 LoRA 冻结的专家解冻）；Trainer 调用 `enable_*_parallel` 前要先解包 `PeftModel`。
- MoE `router` 必须放进 `keep_in_fp32_modules` 且关闭外层 `autocast`，防止 `bf16` 截断导致选错专家。

### 8.2 强化学习（Flow-GRPO / DiffusionNFT）
- **引擎与工具分离**：`GRPOTrainer` 与 `NFTTrainer` 只留薄两阶段循环（抽象方法只有 `_rollout_group` 和 `_compute_policy_loss`）；跨项目的 Flow-RL 采样、样本结构、SDE/KL 数学和优势归一化统一放进 `core/rl/`（`advantage.py`、`sde.py`、`rollout.py`）以纯函数调用。
- **零拷贝 Reference Policy**：用 `core.common.disable_lora_adapter(model)` 临时关掉 LoRA 分支算参考输出，不额外占一份大模型显存。
- **FSDP2 `no_grad` 状态清理**：Rollout 结束后必须调用 `reset_fsdp_forward_state(self.generator)` 再恢复 `.train()`（NFT 需在 `with self.ema.average_parameters(self.generator):` 内层 `finally` 中先 reshard 再 restore EMA）。
- **Flow-GRPO 数值与超参注意**：
  - KL 必须用闭式高斯解析解 `closed_form_gaussian_kl(mean, ref_mean, std)`；
  - 由于 `log_prob` 对 `(C, T, H, W)` 取均值，梯度量级落到 `~1e-8`，建议配 `optimizer.eps=1e-12`、`optimizer.weight_decay=1e-4`、`grpo.clip_eps=1e-4`、`grpo.kl_coef=0.004`，LoRA 学习率推荐 `3e-4`；`ppo_epochs=1` 时 `pg_loss ≈ 0` 属正常现象，重点看 `rl/reward_mean` 与 `rl/kl`。

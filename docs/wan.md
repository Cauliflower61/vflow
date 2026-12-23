# `example/wan/` Wan2.1 T2V 模块详解

`example/wan/` 适配了 **Wan2.1 T2V（1.3B 与 14B）** 的零 `diffusers` 纯 PyTorch 实现，覆盖 **Flow-Matching SFT**、**Flow-GRPO**、**DiffusionNFT** 以及多卡推理与 VideoReward 评测。

---

## 1. 噪声调度器

### `example/wan/noise_scheduler.py`
- **代码逻辑**：
  - 与 `example/lingbot_video/noise_scheduler.py` 逐行对齐：
  - `shift_sigmas(progress, shift)`：执行 `shift * p / (1 + (shift - 1) * p)` 流匹配时间扭曲。
  - `sample_logit_normal(batch_size, *, generator, device, mean, std)`：按样本独立采样 Logit-Normal 进度。
  - `WanNoiseScheduler`：支持 `"uniform"` 与 `"logit_normal"` 采样；`add_noise(clean, noise, sigmas) = (1 - s) * clean + s * noise`；`training_target(clean, noise) = noise - clean`；`timesteps(sigmas) = sigmas * num_train_timesteps`。
- **使用方法**：由 `WanSFTTrainer` 在 `_build_noise_scheduler` 中实例化调用。

---

## 2. `example/wan/config.py` 配置体系

- **代码逻辑**：与 `example/lingbot_video/config.py` 单文件结构逐项对齐，集中定义：
  - `WanModelConfig`：自动推导 `model_dir` / `checkpoint_path`，提供 `fp32_module_names() -> ("time_embedding", "time_projection")`。
  - `WanEncoderConfig`：UMT5 + WanVAE 路径（`model_dir` 及独立覆盖项 `vae_path` / `text_encoder_path` / `tokenizer_path`）、独立加载开关、`text_dtype` / `vae_dtype` 与解耦 FSDP 切分 `text_fsdp_shard_size`。
  - `WanDatasetConfig`：默认 `832×480`、`81` 帧、`16 fps`，校验 `num_frames == 4n + 1`、`height/width` 为 16 倍数。
  - `WanNoiseSchedulerConfig`：Flow-Matching 噪声调度参数（默认 `shift=8.0`、`uniform` / `logit_normal`）。
  - `WanSFTConfig`：平铺 `dataset` / `dataloader`；默认全量微调（`default_lora_config()` 预设 Wan 目标层，可通过 `--lora.enabled` 开启）；关闭外层 `autocast_dtype=None`，在 `__post_init__` 自动同步 `encoder.model_dir <-> generator.path` 与 `parallel.fsdp.keep_in_fp32_modules`。
  - `WanRLConfig` / `WanGRPOConfig` / `WanNFTConfig`：共享 LoRA、CFG（`guidance_scale`）、`num_inference_steps` 与 `WanRewardConfig`（VideoReward）；`WanGRPOConfig` 绑定 `GRPOConfig` 与 SDE/MixGRPO 参数，`WanNFTConfig` 绑定 `NFTConfig` 与默认开启的 EMA（`decay=0.9`）。
- **使用方法**：`WanSFTTrainer` 的默认 CLI 配置类。

---

## 3. 数据集与编码器

### `example/wan/dataset/video_dataset.py`
- **代码逻辑**：
  - 与 `example/lingbot_video/dataset/video_dataset.py` 逐行对齐：
  - `VideoDataset(config)`：按列读取 `.parquet`（文件或目录）、`.jsonl` 或 `.json`，返回 `{"video": uint8[3, T, H, W], "prompt": str}`；自动跳过过短或解码损坏的视频。
- **使用方法**：通过 `self.data_mgr.build_train(VideoDataset(self.config.dataset), self.config.dataloader)` 接入训练循环。

### `example/wan/encoder/encoder.py`
- **代码逻辑**：
  - `WanEncoder(config, *, device)`：加载冻结的 `UMT5EncoderModel`（多卡时通过解耦的 `_build_text_encoder_mesh` 按 `encoder.block` 施加 FSDP2 分片）和纯 PyTorch 零 `diffusers` `WanVAE`。
  - `encode_text(prompts)`：清洗 prompt、编码并把 padding 位置特征清零。
  - `encode_video(frames)` / `decode_video(latents)`：支持 `uint8 [0, 255]` 或 `float [0, 1]` 与标准化 FP32 Latent 双向转换。
- **使用方法**：在 `WanSFTTrainer._build_encoder` 中初始化，于 `_prepare_batch` 内无梯度调用。

---

## 4. `example/wan/model/` 模型实现

### `example/wan/model/dit.py`
- **代码逻辑**：
  - **纯 PyTorch 原生白盒 `WanDiT` 实现（零 `diffusers` 依赖）**：自动探测并按优先级分发 `FlashAttn3 -> FlashAttn2 -> SageAttention -> SDPA`（非 CUDA 自动回退 SDPA）。
  - 包含 3D 复数 RoPE（`precompute_freqs_cis_3d`）、`PatchEmbed`（3D Conv）、`DiTBlock`（FP32 AdaLN 调制 + 自注意力 + 文本交叉注意力 + FFN）和 `Head`，显式管理 FP32/BF16 边界。
  - `example/wan/model/__init__.py` 提供 `build_wan_dit(model_dir)` 读取结构参数实例化 `WanDiT`。

### `example/wan/model/vae.py`
- **代码逻辑**：纯 PyTorch 零 `diffusers` `WanVAE`（3D 因果卷积 + 分帧缓存解码），与官方 `AutoencoderKLWan` 数值误差 `0.00e+00`，同时被 `example/lingbot_video/` 直接复用。

---

## 5. `example/wan/trainer/`

### `example/wan/trainer/sft.py`
- **代码逻辑**：
  - `WanSFTTrainer(SFTTrainer)`：自动从 `config.json` 识别 1.3B / 14B，负责构建 `VideoDataset`、`WanEncoder`、`WanDiT`、`WanNoiseScheduler`；`_prepare_batch` 同时兼容离线 `latents/prompt_embeds` 与在线 `video/prompt`，`_train_one_step` 采样 `(B,)` 独立 `sigma`、加噪并计算速度场 MSE 损失。
- **使用方法**：
  ```bash
  torchrun --standalone --nproc_per_node=8 -m example.wan.trainer.sft \
      --generator.path /path/to/Wan2.1-T2V-1.3B \
      --dataset.path /path/to/data.parquet
  ```

### `example/wan/trainer/grpo.py`
- **代码逻辑**：
  - `WanGRPOTrainer(GRPOTrainer)`：单继承 `GRPOTrainer`，通过 `core.rl.rollout_flow_sde` 执行 MixGRPO / Flow-GRPO 逆向 SDE-ODE 采样并产出 `list[GRPOSample]`；`_compute_policy_loss` 结合 `sde_step_mean_std`、`gaussian_log_prob`、`closed_form_gaussian_kl` 与 `self.compute_grpo_loss(..., kl=kl)` 完成策略更新；支持在线 `VideoRewardModel` 打分。
- **使用方法**：
  ```bash
  torchrun --standalone --nproc_per_node=8 -m example.wan.trainer.grpo \
      --generator.path /path/to/Wan2.1-T2V-1.3B \
      --dataset.path /path/to/data.parquet \
      --reward.checkpoint-path /path/to/VideoReward \
      --grpo.group-size 4 --grpo.kl-coef 0.004
  ```

### `example/wan/trainer/nft.py`
- **代码逻辑**：
  - `WanNFTTrainer(NFTTrainer)`：单继承 `NFTTrainer`，在 EMA 旧策略下调用 `core.rl.rollout_flow_nft` 完成确定性 Euler ODE 采样、前向加噪与 `old_velocity` / `ref_velocity` 缓存并产出 `list[NFTSample]`；`_compute_policy_loss` 预测当前速度场并调用 `self.compute_nft_loss(...)`。
- **使用方法**：
  ```bash
  torchrun --standalone --nproc_per_node=8 -m example.wan.trainer.nft \
      --generator.path /path/to/Wan2.1-T2V-1.3B \
      --dataset.path /path/to/data.parquet \
      --reward.checkpoint-path /path/to/VideoReward \
      --nft.group-size 4 --nft.num-timesteps 2
  ```

---

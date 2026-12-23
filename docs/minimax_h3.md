# `example/minimax_h3/` MiniMax-H3 (31B) T2V SFT 模块详解

`example/minimax_h3/` 适配了 **31B MiniMax-H3** 的零 `diffusers` 纯 PyTorch **T2V Flow-Matching SFT** 训练（音频固定编码为静音并缓存复用），目录结构、数据集、配置与训练器风格与 `example/lingbot_video/`、`example/wan/` 完全对齐。

---

## 1. `example/minimax_h3/config.py` 配置体系

- `H3ModelConfig`：`path` / `checkpoint_path`、`attention_backend`、`dtype`，提供 `fp32_module_names() -> ("proj_in", "audio_proj_in", "time_embedder", "proj_out", "audio_proj_out")`。
- `H3EncoderConfig`：Qwen3-VL + Video/Audio VAE 路径（`model_dir` 及各组件独立覆盖路径）、独立加载开关、`text_dtype` 与解耦 FSDP 切分 `text_fsdp_shard_size`。
- `H3DatasetConfig`：默认 `832×480`、`73` 帧（`17n+5`）、`24 fps`，校验宽高为 32 倍数。
- `H3NoiseSchedulerConfig`：Flow-Matching 噪声调度（`video_shift=6.0`, `audio_shift=3.0`, `logit_normal` / `uniform`）。
- `H3SFTConfig`：平铺 `dataset` / `dataloader`；默认全量微调（`default_lora_config()` 预设 `enabled=False` 与 H3 目标层，加 `--lora.enabled` 开启）；关闭外层 `autocast_dtype=None`，默认 `prompt_dropout_prob=0.1`；`__post_init__` 双向同步 `encoder.model_dir <-> generator.path` 并自动写入 `parallel.fsdp.keep_in_fp32_modules`。

---

## 2. `example/minimax_h3/dataset/`、`encoder/` 与 `noise_scheduler.py`

- `dataset/video_dataset.py`：与 `lingbot_video` / `wan` 逐行对齐，读取 `.parquet` / `.jsonl` / `.json`，等比缩放中心裁剪返回 `{"video": uint8[3, T, H, W], "prompt": str}`，自动跳过过短或损坏视频。
- `encoder/encoder.py`：`MiniMaxH3Encoder(config, *, device)`，复用逐字一致的 `_build_text_encoder_mesh(device, config.text_fsdp_shard_size)` 对冻结 `Qwen3VLForConditionalGeneration` 施加解耦 FSDP2 分片，并加载纯 PyTorch `MiniMaxH3VideoVAE` 与 `MiniMaxH3AudioVAE`；提供 `encode_text`、`encode_video`、`encode_silence`。
- `noise_scheduler.py`：`H3NoiseScheduler` 分别按 `video_shift` / `audio_shift` 采样视频与音频噪声等级，速度目标为 `clean - noise`（`t = 1 - sigma`）。

---

## 3. `example/minimax_h3/model/`（零 `diffusers` 纯 PyTorch）

- `model/dit.py`：纯 PyTorch 白盒 `MiniMaxH3DiT`（前向误差 `0.0` 对齐官方实现），覆写 `_apply` 在 `meta` 物化后重算 FP32 RoPE；`_SwiGLU` 拆分为标准 `w_val` / `w_gate`（加载官方 safetensors 时由 `convert_pretrained_state_dict` 自动将 `*.ff.net.0.proj.*` 切分，支持 `strict=True`）；原生支持 **Ulysses Context Parallel (`enable_context_parallel`)** 与 **Colwise/Rowwise Tensor Parallel (`enable_tensor_parallel`)**（零额外通信），可与 FSDP2 正交组合（`num_attention_heads=56` 整除 `tp * cp`）。
- `model/vae.py` / `model/audio_vae.py`：纯 PyTorch `MiniMaxH3VideoVAE` 与 `MiniMaxH3AudioVAE`（均通过 `strict=True` 且 `0.0` 误差对齐）。
- `model/packing.py`：纯 T2V 序列打包（`patchify_video_latents`、`build_packed_sequence`、`build_t2v_inputs`）。
  - **拼接顺序**：`[ text (L) | audio (A) | video (V) ]`，总长 `S = L + A + V`。
  - **`MiniMaxH3PackedSequence` 字段**：
    - `sequence_length` (`int`)：总序列长度 `S`。
    - `position_ids` (`float64 [S, 3]`)：3D RoPE 坐标 `(t, h, w)`（Text 仅沿 `t` 递增；Audio `t` 从 `L` 起递增、左右声道 `w` 分别位于画面最左/最右列；Video `t` 按 `24/fps` 缩放，`(h, w)` 为宽高比归一化空间网格）。
    - `token_tags` (`int64 [S]`)：模态标签（`0 = video`、`1 = text`、`2 = audio`），用于索引 DiT 内部模态 AdaLN 表。
    - `text_indices` (`int64 [L]`) / `audio_indices` (`int64 [A]`) / `video_indices` (`int64 [V]`)：各模态在总序列中的 scatter / gather 下标。
  - **单样本行表约束**：与官方 `diffusers` 一致，H3 打包索引无 batch 维（仅支持 `batch_size = 1`），`patchify_video_latents` 输入 5D `[B, C, T, H, W]`、输出 2D 行表 `[B*N, C*pt*ph*pw]`。

---

## 4. `example/minimax_h3/trainer/sft.py`

- `MiniMaxH3SFTTrainer(SFTTrainer)`：与 `LingBotSFTTrainer` / `WanSFTTrainer` 结构一致，接入 `_apply_model_tensor_parallel` / `_apply_model_context_parallel`（支持 `--distributed.cp` / `--distributed.tp` + FSDP2 组合）；静音音频 Latent 仅在首步编码一次并缓存复用，训练期按 `prompt_dropout_prob` 做 CFG drop，对视频速度场计算 MSE 损失。
- 启动示例：
  ```bash
  PYTHONPATH=. python -m torch.distributed.run --standalone --nproc_per_node=8 \
      --module example.minimax_h3.trainer.sft \
      --generator.path /path/to/MiniMax-H3 \
      --dataset.path /path/to/data.parquet
  ```

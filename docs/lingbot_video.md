# `example/lingbot_video/` LingBot-Video MoE 30B-A3B 模块详解

> 返回总览：[README.md](../README.md)

`example/lingbot_video/` 是 `vflow` 面向 **LingBot-Video-MoE-30B-A3B**（48 层、128 路由专家、Top-8 分组 Sigmoid 路由 + 1 共享专家）与 **LingBot-Video-Dense-1.3B** 的**纯 PyTorch 零 `diffusers` 白盒实现**，完整示范了如何在 `vflow` 上组合 **EP + EDP + FSDP2 + Ulysses CP + TP**，以及如何接入 **Flow-Matching SFT** 与 **Flow-GRPO 强化学习**。

---

## 1. `example/lingbot_video/config.py`
- **代码逻辑**：
  - `LingBotModelConfig`：声明全部白盒结构超参（`depth`、`hidden_size`、`num_attention_heads`、`axes_dims`、`num_experts=128`、`num_experts_per_tok=8`、`n_group=4`、`topk_group=2`、`routed_scaling_factor=2.5`、`n_shared_experts=1`），提供 `is_moe_layer(layer_idx)`、`expert_module_names()`（枚举 `blocks.{i}.ffn.experts`）与 `fp32_module_names()`（枚举 `time_embedder`、`time_modulation`、`norm_out_modulation` 及全部 `blocks.{i}.ffn.router`）。
  - 预设工厂：`create_lingbot_30b_moe_config(...)`（30B-A3B MoE）与 `create_lingbot_1_3b_dense_config(...)`（1.3B Dense）。
  - `LingBotSFTConfig` / `LingBotGRPOConfig`：默认开启 `ep=8`、Dense `FSDP2`（`module_names=("blocks",)`）与激活检查点，**关闭外层 `autocast_dtype=None`**；`__post_init__` 自动填充 `parallel.fsdp.expert_module_names` 与 `parallel.fsdp.keep_in_fp32_modules`。

## 2. `example/lingbot_video/model/dit.py`
- **代码逻辑**：
  - **零 `diffusers` 依赖**，子模块命名与官方 13 分片 safetensors（977 个键）**1:1 精确对齐**，支持 `strict=True` 直读，与官方参考实现 FP32 数值误差 **`0.00e+00`**。
  - 核心组件：
    - `SinusoidalTimestepProjection` + `TimestepEmbedder`、`RotaryEmbedding3D`（复数 3D RoPE）、`TextEmbedder`。
    - `LingBotAttention`：原生接入 `ContextParallel`（`sequence_to_head` / `head_to_sequence`）与 `TensorParallel`（`to_q/k/v` Colwise + `to_out` Rowwise）。
    - `GroupTopKRouter` + `GroupedExperts` + `LingBotSparseMoE`：
      - 实现 DeepSeek-V3 风格的分组 Sigmoid 路由（选专家用 `scores + e_score_correction_bias`，加权用无偏 `scores`）；`padding_mask` 仅将 pad token 路由权重清零而不重复归一化（修正了官方参考实现在 `norm_topk_prob=False` 且带 `padding_mask` 时被强行归一化的问题）。
      - `set_expert_parallel(ep)` 将 3D 专家参数 `w1/w2/w3` 沿 `expert_dim=0` 切分为 `ep_mesh` 上的 `DTensor`（兼容 `meta` 零内存初始化）。
      - `_run_ep_experts(...)` 在 `ep.enabled` 时通过 `ep.all_to_all_equal` 交换专家计数、调用 `ep.all_to_all_varlen` 分发 Token、按本地专家重排计算后再 `all_to_all_varlen` 归位。
    - `LingBotVideoDiT`：提供 `enable_expert_parallel`、`enable_context_parallel`、`enable_tensor_parallel` 与 `reset_parameters()`；支持变长文本 padding（`make_joint_position_ids` 按 `text_len_max` 补齐）及 Ulysses CP 下的 `attention_mask`（全序列）与 `moe_padding_mask`（按序列维 shard）联动。
      - 注：`temb_input` / `temb6` 展开到全序列并展平为 `temb6_flat` 是为与官方 varlen/per-token 调制保持对齐而暂留；当前 per-sample `timestep (B,)` 场景下后续可直接改为 `time_modulation(t_emb).unsqueeze(1)` 广播以减少计算和显存开销。

## 3. `example/lingbot_video/dataset/video_dataset.py` & `encoder/encoder.py`
- **`LingBotVideoDataset`**：
  - 默认参数对齐 `832×480`、`24 fps`、`73` 帧（3.0 秒，强制校验宽高 16 倍数与帧数 `4n+1`），支持 `.parquet`（文件/目录）、`.json`、`.jsonl` 清单。
  - 使用 `decord` 按目标 FPS 采帧、等比缩放+中心裁剪，返回 `{"video": uint8[3, T, H, W], "prompt": str}`，与 `LingBotEncoder` 无缝对接。
- **`LingBotEncoder`**：
  - 提供零 `diffusers` 在线编码能力，支持按 `LingBotEncoderConfig.load_vae` / `load_text_encoder` 独立或同时加载：
    - **Video VAE**：直接复用 [example/wan/model/vae.py](../example/wan/model/vae.py) 的纯 PyTorch `WanVAE`（`AutoencoderKLWan` 同构、权重 1:1 兼容），提供 `encode_video`（支持 `uint8 [0,255]` / `float [0,1]`，自动做 `latents_mean` / `latents_std` 归一化）与 `decode_video`。
    - **Text Encoder**：加载 `Qwen3VLForConditionalGeneration` + `AutoProcessor`，通过 `_build_text_encoder_mesh` 将全局 `world_size` 独立折成 1D/2D `(dp_replicate, dp_shard)`（与 DiT 的 5D `fsdp_mesh` 解耦，默认 `text_fsdp_shard_size=0` 按机内卡数切分），严格对齐官方 `PROMPT_TEMPLATE`、system prefix crop 与 `hidden_state_skip_layer` 提取逻辑，返回 `(prompt_embeds, prompt_mask)`。

## 4. `example/lingbot_video/trainer/sft.py` & `grpo.py`
- **`LingBotSFTTrainer(SFTTrainer)`**：
  - 继承 `core.trainer.SFTTrainer`，通过 `_build_dit` / `_build_encoder` / `_build_noise_scheduler`（`LingBotNoiseScheduler`，支持 `logit_normal` / `uniform` + `shift`）与 `_apply_model_{expert,tensor,context}_parallel` 钩子自动完成 `EP -> TP -> CP -> AC -> FSDP2 -> 物化 -> 流式加载` 装配，执行 shifted Flow Matching 速度预测训练；通过 `--dataset.path` + `--encoder.model-dir` 使用 `LingBotVideoDataset` 在线解码与编码。
  - 启动示例：
    ```bash
    torchrun --standalone --nproc_per_node=8 -m example.lingbot_video.trainer.sft \
        --generator.checkpoint-path /path/to/lingbot-video-moe-30b-a3b/transformer \
        --distributed.ep 8 --training.steps 1000
    ```
- **`LingBotGRPOTrainer(GRPOTrainer)`**：
  - 单继承 `GRPOTrainer`，通过 `core.rl.rollout_flow_sde` 执行带 Tweedie score 修正的 MixGRPO / Flow-GRPO 逆向 SDE-ODE 采样（支持 CFG 与可选 `ref_velocity` 缓存）并产出 `list[GRPOSample]`；`_score_reward` 支持对接 `VideoRewardModel`（`example/lingbot_video/reward/video_reward.py`，加载官方 `KwaiVGI/VideoReward` 权重自动合并 LoRA，直接对 `encoder.decode_video(x)` 输出打 `VQ / MQ / TA` 三维分）；`_compute_policy_loss` 结合 `sde_step_mean_std`、`gaussian_log_prob`、`closed_form_gaussian_kl` 与 `self.compute_grpo_loss(..., kl=kl)` 完成策略优化。
  - 启动示例：
    ```bash
    torchrun --standalone --nproc_per_node=8 -m example.lingbot_video.trainer.grpo \
        --encoder.model-dir /path/to/lingbot-video-moe-30b-a3b \
        --dataset.path /path/to/video_dataset/train \
        --reward.checkpoint-path /path/to/VideoReward \
        --guidance-scale 5.0 --distributed.ep 8 --grpo.group-size 4 --grpo.kl-coef 0.02
    ```

---

## 5. 踩坑与经验记录（Pitfalls）
1. **MoE `router` 精度与外层 `autocast` 陷阱**：
   - `blocks.{i}.ffn.router`（含 `weight` 与 `e_score_correction_bias`）一旦被转成 `bf16`，单层 `block 0` 就会因选错专家产生高达 `3.445` 的数值误差，而保持 `fp32` 后与官方实现误差为 `0.0`。
   - 外层套 `autocast(bfloat16)` 还会把 `time_embedder`、`time_modulation` 和 `LingBotBlock` 的 AdaLN 调制强行降成 `bf16`。
   - **解法**：通过 `LingBotModelConfig.fp32_module_names()` 把全部 MoE `router` 纳入 `keep_in_fp32_modules`，训练与推理统一关闭外层 `autocast`（`autocast_dtype=None`），在 `patch_embedder` / `text_embedder` / `attn` / `ffn` / `proj_out` 边界显式 `.to(weight.dtype)`。
2. **`FSDPConfig.keep_in_fp32_modules` 的 `cast_forward_inputs=True` 约束**：
   - `core/distributed/fsdp.py` 给 `keep_in_fp32_modules` 统一设置了 `cast_forward_inputs=True`。因此**不能**把 `norm_q`、`norm_k`、`text_embedder.norm` 直接塞进 `keep_in_fp32_modules`，否则其输出会变成 `fp32` 导致后续 `bf16` SDPA / Linear 报 dtype 冲突；而 `router`、`time_embedder`、`time_modulation`、`norm_out_modulation` 本身就是 FP32 边界，可安全加入。
3. **30B 基模 Prompt 格式 OOD 与官方采样超参**：
   - LingBot-Video 30B-A3B 基模只在**结构化 JSON caption** 上训练，直接喂普通自然语言 prompt 会严重 OOD（输出块状/过曝噪声，连官方 `LingBotVideoPipeline` 同样如此）；1.3B Dense 对纯文本相对宽容。
   - **解法**：评测基模原生能力使用官方 `prompt.json`（`infer.py` 已支持自动解析 `.json`），并对齐官方推理默认参数 `guidance_scale=3.0`、`flow_shift=3.0`、`vae_dtype="float32"`。
4. **FSDP2 + EDP（`EDP > 1`）必须经由 `nn.Module.__call__` 触发 AllGather**：
   - 当 `EP < world_size`（存在 `expert_fsdp_mesh`）时，EP 分发后必须调用 `self.experts(tokens, counts)`，绝不能绕过 `GroupedExperts.forward` 直接访问 `self.experts.w1/w2/w3`，否则 FSDP2 的 `pre_forward` AllGather hook 不会触发，导致只拿到分片切片并报 `IndexError`。
5. **LoRA 与 EP / `PeftModel` 组合**：
   - `LingBotSparseMoE.set_expert_parallel` 重建分片 `nn.Parameter` 时必须保留 `orig.requires_grad`（否则会把 LoRA 冻结的 27B 专家静默解冻）；Trainer 调用 `enable_*_parallel` 前需先 `_unwrap_dit(model)` 解包 `PeftModel`。
6. **评测视频编码格式**：
   - `cv2.VideoWriter("mp4v")` 导出的 MPEG-4 视频在 VSCode / 浏览器中无法直接预览；`infer.py` 已改为优先调用 `ffmpeg -c:v libx264 -pix_fmt yuv420p -movflags +faststart`。

---

## 6. MoE 负载均衡偏置（`e_score_correction_bias`）说明

- `GroupTopKRouter.e_score_correction_bias` 是 DeepSeek-V3 无辅助损失负载均衡（Aux-Loss-Free Load Balancing）使用的非可微 `persistent` buffer，优化器不会对其做梯度更新。
- 当前实现仅加载预训练权重中的偏置值、训练期不主动更新，在 **LoRA 微调 / Flow-GRPO（路由器冻结）** 及 **短步数 SFT** 场景下可直接使用。
- 若后续开展**长步数全量 SFT 或继续预训练**并观测到专家负载严重偏斜（EP 木桶效应或单卡 OOM），建议在每步优化后跨卡统计各专家有效 token 数 `counts`，按 `e_score_correction_bias += gamma * sign(counts.mean() - counts)`（如 `gamma = 1e-3`）原地微调（DCP 会自动保存和恢复该 `persistent` buffer）。
# Wan2.1-T2V 微调

从仓库根目录运行。`--generator.path` 指向本地的 ModelScope 原版 Wan2.1-T2V 权重目录。训练入口从 `config.json` 读取 DiT 结构，并按权重索引加载分片。`--encoder.path` 指向包含 `vae/`、`text_encoder/` 和 `tokenizer/` 的目录。[ModelScope 1.3B 权重](https://www.modelscope.cn/models/Wan-AI/Wan2.1-T2V-1.3B) · [ModelScope 14B 权重](https://www.modelscope.cn/models/Wan-AI/Wan2.1-T2V-14B)

准备 JSON 数组或 Parquet 清单。每条记录包含 `video_path` 和 `text`，相对视频路径以清单所在目录为基准。可用 `caption_start`、`caption_end` 和 `src_fps` 选择字幕对应的源视频帧区间，结束帧为开区间。读取视频需要 `decord`，读取 Parquet 需要 `pyarrow`。

```json
[
  {"video_path": "clips/0001.mp4", "text": "A dog runs along a beach."}
]
```

## 1.3B LoRA 微调

```bash
torchrun --standalone --nproc-per-node=2 -m example.wan.trainer.finetune.sft \
    --generator.path /path/to/Wan2.1-T2V-1.3B \
    --encoder.path /path/to/Wan2.1-T2V-1.3B-Diffusers \
    --data.dataset.path /path/to/videos.json \
    --data.dataset.num-frames 81 --data.dataset.fps 16 \
    --data.dataset.height 480 --data.dataset.width 832 \
    --training.steps 10000 \
    --logging.log-dir runs/wan_sft/logs \
    --checkpoint.directory runs/wan_sft/checkpoints
```

## 14B 全量微调

14B 入口复用同一个 trainer，自动加载 14B 的 DiT 结构。默认训练输入为 832×480、81 帧、17 FPS，时间步使用 logit-normal 采样（均值 0，标准差 1，shift 5.0）。

```bash
PYTORCH_ALLOC_CONF=expandable_segments:True \
torchrun --standalone --nproc-per-node=8 -m example.wan.trainer.finetune.sft_14b \
    --generator.path /path/to/Wan2.1-T2V-14B \
    --encoder.path /path/to/Wan2.1-T2V-14B-Diffusers \
    --data.dataset.path /path/to/videos.parquet \
    --lora.no-enabled --optimizer.lr 1e-5 --training.steps 10000 \
    --logging.log-dir runs/wan_14b_sft/logs \
    --checkpoint.directory runs/wan_14b_sft/checkpoints
```

两种入口默认训练 DiT 的 LoRA，冻结 VAE 和 UMT5。全量微调使用 `--lora.no-enabled`。1.3B 单卡训练可用 `python -m example.wan.trainer.finetune.sft` 启动。恢复时沿用原训练配置和 checkpoint 目录，并加 `--checkpoint.resume latest`。

训练帧数须为 `4n + 1`，宽和高须为 16 的倍数。视频按目标帧率取样、等比缩放后中心裁剪。小样本清单不足一个全局 batch 时，可加 `--data.dataloader.no-drop-last`。

## 14B DWD 时间步

当前沿用 `WanDiT` 的 `[B, F]` timestep 输入，其中 `F` 是 latent 帧数。时间步先展开到 `N` 个 DiT token，再投影成 `[B, N, 6, 5120]`。以 `B=1`、81 帧、832×480 为例，`N = 21 × 30 × 52 = 32,760`，单个 BF16 `t_mod` 张量约占 1.87 GiB。

作者的 Wan2.1 每个视频传入一个 timestep，投影成 `[B, 6, 5120]` 后在 block 内广播。同一视频各帧共用一个 timestep 时，当前实现会重复计算并保存相同的调制值。[LakonLab 的 Wan 时间投影](https://github.com/Lakonik/LakonLab/blob/2ee2b334374ec91b7cee371a85a524bf4ba644d3/lakonlab/models/architectures/diffusers/wan.py#L361-L415)

## 14B DWD 像素头初始化

用冻结 Wan2.1 DiT 在低噪声输入上的末层 token 回归原始视频的归一化 Oklab 像素。首帧和后续帧分别累加正规方程，各自联合求解线性层权重和 bias。默认采样最多 10,000 条视频，输入为 832×480、81 帧、17 FPS，每条视频从 `[0.02, 0.10]` 均匀采样一个 `t_pix`，再应用 shift 7.0。[DWD 论文附录](https://arxiv.org/html/2611.22287v1#A1)

```bash
torchrun --standalone --nproc-per-node=8 -m example.wan.trainer.dwd.init \
    --generator.path /path/to/Wan2.1-T2V-14B \
    --encoder.path /path/to/Wan2.1-T2V-14B-Diffusers \
    --data.dataset.path /path/to/videos.parquet \
    --output runs/wan14b_dwd/pixel_head.safetensors
```

每张卡处理不同的视频，最后汇总正规方程。构建 `WanDWD` 后，可将导出的权重加载到像素头。

```python
from safetensors.torch import load_file

dwd.student.pixel_head.load_state_dict(load_file("runs/wan14b_dwd/pixel_head.safetensors"))
```

## 14B DWD 训练

在同一批视频上分别采样 `t_traj` 和 `t_pix`，使用 shift 7.0。轨迹分支以冻结 Wan 的 velocity 为目标，像素分支在 RGB 上计算 L1 和 LPIPS。两路分别反传，合并梯度后更新一次。冻结前 32 层和 teacher，训练 student 后 8 层、复制的时间模块、去噪头和像素头。像素头的学习率是其他参数的 5 倍。[DWD 论文 §3.3 和附录 A.2](https://arxiv.org/html/2611.22287v1#S3.SS3)

```bash
PYTORCH_ALLOC_CONF=expandable_segments:True \
torchrun --standalone --nproc-per-node=8 -m example.wan.trainer.dwd.train \
    --generator.path /path/to/Wan2.1-T2V-14B \
    --encoder.path /path/to/Wan2.1-T2V-14B-Diffusers \
    --data.dataset.path /path/to/videos.parquet \
    --pixel-head-path runs/wan14b_dwd/pixel_head.safetensors \
    --logging.log-dir runs/wan14b_dwd/logs \
    --checkpoint.directory runs/wan14b_dwd/checkpoints
```

默认训练 40,000 步，固定 832×480、81 帧、17 FPS。8 卡每卡 1 条视频，梯度累积 4 次，每次更新的全局 batch 为 32，对应论文的 480p、81 帧档。学习率从 0 线性 warmup 100 步，之后保持不变。

默认使用轨迹 MSE、RGB L1 和 VGG LPIPS。断点保存 student、优化器和 EMA。恢复时继续提供原版 DiT 权重和同一个 checkpoint 目录，并加 `--checkpoint.resume latest`，像素头随 student 从断点恢复。

### 从 9k 开一支 GAN 对照

四台训练节点各执行一次。托管任务可以用平台提供的 `VC_MASTER_HOSTS`。这次 GAN 分支有独立的输出目录，DINO 权重放在该目录的 `models/dino-vits8` 下。

```bash
gan_run_dir="$PWD/runs/wan14b_dwd_480p_81f_17fps_4n8g_gan_from_9k"
WAN_DWD_RESUME_FROM="$PWD/runs/wan14b_dwd_480p_81f_17fps_4n8g/checkpoints/step_0009000" \
WAN_DWD_RUN_DIR="$gan_run_dir" \
bash scripts/wan/train_dwd_four_nodes.sh \
  --gan.enabled --gan.warmup-steps 450 --training.steps 18000 \
  --gan.backbone-path "$gan_run_dir/models/dino-vits8"
```

从 9k 断点恢复 student 后，判别器默认预热 450 步（9001–9450），这期间 student 继续按原损失更新。第 9451 步起，在像素分支加入对抗损失，用 RGB 输出处的梯度范数比配权。判别器用冻结的 DINO ViT-S/8 逐帧提特征，时间卷积对每个空间 token 的连续帧打分。每条视频默认取两个 256×256 的 8 连帧裁块。DINO 权重默认从 Hugging Face 缓存或下载，也可以用 `--gan.backbone-path` 指定本地 ViT-S/8 目录。[DWD 论文附录 A.2](https://arxiv.org/html/2611.22287v2#A1.SS2)

GAN 断点同时保存判别器打分头、其优化器和生成器对抗损失的起始步。用相同分支目录重启时，四机脚本自动选取已保存的最新断点。

## 14B DWD 推理

推理加载原版 DiT 和训练断点里的 student，默认用 EMA，可以用 `--no-use-ema` 读取普通模型权重。`--checkpoint` 可指定某一步的目录，或传 `checkpoints/` 选择最新已保存的步骤。

```bash
python -m example.wan.infer.dwd \
    --generator.path /data/models/Wan2.1-T2V-14B \
    --encoder.path /data/models/Wan2.1-T2V-14B-Diffusers \
    --checkpoint runs/wan14b_dwd_480p_81f_17fps/checkpoints \
    --prompt "A woman turns a blue ceramic cup in a sunlit pottery studio." \
    --output runs/wan14b_dwd_480p_81f_17fps/preview.mp4
```

默认输出 832×480、81 帧、17 FPS。使用 50 步的 Wan UniPC 网格、shift 7.0、CFG 5.0，采样到 `sigma=0.30` 后用正向提示词做一次像素预测，直接写出 RGB 视频。导出需要 `ffmpeg`。[DWD 论文附录 A.3](https://arxiv.org/html/2611.22287v1#A1.SS3)

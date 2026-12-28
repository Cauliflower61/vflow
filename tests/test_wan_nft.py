import json

import pytest
import torch
import tyro
from safetensors.torch import save_file

from core.config import EMAConfig
from example.wan.config import WanDatasetConfig, WanGRPOConfig, WanModelConfig, WanNFTConfig
from example.wan.model import build_wan_dit
from example.wan.trainer import WanGRPOTrainer, WanNFTTrainer


def test_wan_nft_cli():
    cfg = tyro.cli(WanNFTConfig, args=["--nft.num-timesteps", "3", "--num-inference-steps", "4"])
    assert cfg.nft.num_timesteps == 3 and cfg.num_inference_steps == 4
    assert cfg.ema.enabled and cfg.lora.enabled
    with pytest.raises(ValueError, match="EMA"):
        WanNFTConfig(ema=EMAConfig(enabled=False))


@pytest.mark.parametrize("trainer_cls", [WanNFTTrainer, WanGRPOTrainer])
def test_wan_policy_update(tmp_path, trainer_cls):
    # Exercise the real WanDiT, weight loader, CFG and LoRA without external encoders.
    model_config = dict(
        dim=48,
        in_dim=16,
        out_dim=16,
        ffn_dim=64,
        text_dim=8,
        freq_dim=16,
        eps=1e-6,
        num_heads=2,
        num_layers=1,
    )
    (tmp_path / "config.json").write_text(json.dumps(model_config))
    model = build_wan_dit(tmp_path)
    save_file(model.state_dict(), tmp_path / "model.safetensors")
    config_cls = WanNFTConfig if trainer_cls is WanNFTTrainer else WanGRPOConfig
    cfg = config_cls(generator=WanModelConfig(path=str(tmp_path)), num_inference_steps=2)
    cfg.encoder.load_text_encoder = cfg.encoder.load_vae = False
    cfg.training.steps = cfg.training.grad_accum_steps = 1
    cfg.lr_scheduler.warmup_steps = cfg.lr_scheduler.decay_steps = 0
    cfg.parallel.fsdp.enabled = cfg.parallel.activation_checkpoint.enabled = False
    cfg.logging.log_dir = str(tmp_path / "logs")
    cfg.logging.use_tensorboard = cfg.checkpoint.save_enabled = False
    cfg.dataloader.num_workers = 0
    if trainer_cls is WanNFTTrainer:
        cfg.nft.group_size = cfg.nft.num_timesteps = 2
        cfg.nft.ref_coef = 0.01
    else:
        cfg.grpo.group_size = 2
    dataset = [{"latents": torch.zeros(16, 2, 4, 4), "prompt_embeds": torch.ones(4, 8)}]
    trainer = trainer_cls(cfg, dataset=dataset)._setup()
    trainer._data_iterator = iter(trainer.dataloader)
    params = [p for p in trainer.generator.parameters() if p.requires_grad]
    before = [p.detach().clone() for p in params]
    metrics = trainer._train_step()
    assert trainer.num_consumed_batches == 1
    assert torch.isfinite(torch.tensor(metrics["loss"]))
    assert any(not torch.equal(a, b) for a, b in zip(before, params, strict=True))
    if trainer_cls is WanNFTTrainer:
        assert metrics["rl/reward_std"] > 0
        assert metrics["nft/ref_mse"] == 0
        assert trainer.ema.num_updates == 1
    trainer.logger.close()


def test_wan_nft_online_rollout(monkeypatch):
    from types import SimpleNamespace

    from example.wan.noise_scheduler import WanNoiseScheduler

    cfg = WanNFTConfig(
        dataset=WanDatasetConfig(height=16, width=16, num_frames=5),
        num_inference_steps=2,
    )
    cfg.nft.group_size = 2
    cfg.noise_scheduler.shift = 3
    trainer = WanNFTTrainer(cfg)
    trainer.dist_mgr = SimpleNamespace(device=torch.device("cpu"))
    trainer.rng = torch.Generator().manual_seed(17)
    trainer.noise_scheduler = WanNoiseScheduler(cfg.noise_scheduler)
    trainer.encoder = SimpleNamespace(vae=object(), decode_video=lambda x: x[:, :3])
    times = []
    guidance_scales = []

    def predict(x, timestep, prompt_embeds, *, neg_prompt_embeds, guidance_scale=None):
        times.append(timestep.item())
        guidance_scales.append(guidance_scale)
        return torch.ones_like(x)

    def score(videos, prompts, *, source_fps):
        assert prompts == ["horse"] and source_fps == cfg.dataset.fps
        assert videos.shape == (1, 3, 2, 2, 2)
        return videos.mean().view(1), {"reward/vq": videos.mean()}

    monkeypatch.setattr(trainer, "_wan_velocity", predict)
    trainer.reward_model = SimpleNamespace(score=score)
    batch = trainer._prepare_batch({"prompt": ["horse"], "prompt_embeds": torch.ones(1, 4, 8)})
    samples, rewards, metrics = trainer._rollout_group(batch)
    # 2 candidates x (2 Euler steps + 1 re-noise old_velocity step) = 6 velocity calls.
    assert len(times) == 6
    assert times[0:2] == [1000, 750] and times[3:5] == [1000, 750]
    assert guidance_scales == [None, None, 1.0, None, None, 1.0]
    rng = torch.Generator().manual_seed(17)
    for sample in samples:
        initial = torch.randn(batch["latent_shape"], generator=rng)
        torch.testing.assert_close(sample.clean, initial - 1)
        # Advance rng identically to sample_sigmas + randn(noise) in rollout_flow_nft.
        trainer.noise_scheduler.sample_sigmas(1, generator=rng, device=torch.device("cpu"))
        torch.randn(batch["latent_shape"], generator=rng)
    torch.testing.assert_close(rewards.mean(), metrics["reward/vq"])

from dataclasses import dataclass, field
from pathlib import Path

import pytest
import torch
from torch import nn

from core.common import EMA, LoRAManager
from core.config import (
    CheckpointConfig,
    DataLoaderConfig,
    DistributedConfig,
    LoggingConfig,
    LoRAConfig,
    NFTConfig,
    TrainingConfig,
)
from core.rl import NFTSample
from core.trainer import NFTTrainer


@dataclass
class Config:
    nft: NFTConfig = field(default_factory=lambda: NFTConfig(group_size=2, num_timesteps=2))
    training: TrainingConfig = field(
        default_factory=lambda: TrainingConfig(steps=2, grad_accum_steps=2, autocast_dtype=None)
    )
    distributed: DistributedConfig = field(default_factory=DistributedConfig)
    checkpoint: CheckpointConfig = field(default_factory=lambda: CheckpointConfig(interval=1))
    logging: LoggingConfig = field(default_factory=lambda: LoggingConfig(use_tensorboard=False))


class TinyNFT(NFTTrainer):
    def _build_dataloader(self):
        self.dataloader = self.data_mgr.build_train(
            torch.arange(32).float().view(16, 2) / 32,
            DataLoaderConfig(batch_size=2, num_workers=0),
        )

    def _setup_components(self):
        self.generator = nn.Linear(2, 2, bias=False).to(self.dist_mgr.device)
        self.optimizer = torch.optim.AdamW(self.generator.parameters(), lr=0.01)
        self.ema = EMA(self.generator, decay=0.5)
        self._load_resume()

    def _rollout_group(self, batch):
        assert not self.generator.training and not torch.is_grad_enabled()
        torch.testing.assert_close(self.generator.weight, self.ema.ema_params["weight"])
        output = self.generator(batch.to(self.dist_mgr.device))
        candidates = [output, output + 1]
        raw_rewards = output.new_tensor([1.0, -1.0])
        samples: list[NFTSample] = []
        rewards: list[torch.Tensor] = []
        for clean, reward in zip(candidates, raw_rewards, strict=True):
            for _ in range(self.config.nft.num_timesteps):
                sigma = 1.0 - torch.rand(clean.shape[0], device=clean.device, generator=self.rng)
                sigma_view = sigma.view(-1, 1)
                noise = torch.randn(clean.shape, device=clean.device, generator=self.rng)
                noisy = torch.lerp(clean.float(), noise, sigma_view)
                samples.append(
                    NFTSample(
                        batch=batch,
                        clean=clean.detach(),
                        noisy=noisy,
                        sigma=sigma,
                        old_velocity=self.generator(noisy).detach(),
                        reward=reward.detach(),
                    )
                )
                rewards.append(reward)
        return samples, torch.stack(rewards), {}

    def _compute_policy_loss(self, sample: NFTSample, advantage: torch.Tensor):
        assert self.generator.training and torch.is_grad_enabled()
        velocity = self.generator(sample.noisy)
        return self.compute_nft_loss(
            clean=sample.clean,
            noisy=sample.noisy,
            sigma=sample.sigma,
            velocity=velocity,
            old_velocity=sample.old_velocity,
            advantage=advantage,
            reference=sample.ref_velocity,
        )


def test_nft_gradient_and_reference():
    cfg = Config(nft=NFTConfig(beta=0.5, adv_clip=1, ref_coef=0.25))
    trainer = TinyNFT(cfg)
    clean = torch.zeros(3, 2)
    noisy = torch.ones_like(clean)
    velocity = torch.zeros_like(clean, requires_grad=True)
    old = torch.zeros_like(clean, requires_grad=True)
    ref = torch.ones_like(clean, requires_grad=True)
    loss, metrics = trainer.compute_nft_loss(
        clean, noisy, torch.ones(3), velocity, old, torch.tensor([3, -3, 0]), ref
    )
    loss.backward()
    torch.testing.assert_close(loss, torch.tensor(2.25))
    torch.testing.assert_close(metrics["nft/ref_mse"], torch.tensor(1.0))
    expected = torch.tensor([-2.5, 1.5, -0.5]).view(3, 1).expand_as(clean) / 6
    torch.testing.assert_close(velocity.grad, expected)
    assert old.grad is None and ref.grad is None


def test_nft_resume(tmp_path: Path, monkeypatch):
    cfg = Config()
    cfg.logging.log_dir = str(tmp_path / "logs")
    cfg.checkpoint.directory = str(tmp_path / "ckpts")
    full = TinyNFT(cfg).train()
    cfg.checkpoint.resume = str(tmp_path / "ckpts" / "step_0000001")
    cfg.checkpoint.directory = str(tmp_path / "resumed")
    resumed = TinyNFT(cfg).train()
    assert resumed.global_step == resumed.ema.num_updates == 2
    assert resumed.num_consumed_batches == 4
    torch.testing.assert_close(resumed.generator.state_dict(), full.generator.state_dict())
    torch.testing.assert_close(resumed.ema.state_dict(), full.ema.state_dict())
    torch.testing.assert_close(resumed.optimizer.state_dict(), full.optimizer.state_dict())
    assert torch.equal(resumed.rng.get_state(), full.rng.get_state())

    original = resumed.generator.weight.detach().clone()

    def fail_rollout(batch):
        assert not resumed.generator.training and not torch.is_grad_enabled()
        torch.testing.assert_close(resumed.generator.weight, resumed.ema.ema_params["weight"])
        raise RuntimeError("rollout failed")

    monkeypatch.setattr(resumed, "_rollout_group", fail_rollout)
    monkeypatch.setattr(resumed, "next_batch", lambda: None)
    with pytest.raises(RuntimeError, match="rollout failed"):
        resumed._train_step()
    assert resumed.generator.training and resumed.ema.temp_params is None
    torch.testing.assert_close(resumed.generator.weight, original)


@pytest.mark.parametrize("kwargs", [{"beta": 0}, {"adv_clip": -1}, {"num_timesteps": 0}])
def test_invalid_nft_config(kwargs):
    with pytest.raises(ValueError):
        NFTConfig(**kwargs)


def test_nft_adaptive_weights_per_sample():
    cfg = Config(nft=NFTConfig(beta=0.25, adv_clip=2))
    trainer = TinyNFT(cfg)
    clean = torch.zeros(2, 1, 2)
    noisy = torch.tensor([[[1.0, 3.0]], [[-2.0, 4.0]]])
    time = torch.tensor([0.5, 1.0])
    old = torch.ones_like(clean)
    current = torch.full_like(clean, 3.0, requires_grad=True)
    loss, _ = trainer.compute_nft_loss(clean, noisy, time, current, old, torch.tensor([2, -2]))
    # First sample selects v+ = 1.5, second selects v- = 0.5.
    first = (0.25**2 + 2.25**2) / 2 / 1.25
    second = (2.5**2 + 3.5**2) / 2 / 3
    torch.testing.assert_close(loss, torch.tensor((first + second) * 4))


def test_nft_lora_reference():
    cfg = Config(nft=NFTConfig(ref_coef=0.1))
    cfg.lora = LoRAConfig(enabled=True, rank=1, alpha=1, target_modules=("0",))
    trainer = TinyNFT(cfg)
    model = nn.Sequential(nn.Linear(2, 2, bias=False))
    inputs = torch.ones(1, 2)
    base = model(inputs).detach()
    trainer.generator = LoRAManager(cfg.lora).apply(model).eval()
    with torch.no_grad():
        for param in trainer.generator.parameters():
            if param.requires_grad:
                param.fill_(1)
        active = trainer.generator(inputs)
        assert not torch.allclose(active, base)
        with trainer.reference_policy_context():
            torch.testing.assert_close(trainer.generator(inputs), base)
        torch.testing.assert_close(trainer.generator(inputs), active)


def test_nft_group_advantages():
    rewards = torch.tensor([[1.0, 3.0], [5.0, 5.0]], requires_grad=True)
    advantages = NFTTrainer.compute_group_advantages(rewards)
    assert not advantages.requires_grad
    torch.testing.assert_close(advantages, torch.tensor([-1.0, 1.0, 0.0, 0.0]))

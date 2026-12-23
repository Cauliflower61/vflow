from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

from peft import LoraConfig as PeftLoRAConfig
from peft import get_peft_model
from peft.tuners.lora import LoraLayer
from torch import nn
from torch.distributed.checkpoint.state_dict import get_model_state_dict

from core.config import LoRAConfig


class LoRAManager:
    """Manage PEFT LoRA injection, meta-device reset, extra trainable heads, and key mapping."""

    def __init__(self, config: LoRAConfig) -> None:
        self.config = config

    @property
    def enabled(self) -> bool:
        return self.config.enabled

    def apply(self, model: nn.Module) -> nn.Module:
        if not self.config.enabled:
            return model
        peft_config = PeftLoRAConfig(
            r=self.config.rank,
            lora_alpha=self.config.alpha,
            lora_dropout=self.config.dropout,
            target_modules=(
                self.config.target_modules
                if isinstance(self.config.target_modules, str)
                else list(self.config.target_modules)
            ),
            bias="none",
        )
        wrapped = get_peft_model(model, peft_config)
        if self.config.extra_trainable_modules:
            self._unfreeze_extra_modules(wrapped, self.config.extra_trainable_modules)
        return wrapped

    @staticmethod
    def _unfreeze_extra_modules(model: nn.Module, targets: tuple[str, ...]) -> None:
        matched: set[str] = set()
        for name, module in model.named_modules():
            clean = name.removeprefix("base_model.model.")
            for target in targets:
                if clean == target or clean.endswith(f".{target}"):
                    module.requires_grad_(True)
                    matched.add(target)
        for name, param in model.named_parameters():
            clean = name.removeprefix("base_model.model.")
            for target in targets:
                if clean == target or clean.endswith(f".{target}"):
                    param.requires_grad_(True)
                    matched.add(target)
        missing = sorted(set(targets) - matched)
        if missing:
            raise ValueError(f"extra_trainable_modules not found in model: {missing}")

    @staticmethod
    def reset_parameters(model: nn.Module) -> None:
        """Initialize LoRA adapter weights after materializing a meta model."""
        for module in model.modules():
            if isinstance(module, LoraLayer):
                for adapter_name in module.lora_A:
                    module.reset_lora_parameters(adapter_name, init_lora_weights=True)

    @staticmethod
    def base_key_mapping(model: nn.Module) -> dict[str, str]:
        """Map plain base-weight names to canonical names in a PEFT LoRA model."""
        return {
            name.removeprefix("base_model.model.").replace("base_layer.", ""): name
            for name in get_model_state_dict(model)
            if "lora_" not in name
        }


@contextmanager
def disable_lora_adapter(model: nn.Module) -> Iterator[None]:
    """Temporarily disable all LoRA branches in ``model`` (FSDP2 and AC compatible).

    Toggles ``_disable_adapters`` directly without mutating parameter ``requires_grad`` flags,
    keeping FSDP2 DTensor parameter groups and optimizer states intact while evaluating a
    zero-copy Reference Policy for RL (KL penalty) or DPO.
    """
    lora_layers = [module for module in model.modules() if isinstance(module, LoraLayer)]
    previous_disabled = [layer.disable_adapters for layer in lora_layers]
    for layer in lora_layers:
        layer._disable_adapters = True
    try:
        yield
    finally:
        for layer, was_disabled in zip(lora_layers, previous_disabled, strict=True):
            layer._disable_adapters = was_disabled


__all__ = ["LoRAManager", "disable_lora_adapter"]

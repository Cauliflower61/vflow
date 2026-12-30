"""Model weight I/O and named distributed training checkpoints."""

from __future__ import annotations

import json
import logging
import re
import shutil
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from safetensors.torch import load_file, save_file
from torch import nn
from torch.distributed.checkpoint.state_dict import (
    StateDictOptions,
    get_model_state_dict,
    get_optimizer_state_dict,
    set_model_state_dict,
    set_optimizer_state_dict,
)

from core.config import CheckpointConfig
from core.distributed import DistributedManager

from .ema import EMA, _clean_name

logger = logging.getLogger(__name__)


@dataclass(kw_only=True)
class CheckpointComponent:
    """Objects saved together under one name, such as generator or fake_score.

    Set trainable_only=True for adapter training to omit frozen base weights.
    Load base weights before restoring such a training checkpoint.
    """

    model: nn.Module
    optimizer: torch.optim.Optimizer | None = None
    ema: EMA | None = None
    trainable_only: bool = False


class CheckpointManager:
    """Batched streaming weight I/O and named PyTorch DCP training checkpoints."""

    def __init__(self, config: CheckpointConfig, dist_mgr: DistributedManager) -> None:
        self.config = config
        self.dist_mgr = dist_mgr
        self.root = Path(config.directory)

    @staticmethod
    def is_dcp_checkpoint(path: str | Path, component: str = "generator") -> bool:
        candidate = Path(path)
        return (candidate / ".metadata").is_file() or (
            candidate / component / ".metadata"
        ).is_file()

    def load_weights(
        self,
        model: nn.Module,
        path: str | Path,
        *,
        strict: bool = True,
        key_mapping: Mapping[str, str] | None = None,
        batch_size: int | None = None,
    ) -> None:
        """Stream a torch/safetensors file or sharded directory into ``model`` in small batches."""
        effective_batch_size = batch_size or self.config.load_batch_size
        if effective_batch_size <= 0:
            raise ValueError("batch_size must be positive")

        target_state = get_model_state_dict(model)
        expected_keys = set(target_state.keys())
        loaded_keys: set[str] = set()
        unexpected_keys: set[str] = set()
        resolved_path = Path(path)
        base_model = model.get_base_model() if hasattr(model, "get_base_model") else model
        shard_transform = getattr(base_model, "convert_pretrained_state_dict", None)

        if self.dist_mgr.pp_size > 1:
            # Disjoint PP stages hold distinct parameter subsets; each stage loads its own keys.
            stage_files = self._resolve_weight_files(resolved_path)
            for shard_file in stage_files:
                source = self._read_single_file(shard_file)
                if shard_transform is not None:
                    source = shard_transform(source)
                valid_pairs = []
                for raw_key in list(source.keys()):
                    mapped = (
                        key_mapping.get(raw_key, raw_key)
                        if key_mapping is not None
                        else raw_key
                    )
                    if mapped in expected_keys:
                        valid_pairs.append((raw_key, mapped))
                    else:
                        source.pop(raw_key, None)

                for offset in range(0, len(valid_pairs), effective_batch_size):
                    chunk = valid_pairs[offset : offset + effective_batch_size]
                    state = {
                        mapped: source.pop(raw_key).to(dtype=target_state[mapped].dtype)
                        for raw_key, mapped in chunk
                    }
                    set_model_state_dict(
                        model,
                        state,
                        options=StateDictOptions(
                            full_state_dict=True,
                            broadcast_from_rank0=False,
                            strict=False,
                        ),
                    )
                    loaded_keys.update(state.keys())
                    del state
                del source

            missing_keys = sorted(expected_keys - loaded_keys)
            if strict and missing_keys:
                raise ValueError(
                    f"strict weight load failed for {path} on pp_rank={self.dist_mgr.pp_rank}: "
                    f"missing {len(missing_keys)} keys (sample: {missing_keys[:5]})"
                )
            return

        files: list[Path] = []
        file_error: str | None = None
        if self.dist_mgr.is_master:
            try:
                files = self._resolve_weight_files(resolved_path)
            except Exception as exc:  # noqa: BLE001
                file_error = str(exc)

        if self.dist_mgr.world_size > 1:
            err_box = [file_error]
            dist.broadcast_object_list(err_box, src=0, device=self.dist_mgr.device)
            file_error = err_box[0]
        if file_error is not None:
            raise FileNotFoundError(file_error)

        if self.dist_mgr.is_master:
            for shard_file in files:
                source = self._read_single_file(shard_file)
                if shard_transform is not None:
                    source = shard_transform(source)
                raw_keys = list(source.keys())
                valid_pairs: list[tuple[str, str]] = []
                for raw_key in raw_keys:
                    mapped = (
                        key_mapping.get(raw_key, raw_key)
                        if key_mapping is not None
                        else raw_key
                    )
                    if mapped in expected_keys:
                        valid_pairs.append((raw_key, mapped))
                    else:
                        unexpected_keys.add(mapped)
                        source.pop(raw_key, None)

                for offset in range(0, len(valid_pairs), effective_batch_size):
                    chunk = valid_pairs[offset : offset + effective_batch_size]
                    batch_names = [mapped for _, mapped in chunk]
                    if self.dist_mgr.world_size > 1:
                        dist.broadcast_object_list(
                            [batch_names],
                            src=0,
                            device=self.dist_mgr.device,
                        )
                    state = {
                        mapped: source.pop(raw_key).to(dtype=target_state[mapped].dtype)
                        for raw_key, mapped in chunk
                    }
                    set_model_state_dict(
                        model,
                        state,
                        options=StateDictOptions(
                            full_state_dict=True,
                            broadcast_from_rank0=self.dist_mgr.world_size > 1,
                            strict=False,
                        ),
                    )
                    loaded_keys.update(batch_names)
                    del state
                del source

            if self.dist_mgr.world_size > 1:
                dist.broadcast_object_list([None], src=0, device=self.dist_mgr.device)
        else:
            while True:
                msg_box: list[list[str] | None] = [None]
                dist.broadcast_object_list(msg_box, src=0, device=self.dist_mgr.device)
                batch_names = msg_box[0]
                if batch_names is None:
                    break
                set_model_state_dict(
                    model,
                    {},
                    options=StateDictOptions(
                        full_state_dict=True,
                        broadcast_from_rank0=True,
                        strict=False,
                    ),
                )
                loaded_keys.update(batch_names)

        missing_keys = sorted(expected_keys - loaded_keys)
        unexpected_sorted = sorted(unexpected_keys)
        if self.dist_mgr.world_size > 1:
            summary_box = [(missing_keys, unexpected_sorted)]
            dist.broadcast_object_list(summary_box, src=0, device=self.dist_mgr.device)
            missing_keys, unexpected_sorted = summary_box[0]

        if strict and (missing_keys or unexpected_sorted):
            details: list[str] = []
            if missing_keys:
                details.append(
                    f"missing {len(missing_keys)} keys (sample: {missing_keys[:5]})"
                )
            if unexpected_sorted:
                details.append(
                    f"unexpected {len(unexpected_sorted)} keys (sample: {unexpected_sorted[:5]})"
                )
            raise ValueError(f"Strict weight load failed for {path}: {'; '.join(details)}")

        if not strict and self.dist_mgr.is_master:
            if missing_keys:
                logger.warning(
                    "Missing %d keys when loading weights from %s (sample: %s)",
                    len(missing_keys),
                    path,
                    missing_keys[:10],
                )
            if unexpected_sorted:
                logger.warning(
                    "Unexpected %d keys when loading weights from %s (sample: %s)",
                    len(unexpected_sorted),
                    path,
                    unexpected_sorted[:10],
                )

    def load_dcp_weights(
        self,
        model: nn.Module,
        path: str | Path,
        *,
        component: str = "generator",
        use_ema: bool = False,
        prefix: str = "",
        trainable_only: bool = False,
        strict: bool = True,
    ) -> Path:
        """Load model or EMA weights directly from a DCP checkpoint without optimizer state."""
        resolved = self._resolve_checkpoint_path(path)
        if resolved is None:
            raise ValueError("checkpoint path is required for load_dcp_weights")

        if (resolved / ".metadata").is_file():
            component_dir = resolved
        elif (resolved / component / ".metadata").is_file():
            component_dir = resolved / component
        else:
            raise FileNotFoundError(
                f"no DCP metadata found at {resolved} or {resolved / component}"
            )

        template = get_model_state_dict(
            model,
            options=StateDictOptions(ignore_frozen_params=trainable_only),
        )
        if use_ema:
            buffer_names = {_clean_name(name) for name, _ in model.named_buffers()}
            ema_selected = {
                f"{prefix}{key}": value
                for key, value in template.items()
                if _clean_name(key) not in buffer_names
            }
            buf_selected = {
                f"{prefix}{key}": value
                for key, value in template.items()
                if _clean_name(key) in buffer_names
            }
            load_dict: dict[str, dict[str, Any]] = {"ema": ema_selected}
            if buf_selected:
                load_dict["model"] = buf_selected
            dcp.load(load_dict, checkpoint_id=component_dir)
            selected = {**ema_selected, **buf_selected}
        else:
            selected = {f"{prefix}{key}": value for key, value in template.items()}
            dcp.load({"model": selected}, checkpoint_id=component_dir)
        restored = {key.removeprefix(prefix): value for key, value in selected.items()}
        set_model_state_dict(
            model,
            restored,
            options=StateDictOptions(strict=strict and not trainable_only),
        )
        return component_dir

    def save_weights(
        self,
        model: nn.Module,
        path: str | Path,
        *,
        trainable_only: bool = False,
    ) -> Path:
        """Export clean CPU weights to .pt or .safetensors on rank zero."""
        path = Path(path)
        state = get_model_state_dict(
            model,
            options=StateDictOptions(
                full_state_dict=True,
                cpu_offload=True,
                ignore_frozen_params=trainable_only,
            ),
        )
        if self.dist_mgr.is_master:
            clean_state = {_clean_name(key): value for key, value in state.items()}
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.suffix == ".safetensors":
                save_file(
                    {key: value.contiguous().clone() for key, value in clean_state.items()},
                    str(path),
                )
            else:
                torch.save(clean_state, path)
        self.dist_mgr.barrier()
        return path

    def save_checkpoint(
        self,
        *,
        step: int,
        components: Mapping[str, CheckpointComponent],
        training_state: dict[str, Any],
    ) -> Path:
        """Save all named components and one shared training state for a step."""
        path = self.root / f"step_{step:07d}"
        temporary = self.root / f".{path.name}.tmp"
        if self.dist_mgr.is_master:
            if temporary.exists():
                shutil.rmtree(temporary)
            temporary.mkdir(parents=True)
        self.dist_mgr.barrier()

        for name, component in sorted(components.items()):
            state = self._component_state(component)
            dcp.save(state, checkpoint_id=temporary / name)

        if self.dist_mgr.is_master:
            torch.save(training_state, temporary / "training_state.pt")
        self.dist_mgr.barrier()
        if self.dist_mgr.is_master:
            if path.exists():
                shutil.rmtree(path)
            temporary.rename(path)
            if self.config.keep_latest > 0:
                for old in self._checkpoints()[: -self.config.keep_latest]:
                    shutil.rmtree(old)
        self.dist_mgr.barrier()
        return path

    def load_checkpoint(
        self,
        *,
        components: Mapping[str, CheckpointComponent],
        path: str | Path | None = None,
    ) -> tuple[Path, dict[str, Any]] | None:
        """Restore named components and return the Trainer's shared state."""
        resolved = self._resolve_checkpoint_path(path)
        if resolved is None:
            return None

        for name, component in sorted(components.items()):
            state = self._component_state(component)
            if component.optimizer is not None:
                metadata = dcp.FileSystemReader(resolved / name).read_metadata()
                saved_parameters = {
                    keys[2]
                    for keys in metadata.planner_data.values()
                    if keys[:2] == ("optimizer", "state") and len(keys) > 2
                }
                # Adam initializes state only for parameters that have received gradients.
                state["optimizer"]["state"] = {
                    key: value
                    for key, value in state["optimizer"]["state"].items()
                    if key in saved_parameters
                }
            dcp.load(state, checkpoint_id=resolved / name)
            options = StateDictOptions(strict=not component.trainable_only)
            set_model_state_dict(component.model, state["model"], options=options)
            if component.optimizer is not None:
                set_optimizer_state_dict(
                    component.model,
                    component.optimizer,
                    state["optimizer"],
                    options=StateDictOptions(strict=False),
                )
            if component.ema is not None:
                component.ema.load_state_dict(state["ema"])

        training_state_path = resolved / "training_state.pt"
        training_state = (
            torch.load(training_state_path, map_location="cpu", weights_only=True)
            if training_state_path.is_file()
            else {}
        )
        return resolved, training_state

    def _resolve_checkpoint_path(self, path: str | Path | None) -> Path | None:
        selected = path if path is not None else self.config.resume
        if selected is None:
            return None
        if selected == "latest":
            checkpoints = self._checkpoints()
            if not checkpoints:
                raise FileNotFoundError(f"no checkpoints under {self.root}")
            return checkpoints[-1]
        return Path(selected)

    @staticmethod
    def _component_state(component: CheckpointComponent) -> dict[str, Any]:
        options = StateDictOptions(ignore_frozen_params=component.trainable_only)
        state: dict[str, Any] = {"model": get_model_state_dict(component.model, options=options)}
        if component.optimizer is not None:
            state["optimizer"] = get_optimizer_state_dict(
                component.model,
                component.optimizer,
                options=options,
            )
        if component.ema is not None:
            state["ema"] = component.ema.state_dict()
        return state

    @staticmethod
    def _resolve_weight_files(path: Path) -> list[Path]:
        if path.is_file():
            return [path]
        if not path.exists():
            raise FileNotFoundError(f"no weights found at {path}")
        indexes = sorted(path.glob("*.safetensors.index.json"))
        if indexes:
            index = json.loads(indexes[0].read_text(encoding="utf-8"))
            files = [path / name for name in sorted(set(index["weight_map"].values()))]
        else:
            files = sorted(path.glob("*.safetensors"))
        if not files:
            pt_files = sorted(path.glob("*.pt")) + sorted(path.glob("*.bin"))
            files = pt_files
        if not files:
            raise FileNotFoundError(f"no weights found at {path}")
        return files

    @staticmethod
    def _read_single_file(path: Path) -> dict[str, Any]:
        if path.suffix == ".safetensors":
            return load_file(str(path), device="cpu")
        state = torch.load(path, map_location="cpu", weights_only=True)
        if isinstance(state, dict) and "state_dict" in state and isinstance(
            state["state_dict"], dict
        ):
            return dict(state["state_dict"])
        return dict(state)

    @classmethod
    def _read_weights(cls, path: Path) -> dict[str, Any]:
        state: dict[str, Any] = {}
        for shard in cls._resolve_weight_files(path):
            state.update(cls._read_single_file(shard))
        return state

    def _checkpoints(self) -> list[Path]:
        if not self.root.exists():
            return []
        checkpoints = []
        for path in self.root.glob("step_*"):
            match = re.fullmatch(r"step_(\d+)", path.name)
            if match and path.is_dir():
                checkpoints.append((int(match.group(1)), path))
        return [path for _, path in sorted(checkpoints)]


__all__ = ["CheckpointComponent", "CheckpointManager"]
